// SPDX-License-Identifier: Apache-2.0
// Portable C++14 NAX INT8 Matmul activation/weight tile loaders & X6 K-block accumulator fold
// hooks for quickgroup-nax-int8.
// Templated on narrowed `CtxT` for strict host `CheckSig` verification; zero-overhead TG scale
// staging, direct metal::tensor tile loaders, and single-FMA cooperative-tensor fold helpers on
// Apple Metal 4.0 NAX MPP.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct Int8DenseActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* data_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_x_in);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_tensor(
        QS_CONST_REF(Bindings) b,
        int m0,
        size_t k_offset,
        int rows,
        int k_extent,
        int K_stride
    ) {
        return metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device int8_t*>(data_ptr(b)) + (size_t)m0 * (size_t)K_stride + k_offset,
            metal::dextents<int32_t, 2>((int32_t)k_extent, (int32_t)rows),
            metal::array<int32_t, 2>({1, (int32_t)K_stride})
        );
    }

    template <qs_u32 BM, qs_u32 BK, qs_u32 BK_PAD, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_tgp(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* a_tg,
        int tid,
        int m0,
        size_t k_offset,
        int M,
        int K_stride
    ) {
        constexpr qs_u32 CHUNKS_PER_ROW = BK / 16u;
        constexpr qs_u32 TOTAL_CHUNKS = BM * CHUNKS_PER_ROW;
        const device int8_t* x_ptr = data_ptr(b);
        for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
            const qs_u32 row = c / CHUNKS_PER_ROW;
            const qs_u32 k_ch = c % CHUNKS_PER_ROW;
            const int m_global = m0 + (int)row;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                a_tg + (size_t)row * (size_t)BK_PAD + (size_t)k_ch * 16u
            );
            if (m_global < M) {
                const device uint4* src = reinterpret_cast<const device uint4*>(
                    x_ptr + (size_t)m_global * (size_t)K_stride + k_offset + (size_t)k_ch * 16u
                );
                *dst = *src;
            } else {
                *dst = uint4(0u);
            }
        }
    }
#endif
};

struct Bf16DenseActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* data_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> make_tensor(
        QS_CONST_REF(Bindings) b,
        int m0,
        size_t k_offset,
        int rows,
        int k_extent,
        int K_stride
    ) {
        return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device bfloat*>(data_ptr(b)) + (size_t)m0 * (size_t)K_stride + k_offset,
            metal::dextents<int32_t, 2>((int32_t)k_extent, (int32_t)rows),
            metal::array<int32_t, 2>({1, (int32_t)K_stride})
        );
    }
#endif
};

struct Int8TileWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* data_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_tensor(
        QS_CONST_REF(Bindings) b,
        int n0,
        size_t k_offset,
        int cols,
        int k_extent,
        int K_stride
    ) {
        return metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device int8_t*>(data_ptr(b)) + (size_t)n0 * (size_t)K_stride + k_offset,
            metal::dextents<int32_t, 2>((int32_t)k_extent, (int32_t)cols),
            metal::array<int32_t, 2>({1, (int32_t)K_stride})
        );
    }

    template <int KStep, int BN, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::extents<int, KStep, BN>, metal::tensor_inline> make_fixed_tensor(
        QS_CONST_REF(Bindings) b,
        int n0,
        size_t k_offset,
        int K_stride
    ) {
        return metal::tensor<device int8_t, metal::extents<int, KStep, BN>, metal::tensor_inline>(
            const_cast<device int8_t*>(data_ptr(b)) + (size_t)n0 * (size_t)K_stride + k_offset,
            metal::extents<int, KStep, BN>(),
            metal::array<int, 2>{1, K_stride}
        );
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int lk,
        int /*N*/,
        int K
    ) {
        const device int8_t* w_row = data_ptr(b) + (size_t)n_safe * (size_t)K;
        return *reinterpret_cast<const device uint4*>(w_row + (size_t)blk_idx * 256u + (size_t)lk * 16u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N,
        int /*nb*/
    ) {
        return b.qs__op_w_s[(size_t)blk_idx * (size_t)N + (size_t)n_safe];
    }
#endif
};

struct W8a16Int8WeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* data_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_tensor(
        QS_CONST_REF(Bindings) b,
        int n0,
        size_t k_offset,
        int cols,
        int k_extent,
        int K_stride
    ) {
        return metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device int8_t*>(data_ptr(b)) + (size_t)n0 * (size_t)K_stride + k_offset,
            metal::dextents<int32_t, 2>((int32_t)k_extent, (int32_t)cols),
            metal::array<int32_t, 2>({1, (int32_t)K_stride})
        );
    }
#endif
};

struct W8a16B256fScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_w_scale(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int N
    ) {
        return (col < N) ? b.qs__op_w_s[(size_t)g * (size_t)N + (size_t)col] : 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float fold_w8a16(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int N
    ) {
        return metal::fma(c_val, load_w_scale(b, g, col, N), acc);
    }

    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }
#endif
};

struct Int8PairedGateUpLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_gu[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* data_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_w_gu);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_tensor(
        QS_CONST_REF(Bindings) b,
        int row_offset,
        size_t k_offset,
        int cols,
        int k_extent,
        int K_stride
    ) {
        return metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device int8_t*>(data_ptr(b)) + (size_t)row_offset * (size_t)K_stride + k_offset,
            metal::dextents<int32_t, 2>((int32_t)k_extent, (int32_t)cols),
            metal::array<int32_t, 2>({1, (int32_t)K_stride})
        );
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_gate_tensor(
        QS_CONST_REF(Bindings) b,
        int n_base,
        int cols,
        int K_stride
    ) {
        return make_tensor(b, n_base, (size_t)0, cols, K_stride, K_stride);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> make_up_tensor(
        QS_CONST_REF(Bindings) b,
        int inter,
        int n_base,
        int cols,
        int K_stride
    ) {
        return make_tensor(b, inter + n_base, (size_t)0, cols, K_stride, K_stride);
    }
#endif
};

/// X6 K-block fold (WROW=0, B256F): stages per-block activation scales `x_s [K/FG, M]` and
/// weight scales `w_s [K/FG, N]` into threadgroup memory once per `SG_B` K-blocks, then folds
/// `acc = fma(float(c_val), sx[b][r] * sw[b][n], acc)` — zero barriers inside the inner K loop.
struct B256fScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int n0
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)M + (size_t)rr];
        }
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0 + (int)col, N - 1);
            sw[idx] = b.qs__op_w_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)N + (size_t)cc];
        }
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_moe_scales(
        QS_CONST_REF(Bindings) b,
        int num_tokens,
        int N,
        size_t nb_total,
        int expert,
        int row_start,
        int m_tile_off,
        int tile_m_len,
        int n0_local,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        int g0,
        int cnt
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int r_safe = ((int)r < tile_m_len) ? (int)r : (tile_m_len - 1);
            const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + r_safe];
            sx[idx] = b.qs__op_x_s[(size_t)(g0 + (int)blk) * (size_t)num_tokens + (size_t)src_tok];
        }
        const size_t expert_ws_base = (size_t)expert * nb_total * (size_t)N;
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0_local + (int)col, N - 1);
            sw[idx] = b.qs__op_w_s[expert_ws_base + (size_t)(g0 + (int)blk) * (size_t)N + (size_t)cc];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[g_abs * (size_t)M + (size_t)m_row] : 0.0f;
        const float wsv = b.qs__op_w_s[g_abs * (size_t)N + (size_t)metal::min(n_col, N - 1)];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// X6 K-block fold (WROW=1, B/R): stages activation scales `x_s [K/FG, M]` only into TG memory;
/// folds `acc = fma(float(c_val), sx[b][r], acc)` and defers per-column `w_s[n]` to epilogue.
struct RowScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = false;
    QS_STATIC_CONSTEXPR bool uses_smem = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int /*N*/,
        threadgroup float* sx,
        threadgroup float* /*sw*/,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int /*n0*/
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)M + (size_t)rr];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* /*swb*/,
        int r,
        int /*n*/
    ) {
        return metal::fma(c_val, sxb[r], acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return 0.0f;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc, float, QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return acc;
    }
#endif
};

/// X6 + X10 paired gate/up K-block fold (`MOE-11`): stages `x_s [K/FG, M]`, gate scales
/// `ws_gu [g, n_base + col]`, and up scales `ws_gu [g, INTER + n_base + col]` into TG memory.
struct B256fPairedScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool is_paired = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_ws_gu[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_paired_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int INTER,
        threadgroup float* sx,
        threadgroup float* swg,
        threadgroup float* swu,
        int tid,
        int g0,
        int cnt,
        int m0,
        int col_base,
        bool load_x
    ) {
        if (load_x) {
            const qs_u32 total_m = (qs_u32)cnt * BM;
            for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
                const qs_u32 blk = idx / BM;
                const qs_u32 r = idx % BM;
                const int rr = metal::min(m0 + (int)r, M - 1);
                sx[idx] = b.qs__op_x_s[(size_t)(g0 + (int)blk) * (size_t)M + (size_t)rr];
            }
        }
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const size_t w_off = (size_t)(g0 + (int)blk) * (size_t)(2 * INTER) + (size_t)(col_base + (int)col);
            swg[idx] = b.qs__op_ws_gu[w_off];
            swu[idx] = b.qs__op_ws_gu[w_off + (size_t)INTER];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
    }
#endif
};

/// X6 K-block fold (`LIN-02` narrow B256F): row-major scale layout `x_s [M, K/FG]` and `w_s [N, K/FG]`.
/// Reads row-major scales directly from L1 (`uses_smem = false`, zero TG SRAM, zero K-loop barriers),
/// matching TurboNAX `hint8_nax_narrow.metal` (`NARROW_OP == 1`, `IS_BLOCK == 1`).
struct B256fRowMajorScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings),
        int,
        int,
        threadgroup float*,
        threadgroup float*,
        int,
        size_t,
        int,
        int,
        int,
        int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float,
        const threadgroup float*,
        const threadgroup float*,
        int,
        int
    ) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[(size_t)m_row * nb_total + g_abs] : 0.0f;
        const float wsv = b.qs__op_w_s[(size_t)metal::min(n_col, N - 1) * nb_total + g_abs];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// X6 K-block fold (served `LIN-02` `gemmI8NarrowB256F`): row-major `x_s [M, K/FG]` and
/// block-major `w_s [K/FG, N]` (`WS_BLK_MAJOR=1, XS_BLK_MAJOR=0`).
struct B256fMixedScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(float acc, float, const threadgroup float*, const threadgroup float*, int, int) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[(size_t)m_row * nb_total + g_abs] : 0.0f;
        const float wsv = b.qs__op_w_s[g_abs * (size_t)N + (size_t)n_col];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// X6 K-block fold (served `LIN-02` `gemmI8NarrowB256FBlkMajorXs`): block-major `x_s [K/FG, M]`
/// and block-major `w_s [K/FG, N]` (`WS_BLK_MAJOR=1, XS_BLK_MAJOR=1`).
struct B256fBlkMajorDirectScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(float acc, float, const threadgroup float*, const threadgroup float*, int, int) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t /*nb_total*/
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[g_abs * (size_t)M + (size_t)m_row] : 0.0f;
        const float wsv = b.qs__op_w_s[g_abs * (size_t)N + (size_t)n_col];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// Companion K-block scale fold for `GgufQ80Int8TgpWeightLoader`: stages row-major per-32-element
/// activation scales `x_scale [M, K/32]` and extracts inline 2-byte LE `f16` weight scales from
/// bytes `[0..1]` of each 34-byte GGUF Q8_0 block in `w_packed [(n * (K/32) + g) * 34]`.
struct GgufQ80InlineScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_scale[ctx.row_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales_inline(
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        size_t nb_total,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int n0
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_scale[(size_t)rr * nb_total + (kb0 + (size_t)(g0 + (int)blk))];
        }
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0 + (int)col, N - 1);
            const size_t blk_idx = (size_t)cc * nb_total + (kb0 + (size_t)(g0 + (int)blk));
            qs_f16 d_f16;
            d_f16.bits = *reinterpret_cast<const device qs_u16*>(base_u8 + blk_idx * 34ul);
            sw[idx] = qs_f16_to_f32(d_f16);
        }
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return 0.0f;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc, float, QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return acc;
    }
#endif
};

} // namespace qs_hooks
