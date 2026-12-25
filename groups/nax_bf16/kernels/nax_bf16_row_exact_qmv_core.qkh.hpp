// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (6-bit/8-bit load_vector / qdot / qmv_fast_impl),
// Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
// Composable Row-Exact Affine Quantized Mat-Vec Core (`RowExactAffineQmvCore`) and Hooks.
//
// Produces bit-identical outputs to single-row affine `qmv_fast` for every row `m` in `1..16`
// while amortizing weight reads across `ROWS` rows per threadgroup and exposing narrow column
// tiles (`RPS in {1, 2, 4}`) and 4-projection grouped launches (`NUM_PROJS == 4`) so small-N
// projections saturate wide GPUs without extra memory copies.
//
// Zero C arrays / zero LLVM AIR stack allocas: all row pointers, column pointers, decoded
// weight tiles, and `ROWS x RPS` accumulators are scalar/vector SSA registers.
//
// Swappable KGDAG hooks:
//   - Weight/format + tile loader (`Binding::in_t`):
//       * `RowExactQ{8,6}G64R*Rps*Loader`       (Bits in {6, 8}, GS = 64, single matrix)
//       * `RowExactGroup4Q8G64R*Rps*Loader`     (Bits = 8, GS = 64, 4 same-input matrices)
//   - Output store (`Binding::store_t`):
//       * `RowExactStoreBf16`                   (single output -> BF16)
//       * `RowExactStoreBf16AsF32`              (single output -> float(bfloat(v)) F32)
//       * `RowExactGroup4StoreBf16`             (4 outputs -> BF16)
//
// Grid: `(1, ceil(M / ROWS), sum_p ceil(N_p / (2 * RPS)))`, Threadgroup: `(32, 2, 1)` (2 SGs).
// Requires `K % 256 == 0` (`BLOCK_SIZE = 256`, `VALUES_PER_THREAD = 8`, `GS = 64`).

#ifndef QS_NAX_BF16_ROW_EXACT_QMV_CORE_QKH_HPP
#define QS_NAX_BF16_ROW_EXACT_QMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__)
struct QsRowExactF8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

struct QsRowExactW12 {
    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11;
};
#endif

template <int kBitsVal, int kRowsVal, int kRpsVal, bool kIsGroup4>
struct RowExactQmvTraits {
    static_assert(kBitsVal == 6 || kBitsVal == 8, "RowExactAffineQmvCore supports 6-bit and 8-bit G64");
    static_assert(kRowsVal >= 1 && kRowsVal <= 4, "RowExactAffineQmvCore requires ROWS in 1..4");
    static_assert(kRpsVal == 1 || kRpsVal == 2 || kRpsVal == 4, "RowExactAffineQmvCore requires RPS in {1, 2, 4}");
    static_assert(kRowsVal * kRpsVal <= 16, "RowExactAffineQmvCore register envelope ROWS * RPS <= 16");

    QS_STATIC_CONSTEXPR int kBits = kBitsVal;
    QS_STATIC_CONSTEXPR int kGs = 64;
    QS_STATIC_CONSTEXPR int kPackFactor = 4;
    QS_STATIC_CONSTEXPR int kBytesPerPack = (kBitsVal == 6) ? 3 : 4;
    QS_STATIC_CONSTEXPR int kPacksPerThread = 2;
    QS_STATIC_CONSTEXPR int kValuesPerThread = 8;
    QS_STATIC_CONSTEXPR int kBlockSize = 256;
    QS_STATIC_CONSTEXPR int kScaleStep = 8;
    QS_STATIC_CONSTEXPR int kRows = kRowsVal;
    QS_STATIC_CONSTEXPR int kRps = kRpsVal;
    QS_STATIC_CONSTEXPR bool is_group4 = kIsGroup4;

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE QsRowExactF8 load_x8(const device bfloat* xp, thread float& sum_out) {
        QsRowExactF8 x;
        float sum = 0.0f;
        if constexpr (kBitsVal == 6) {
            const float a0 = float(xp[0]);
            const float a1 = float(xp[1]);
            const float a2 = float(xp[2]);
            const float a3 = float(xp[3]);
            sum += a0 + a1 + a2 + a3;
            x.v0 = a0;
            x.v1 = a1 / 64.0f;
            x.v2 = a2 / 16.0f;
            x.v3 = a3 / 4.0f;

            const float b0 = float(xp[4]);
            const float b1 = float(xp[5]);
            const float b2 = float(xp[6]);
            const float b3 = float(xp[7]);
            sum += b0 + b1 + b2 + b3;
            x.v4 = b0;
            x.v5 = b1 / 64.0f;
            x.v6 = b2 / 16.0f;
            x.v7 = b3 / 4.0f;
        } else {
            x.v0 = float(xp[0]); sum += x.v0;
            x.v1 = float(xp[1]); sum += x.v1;
            x.v2 = float(xp[2]); sum += x.v2;
            x.v3 = float(xp[3]); sum += x.v3;
            x.v4 = float(xp[4]); sum += x.v4;
            x.v5 = float(xp[5]); sum += x.v5;
            x.v6 = float(xp[6]); sum += x.v6;
            x.v7 = float(xp[7]); sum += x.v7;
        }
        sum_out = sum;
        return x;
    }

    static QS_DEVICE QS_FORCEINLINE QsRowExactF8 decode_w8(const device uint8_t* w) {
        QsRowExactF8 wq;
        wq.v0 = float(w[0]);
        wq.v1 = float(w[1]);
        wq.v2 = float(w[2]);
        wq.v3 = float(w[3]);
        wq.v4 = float(w[4]);
        wq.v5 = float(w[5]);
        wq.v6 = float(w[6]);
        wq.v7 = float(w[7]);
        return wq;
    }

    static QS_DEVICE QS_FORCEINLINE QsRowExactW12 decode_w6(const device uint8_t* w) {
        QsRowExactW12 wq;
        wq.v0 = float(w[0] & 0x3fu);
        wq.v1 = float(w[0] & 0xc0u);
        wq.v2 = float(w[1] & 0x0fu);
        wq.v3 = float(w[1] & 0xf0u);
        wq.v4 = float(w[2] & 0x03u);
        wq.v5 = float(w[2] & 0xfcu);
        wq.v6 = float(w[3] & 0x3fu);
        wq.v7 = float(w[3] & 0xc0u);
        wq.v8 = float(w[4] & 0x0fu);
        wq.v9 = float(w[4] & 0xf0u);
        wq.v10 = float(w[5] & 0x03u);
        wq.v11 = float(w[5] & 0xfcu);
        return wq;
    }

    static QS_DEVICE QS_FORCEINLINE float wdot8(QsRowExactF8 wq, QsRowExactF8 x) {
        float accum = 0.0f;
        accum += x.v0 * wq.v0;
        accum += x.v1 * wq.v1;
        accum += x.v2 * wq.v2;
        accum += x.v3 * wq.v3;
        accum += x.v4 * wq.v4;
        accum += x.v5 * wq.v5;
        accum += x.v6 * wq.v6;
        accum += x.v7 * wq.v7;
        return accum;
    }

    static QS_DEVICE QS_FORCEINLINE float wdot6(QsRowExactW12 wq, QsRowExactF8 x) {
        float accum = 0.0f;
        accum += wq.v0 * x.v0;
        accum += wq.v1 * x.v1;
        accum += wq.v2 * (x.v1 * 256.0f);
        accum += wq.v3 * x.v2;
        accum += wq.v4 * (x.v2 * 256.0f);
        accum += wq.v5 * x.v3;
        accum += wq.v6 * x.v4;
        accum += wq.v7 * x.v5;
        accum += wq.v8 * (x.v5 * 256.0f);
        accum += wq.v9 * x.v6;
        accum += wq.v10 * (x.v6 * 256.0f);
        accum += wq.v11 * x.v7;
        return accum;
    }
#endif
};

// ── Single-projection loaders (Q8-G64 and Q6-G64) ───────────────────────────

#define QS_DEF_ROW_EXACT_SINGLE_LOADER(NAME, BITS, ROWS, RPS) \
    struct NAME { \
        typedef RowExactQmvTraits<BITS, ROWS, RPS, false> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R1Rps1Loader, 8, 1, 1)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R2Rps2Loader, 8, 2, 2)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R4Rps2Loader, 8, 4, 2)

QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R1Rps4Loader, 6, 1, 4)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R2Rps4Loader, 6, 2, 4)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R3Rps4Loader, 6, 3, 4)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R4Rps4Loader, 6, 4, 4)

#undef QS_DEF_ROW_EXACT_SINGLE_LOADER

// ── 4-projection grouped loaders (Q8-G64) ───────────────────────────────────

#define QS_DEF_ROW_EXACT_GROUP4_LOADER(NAME, BITS, ROWS, RPS) \
    struct NAME { \
        typedef RowExactQmvTraits<BITS, ROWS, RPS, true> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R1Rps2Loader, 8, 1, 2)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R2Rps4Loader, 8, 2, 4)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R4Rps4Loader, 8, 4, 4)

#undef QS_DEF_ROW_EXACT_GROUP4_LOADER

// ── Swappable store hooks ───────────────────────────────────────────────────

struct RowExactStoreBf16 {
    QS_STATIC_CONSTEXPR bool is_f32_out = false;
    QS_STATIC_CONSTEXPR bool is_group4 = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(
        QS_CONST_REF(Bindings) b,
        int proj_idx,
        size_t idx,
        float v
    ) {
        (void)proj_idx;
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[idx] = static_cast<bfloat>(v);
    }
#endif
};

struct RowExactStoreBf16AsF32 {
    QS_STATIC_CONSTEXPR bool is_f32_out = true;
    QS_STATIC_CONSTEXPR bool is_group4 = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_bf16_to_f32(qs_f32_to_bf16(v));
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(
        QS_CONST_REF(Bindings) b,
        int proj_idx,
        size_t idx,
        float v
    ) {
        (void)proj_idx;
        reinterpret_cast<device float*>(b.qs__op_y_out)[idx] = float(static_cast<bfloat>(v));
    }
#endif
};

struct RowExactGroup4StoreBf16 {
    QS_STATIC_CONSTEXPR bool is_f32_out = false;
    QS_STATIC_CONSTEXPR bool is_group4 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(
        QS_CONST_REF(Bindings) b,
        int proj_idx,
        size_t idx,
        float v
    ) {
        const bfloat bv = static_cast<bfloat>(v);
        if (proj_idx == 0) {
            reinterpret_cast<device bfloat*>(b.qs__op_y0)[idx] = bv;
        } else if (proj_idx == 1) {
            reinterpret_cast<device bfloat*>(b.qs__op_y1)[idx] = bv;
        } else if (proj_idx == 2) {
            reinterpret_cast<device bfloat*>(b.qs__op_y2)[idx] = bv;
        } else {
            reinterpret_cast<device bfloat*>(b.qs__op_y3)[idx] = bv;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct RowExactAffineQmvCore {
#if defined(__METAL_VERSION__)
    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void step_col(
        const device uint8_t* ws,
        const device bfloat* sc,
        const device bfloat* bs,
        qs_hooks::QsRowExactF8 x0, float sum0, thread float& a0,
        qs_hooks::QsRowExactF8 x1, float sum1, thread float& a1,
        qs_hooks::QsRowExactF8 x2, float sum2, thread float& a2,
        qs_hooks::QsRowExactF8 x3, float sum3, thread float& a3
    ) {
        const float sv = float(sc[0]);
        const float bv = float(bs[0]);
        if constexpr (Traits::kBits == 6) {
            const qs_hooks::QsRowExactW12 wq = Traits::decode_w6(ws);
            a0 += sv * Traits::wdot6(wq, x0) + sum0 * bv;
            if constexpr (Traits::kRows > 1) a1 += sv * Traits::wdot6(wq, x1) + sum1 * bv;
            if constexpr (Traits::kRows > 2) a2 += sv * Traits::wdot6(wq, x2) + sum2 * bv;
            if constexpr (Traits::kRows > 3) a3 += sv * Traits::wdot6(wq, x3) + sum3 * bv;
        } else {
            const qs_hooks::QsRowExactF8 wq = Traits::decode_w8(ws);
            a0 += sv * Traits::wdot8(wq, x0) + sum0 * bv;
            if constexpr (Traits::kRows > 1) a1 += sv * Traits::wdot8(wq, x1) + sum1 * bv;
            if constexpr (Traits::kRows > 2) a2 += sv * Traits::wdot8(wq, x2) + sum2 * bv;
            if constexpr (Traits::kRows > 3) a3 += sv * Traits::wdot8(wq, x3) + sum3 * bv;
        }
    }

    template <typename StoreT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_elem(
        QS_CONST_REF(Bindings) b,
        int proj_idx,
        int row,
        int col,
        int m_dim,
        int n_out,
        uint simd_lid,
        float acc
    ) {
        const float v = metal::simd_sum(acc);
        if (simd_lid == 0u && row < m_dim && col < n_out) {
            const size_t y_idx = size_t(row) * size_t(n_out) + size_t(col);
            StoreT::store(b, proj_idx, y_idx, v);
        }
    }

    template <typename Traits, typename StoreT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_tile(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x,
        const device uint32_t* w,
        const device bfloat* scales,
        const device bfloat* biases,
        int proj_idx,
        int m_dim,
        int n_out,
        int k_dim,
        int tile,
        int row0,
        uint simd_gid,
        uint simd_lid
    ) {
        constexpr int kRows = Traits::kRows;
        constexpr int kRps = Traits::kRps;
        constexpr int kGs = Traits::kGs;
        constexpr int kPackFactor = Traits::kPackFactor;
        constexpr int kBytesPerPack = Traits::kBytesPerPack;
        constexpr int kPacksPerThread = Traits::kPacksPerThread;
        constexpr int kValuesPerThread = Traits::kValuesPerThread;
        constexpr int kBlockSize = Traits::kBlockSize;
        constexpr int kScaleStep = Traits::kScaleStep;

        const int out_row = tile * (2 * kRps) + int(simd_gid) * kRps;
        if (out_row >= n_out) {
            return;
        }
        const size_t in_vec_size_w = size_t(k_dim) * size_t(kBytesPerPack) / size_t(kPackFactor);
        const size_t in_vec_size_g = size_t(k_dim) / size_t(kGs);

        const device uint8_t* w_base = reinterpret_cast<const device uint8_t*>(w) +
            size_t(simd_lid) * size_t(kPacksPerThread * kBytesPerPack);
        const device bfloat* s_base = scales + size_t(simd_lid) / size_t(kScaleStep);
        const device bfloat* b_base = biases + size_t(simd_lid) / size_t(kScaleStep);

        const size_t x_off = size_t(simd_lid) * size_t(kValuesPerThread);
        const device bfloat* xp0 = x + size_t(row0) * size_t(k_dim) + x_off;
        const device bfloat* xp1 = (kRows > 1 && row0 + 1 < m_dim) ? (x + size_t(row0 + 1) * size_t(k_dim) + x_off) : xp0;
        const device bfloat* xp2 = (kRows > 2 && row0 + 2 < m_dim) ? (x + size_t(row0 + 2) * size_t(k_dim) + x_off) : xp0;
        const device bfloat* xp3 = (kRows > 3 && row0 + 3 < m_dim) ? (x + size_t(row0 + 3) * size_t(k_dim) + x_off) : xp0;

        const int c0 = out_row;
        const int c1 = (kRps > 1 && out_row + 1 < n_out) ? (out_row + 1) : (n_out - 1);
        const int c2 = (kRps > 2 && out_row + 2 < n_out) ? (out_row + 2) : (n_out - 1);
        const int c3 = (kRps > 3 && out_row + 3 < n_out) ? (out_row + 3) : (n_out - 1);

        const device uint8_t* ws0 = w_base + size_t(c0) * in_vec_size_w;
        const device bfloat* sc0 = s_base + size_t(c0) * in_vec_size_g;
        const device bfloat* bs0 = b_base + size_t(c0) * in_vec_size_g;
        const device uint8_t* ws1 = w_base + size_t(c1) * in_vec_size_w;
        const device bfloat* sc1 = s_base + size_t(c1) * in_vec_size_g;
        const device bfloat* bs1 = b_base + size_t(c1) * in_vec_size_g;
        const device uint8_t* ws2 = w_base + size_t(c2) * in_vec_size_w;
        const device bfloat* sc2 = s_base + size_t(c2) * in_vec_size_g;
        const device bfloat* bs2 = b_base + size_t(c2) * in_vec_size_g;
        const device uint8_t* ws3 = w_base + size_t(c3) * in_vec_size_w;
        const device bfloat* sc3 = s_base + size_t(c3) * in_vec_size_g;
        const device bfloat* bs3 = b_base + size_t(c3) * in_vec_size_g;

        float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
        float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
        float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;

        constexpr size_t w_step = size_t(kBlockSize) * size_t(kBytesPerPack) / size_t(kPackFactor);
        constexpr size_t g_step = size_t(kBlockSize) / size_t(kGs);

        for (int k = 0; k < k_dim; k += kBlockSize) {
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            qs_hooks::QsRowExactF8 x0 = Traits::load_x8(xp0, sum0);
            xp0 += kBlockSize;
            qs_hooks::QsRowExactF8 x1 = x0;
            qs_hooks::QsRowExactF8 x2 = x0;
            qs_hooks::QsRowExactF8 x3 = x0;
            if constexpr (kRows > 1) { x1 = Traits::load_x8(xp1, sum1); xp1 += kBlockSize; }
            if constexpr (kRows > 2) { x2 = Traits::load_x8(xp2, sum2); xp2 += kBlockSize; }
            if constexpr (kRows > 3) { x3 = Traits::load_x8(xp3, sum3); xp3 += kBlockSize; }

            step_col<Traits>(ws0, sc0, bs0, x0, sum0, r00, x1, sum1, r10, x2, sum2, r20, x3, sum3, r30);
            ws0 += w_step; sc0 += g_step; bs0 += g_step;
            if constexpr (kRps > 1) {
                step_col<Traits>(ws1, sc1, bs1, x0, sum0, r01, x1, sum1, r11, x2, sum2, r21, x3, sum3, r31);
                ws1 += w_step; sc1 += g_step; bs1 += g_step;
            }
            if constexpr (kRps > 2) {
                step_col<Traits>(ws2, sc2, bs2, x0, sum0, r02, x1, sum1, r12, x2, sum2, r22, x3, sum3, r32);
                ws2 += w_step; sc2 += g_step; bs2 += g_step;
                step_col<Traits>(ws3, sc3, bs3, x0, sum0, r03, x1, sum1, r13, x2, sum2, r23, x3, sum3, r33);
                ws3 += w_step; sc3 += g_step; bs3 += g_step;
            }
        }

        emit_elem<StoreT>(b, proj_idx, row0 + 0, out_row + 0, m_dim, n_out, simd_lid, r00);
        if constexpr (kRps > 1) emit_elem<StoreT>(b, proj_idx, row0 + 0, out_row + 1, m_dim, n_out, simd_lid, r01);
        if constexpr (kRps > 2) {
            emit_elem<StoreT>(b, proj_idx, row0 + 0, out_row + 2, m_dim, n_out, simd_lid, r02);
            emit_elem<StoreT>(b, proj_idx, row0 + 0, out_row + 3, m_dim, n_out, simd_lid, r03);
        }
        if constexpr (kRows > 1) {
            emit_elem<StoreT>(b, proj_idx, row0 + 1, out_row + 0, m_dim, n_out, simd_lid, r10);
            if constexpr (kRps > 1) emit_elem<StoreT>(b, proj_idx, row0 + 1, out_row + 1, m_dim, n_out, simd_lid, r11);
            if constexpr (kRps > 2) {
                emit_elem<StoreT>(b, proj_idx, row0 + 1, out_row + 2, m_dim, n_out, simd_lid, r12);
                emit_elem<StoreT>(b, proj_idx, row0 + 1, out_row + 3, m_dim, n_out, simd_lid, r13);
            }
        }
        if constexpr (kRows > 2) {
            emit_elem<StoreT>(b, proj_idx, row0 + 2, out_row + 0, m_dim, n_out, simd_lid, r20);
            if constexpr (kRps > 1) emit_elem<StoreT>(b, proj_idx, row0 + 2, out_row + 1, m_dim, n_out, simd_lid, r21);
            if constexpr (kRps > 2) {
                emit_elem<StoreT>(b, proj_idx, row0 + 2, out_row + 2, m_dim, n_out, simd_lid, r22);
                emit_elem<StoreT>(b, proj_idx, row0 + 2, out_row + 3, m_dim, n_out, simd_lid, r23);
            }
        }
        if constexpr (kRows > 3) {
            emit_elem<StoreT>(b, proj_idx, row0 + 3, out_row + 0, m_dim, n_out, simd_lid, r30);
            if constexpr (kRps > 1) emit_elem<StoreT>(b, proj_idx, row0 + 3, out_row + 1, m_dim, n_out, simd_lid, r31);
            if constexpr (kRps > 2) {
                emit_elem<StoreT>(b, proj_idx, row0 + 3, out_row + 2, m_dim, n_out, simd_lid, r32);
                emit_elem<StoreT>(b, proj_idx, row0 + 3, out_row + 3, m_dim, n_out, simd_lid, r33);
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t::Traits Traits;
        typedef typename Binding::store_t StoreT;
        constexpr int kRows = Traits::kRows;
        constexpr int kRps = Traits::kRps;
        const int row0 = int(QS_BLOCK_IDX_Y()) * kRows;
        const int tile = int(QS_BLOCK_IDX_Z());
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int m_dim = int(p.qs__op_m_dim);
        const int k_dim = int(p.qs__op_k_dim);
        if (row0 >= m_dim) {
            return;
        }
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);

        if constexpr (!Traits::is_group4) {
            const int n_dim = int(p.qs__op_n_dim);
            run_tile<Traits, StoreT>(
                b, x,
                reinterpret_cast<const device uint32_t*>(b.qs__op_w_q),
                reinterpret_cast<const device bfloat*>(b.qs__op_scales),
                reinterpret_cast<const device bfloat*>(b.qs__op_biases),
                0, m_dim, n_dim, k_dim, tile, row0, sg, lane
            );
        } else {
            const int n0 = int(p.qs__op_n0_dim);
            const int n1 = int(p.qs__op_n1_dim);
            const int n2 = int(p.qs__op_n2_dim);
            const int n3 = int(p.qs__op_n3_dim);
            const int t0 = (n0 + 2 * kRps - 1) / (2 * kRps);
            const int t1 = (n1 + 2 * kRps - 1) / (2 * kRps);
            const int t2 = (n2 + 2 * kRps - 1) / (2 * kRps);
            if (tile < t0) {
                run_tile<Traits, StoreT>(
                    b, x,
                    reinterpret_cast<const device uint32_t*>(b.qs__op_w0),
                    reinterpret_cast<const device bfloat*>(b.qs__op_s0),
                    reinterpret_cast<const device bfloat*>(b.qs__op_b0),
                    0, m_dim, n0, k_dim, tile, row0, sg, lane
                );
            } else if (tile < t0 + t1) {
                run_tile<Traits, StoreT>(
                    b, x,
                    reinterpret_cast<const device uint32_t*>(b.qs__op_w1),
                    reinterpret_cast<const device bfloat*>(b.qs__op_s1),
                    reinterpret_cast<const device bfloat*>(b.qs__op_b1),
                    1, m_dim, n1, k_dim, tile - t0, row0, sg, lane
                );
            } else if (tile < t0 + t1 + t2) {
                run_tile<Traits, StoreT>(
                    b, x,
                    reinterpret_cast<const device uint32_t*>(b.qs__op_w2),
                    reinterpret_cast<const device bfloat*>(b.qs__op_s2),
                    reinterpret_cast<const device bfloat*>(b.qs__op_b2),
                    2, m_dim, n2, k_dim, tile - t0 - t1, row0, sg, lane
                );
            } else {
                run_tile<Traits, StoreT>(
                    b, x,
                    reinterpret_cast<const device uint32_t*>(b.qs__op_w3),
                    reinterpret_cast<const device bfloat*>(b.qs__op_s3),
                    reinterpret_cast<const device bfloat*>(b.qs__op_b3),
                    3, m_dim, n3, k_dim, tile - t0 - t1 - t2, row0, sg, lane
                );
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_ROW_EXACT_QMV_CORE_QKH_HPP
