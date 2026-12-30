// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (6-bit/8-bit load_vector / qdot / qmv_fast_impl),
// Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
// M=1 Q8-G64 4-row-per-simdgroup exact path (`r1_rps4` single and group4) ports per-simdgroup
// math (`rq_load`, `rq_qdot`, `rq_rowdot`) from mlx-serve `src/kernels/qmm/rowqmv_header.metal`
// and `rowqmv_qmv.metal` on the MLX `qmv_fast` grid (`(32, 2, 1)`),
// Copyright (c) 2026 David Dalcu (MIT License, see LICENSE-MIT and NOTICE).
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

template <int kBitsVal, int kRowsVal, int kRpsVal, bool kIsGroup4, bool kVecBodyVal = true, bool kMsvRps4Val = false>
struct RowExactQmvTraits {
    static_assert(kBitsVal == 6 || kBitsVal == 8, "RowExactAffineQmvCore supports 6-bit and 8-bit G64");
    static_assert(kRowsVal >= 1 && kRowsVal <= 8, "RowExactAffineQmvCore requires ROWS in 1..8");
    static_assert(kRpsVal == 1 || kRpsVal == 2 || kRpsVal == 4, "RowExactAffineQmvCore requires RPS in {1, 2, 4}");
    static_assert(kRowsVal * kRpsVal <= 16, "RowExactAffineQmvCore register envelope ROWS * RPS <= 16");
    static_assert(!kMsvRps4Val || (kBitsVal == 8 && kRowsVal == 1 && kRpsVal == 4),
                  "kMsvRps4Val requires Q8, ROWS == 1, RPS == 4");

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
    QS_STATIC_CONSTEXPR bool kVecBody = kVecBodyVal;
    QS_STATIC_CONSTEXPR bool kMsvRps4 = kMsvRps4Val;
    // One input row in registers at a time (`run_tile_wide_rows`) instead of all rows.
    QS_STATIC_CONSTEXPR bool kStreamRows = kRowsVal >= 4 && kRpsVal == 2;

    QS_STATIC_CONSTEXPR qs_u32 kRpsShift = (kRpsVal == 1) ? 0u : ((kRpsVal == 2) ? 1u : 2u);
    QS_STATIC_CONSTEXPR qs_u32 kTileNShift = kRpsShift + 1u;

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE QsRowExactF8 load_x8(const device bfloat* xp, thread float& sum_out) {
        if constexpr (!kVecBodyVal) {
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
        } else {
            const uint4 raw = *reinterpret_cast<const device uint4*>(xp);
            const metal::vec<bfloat, 4> lo = as_type<metal::vec<bfloat, 4>>(raw.xy);
            const metal::vec<bfloat, 4> hi = as_type<metal::vec<bfloat, 4>>(raw.zw);
            QsRowExactF8 x;
            float sum = 0.0f;
            if constexpr (kBitsVal == 6) {
                const float a0 = float(lo[0]);
                const float a1 = float(lo[1]);
                const float a2 = float(lo[2]);
                const float a3 = float(lo[3]);
                sum += a0 + a1 + a2 + a3;
                x.v0 = a0;
                x.v1 = a1 / 64.0f;
                x.v2 = a2 / 16.0f;
                x.v3 = a3 / 4.0f;

                const float b0 = float(hi[0]);
                const float b1 = float(hi[1]);
                const float b2 = float(hi[2]);
                const float b3 = float(hi[3]);
                sum += b0 + b1 + b2 + b3;
                x.v4 = b0;
                x.v5 = b1 / 64.0f;
                x.v6 = b2 / 16.0f;
                x.v7 = b3 / 4.0f;
            } else {
                x.v0 = float(lo[0]); sum += x.v0;
                x.v1 = float(lo[1]); sum += x.v1;
                x.v2 = float(lo[2]); sum += x.v2;
                x.v3 = float(lo[3]); sum += x.v3;
                x.v4 = float(hi[0]); sum += x.v4;
                x.v5 = float(hi[1]); sum += x.v5;
                x.v6 = float(hi[2]); sum += x.v6;
                x.v7 = float(hi[3]); sum += x.v7;
            }
            sum_out = sum;
            return x;
        }
    }

    static QS_DEVICE QS_FORCEINLINE QsRowExactF8 decode_w8(const device uint8_t* w) {
        if constexpr (!kVecBodyVal) {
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
        } else {
            const uint2 raw = *reinterpret_cast<const device uint2*>(w);
            const uchar4 c0 = as_type<uchar4>(raw.x);
            const uchar4 c1 = as_type<uchar4>(raw.y);
            QsRowExactF8 wq;
            wq.v0 = float(c0.x);
            wq.v1 = float(c0.y);
            wq.v2 = float(c0.z);
            wq.v3 = float(c0.w);
            wq.v4 = float(c1.x);
            wq.v5 = float(c1.y);
            wq.v6 = float(c1.z);
            wq.v7 = float(c1.w);
            return wq;
        }
    }

    static QS_DEVICE QS_FORCEINLINE QsRowExactW12 decode_w6(const device uint8_t* w) {
        if constexpr (!kVecBodyVal) {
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
        } else {
            const device uint16_t* w16 = reinterpret_cast<const device uint16_t*>(w);
            const uint u0 = uint(w16[0]);
            const uint u1 = uint(w16[1]);
            const uint u2 = uint(w16[2]);
            QsRowExactW12 wq;
            wq.v0 = float(u0 & 0x3fu);
            wq.v1 = float(u0 & 0xc0u);
            wq.v2 = float((u0 >> 8) & 0x0fu);
            wq.v3 = float((u0 >> 8) & 0xf0u);
            wq.v4 = float(u1 & 0x03u);
            wq.v5 = float(u1 & 0xfcu);
            wq.v6 = float((u1 >> 8) & 0x3fu);
            wq.v7 = float((u1 >> 8) & 0xc0u);
            wq.v8 = float(u2 & 0x0fu);
            wq.v9 = float(u2 & 0xf0u);
            wq.v10 = float((u2 >> 8) & 0x03u);
            wq.v11 = float((u2 >> 8) & 0xfcu);
            return wq;
        }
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

#define QS_DEF_ROW_EXACT_SINGLE_LOADER(NAME, BITS, ROWS, RPS, VEC_BODY) \
    struct NAME { \
        typedef RowExactQmvTraits<BITS, ROWS, RPS, false, VEC_BODY> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R1Rps1Loader, 8, 1, 1, true)
struct RowExactQ8G64R1Rps4Loader {
    typedef RowExactQmvTraits<8, 1, 4, false, false, true> Traits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R2Rps2Loader, 8, 2, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R4Rps2Loader, 8, 4, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R5Rps2Loader, 8, 5, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R6Rps2Loader, 8, 6, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R7Rps2Loader, 8, 7, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ8G64R8Rps2Loader, 8, 8, 2, true)

// Q6-G64 M<=2 (`r1`, `r2`) is 100% DRAM-BW bound (~1065 GB/s on M5 Ultra); keep the direct
// byte-load/interleaved-epilogue body (zero extra `lshr` and zero batched-epilogue register
// overhead) while M>=3 (`r3..r8`) uses the vectorized body (`RPS=2` for `r5..r8` keeps
// `ROWS * RPS <= 16` and reads Q6 weights once across M=5..8 with zero stack spills).
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R1Rps4Loader, 6, 1, 4, false)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R2Rps4Loader, 6, 2, 4, false)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R3Rps4Loader, 6, 3, 4, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R4Rps4Loader, 6, 4, 4, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R4Rps2Loader, 6, 4, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R5Rps2Loader, 6, 5, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R6Rps2Loader, 6, 6, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R7Rps2Loader, 6, 7, 2, true)
QS_DEF_ROW_EXACT_SINGLE_LOADER(RowExactQ6G64R8Rps2Loader, 6, 8, 2, true)

#undef QS_DEF_ROW_EXACT_SINGLE_LOADER

// ── 4-projection grouped loaders (Q8-G64) ───────────────────────────────────

#define QS_DEF_ROW_EXACT_GROUP4_LOADER(NAME, BITS, ROWS, RPS, VEC_BODY) \
    struct NAME { \
        typedef RowExactQmvTraits<BITS, ROWS, RPS, true, VEC_BODY> Traits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { \
            return ctx.qs__op_x_in[ctx.col_idx]; \
        } \
    };

// Group4 Q8-G64 M<=4 (`grid.y == 1`, single weight pass from SLC) uses 4 direct-arg `run_tile`
// bodies (single-buffer `!alias.scope`, zero 4-way pointer PHIs, zero live `yp`/`n_sel` across
// the K-loop); M>=5 uses the single-tile vectorized body (`r5..r8_rps2` reads weights ONCE for
// M=5..8 with `ROWS * RPS <= 16` and zero stack spills).
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R1Rps2Loader, 8, 1, 2, false)
struct RowExactGroup4Q8G64R1Rps4Loader {
    typedef RowExactQmvTraits<8, 1, 4, true, false, true> Traits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R2Rps4Loader, 8, 2, 4, false)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R4Rps4M4Loader, 8, 4, 4, false)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R4Rps4Loader, 8, 4, 4, true)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R4Rps2Loader, 8, 4, 2, true)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R5Rps2Loader, 8, 5, 2, true)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R6Rps2Loader, 8, 6, 2, true)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R7Rps2Loader, 8, 7, 2, true)
QS_DEF_ROW_EXACT_GROUP4_LOADER(RowExactGroup4Q8G64R8Rps2Loader, 8, 8, 2, true)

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
    typedef bfloat out_t;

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

    static QS_DEVICE QS_FORCEINLINE void store1(device bfloat* dst, float v) {
        dst[0] = static_cast<bfloat>(v);
    }

    static QS_DEVICE QS_FORCEINLINE void store2(device bfloat* dst, float v0, float v1) {
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(dst) =
            metal::vec<bfloat, 2>(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
    }

    static QS_DEVICE QS_FORCEINLINE void store4(device bfloat* dst, float v0, float v1, float v2, float v3) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst) =
            metal::vec<bfloat, 4>(
                static_cast<bfloat>(v0),
                static_cast<bfloat>(v1),
                static_cast<bfloat>(v2),
                static_cast<bfloat>(v3)
            );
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
    typedef float out_t;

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

    static QS_DEVICE QS_FORCEINLINE void store1(device float* dst, float v) {
        dst[0] = float(static_cast<bfloat>(v));
    }

    static QS_DEVICE QS_FORCEINLINE void store2(device float* dst, float v0, float v1) {
        *reinterpret_cast<device float2*>(dst) =
            float2(float(static_cast<bfloat>(v0)), float(static_cast<bfloat>(v1)));
    }

    static QS_DEVICE QS_FORCEINLINE void store4(device float* dst, float v0, float v1, float v2, float v3) {
        *reinterpret_cast<device float4*>(dst) =
            float4(
                float(static_cast<bfloat>(v0)),
                float(static_cast<bfloat>(v1)),
                float(static_cast<bfloat>(v2)),
                float(static_cast<bfloat>(v3))
            );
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
    typedef bfloat out_t;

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

    static QS_DEVICE QS_FORCEINLINE void store1(device bfloat* dst, float v) {
        dst[0] = static_cast<bfloat>(v);
    }

    static QS_DEVICE QS_FORCEINLINE void store2(device bfloat* dst, float v0, float v1) {
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(dst) =
            metal::vec<bfloat, 2>(static_cast<bfloat>(v0), static_cast<bfloat>(v1));
    }

    static QS_DEVICE QS_FORCEINLINE void store4(device bfloat* dst, float v0, float v1, float v2, float v3) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst) =
            metal::vec<bfloat, 4>(
                static_cast<bfloat>(v0),
                static_cast<bfloat>(v1),
                static_cast<bfloat>(v2),
                static_cast<bfloat>(v3)
            );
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
    static QS_DEVICE QS_FORCEINLINE void run_tile_direct(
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

    template <typename StoreT, int kRps>
    static QS_DEVICE QS_FORCEINLINE void store_row_vec(
        device typename StoreT::out_t* y_row,
        float v0, float v1, float v2, float v3
    ) {
        if constexpr (kRps == 4) {
            StoreT::store4(y_row, v0, v1, v2, v3);
        } else if constexpr (kRps == 2) {
            StoreT::store2(y_row, v0, v1);
        } else {
            StoreT::store1(y_row, v0);
        }
    }

    template <typename StoreT, int kRps>
    static QS_DEVICE QS_FORCEINLINE void store_row_tail(
        device typename StoreT::out_t* y_row,
        uint out_row,
        uint n_out,
        float v0, float v1, float v2, float v3
    ) {
        StoreT::store1(y_row + 0u, v0);
        if constexpr (kRps > 1) {
            if (out_row + 1u < n_out) StoreT::store1(y_row + 1u, v1);
        }
        if constexpr (kRps > 2) {
            if (out_row + 2u < n_out) StoreT::store1(y_row + 2u, v2);
            if (out_row + 3u < n_out) StoreT::store1(y_row + 3u, v3);
        }
    }

    template <typename Traits, typename StoreT>
    static QS_DEVICE QS_FORCEINLINE void run_tile(
        const device bfloat* x,
        const device uint32_t* w,
        const device bfloat* scales,
        const device bfloat* biases,
        device typename StoreT::out_t* y_ptr,
        uint m_dim,
        uint n_out,
        uint k_dim,
        uint tile,
        uint row0,
        uint simd_gid,
        uint simd_lid
    ) {
        constexpr int kRows = Traits::kRows;
        constexpr int kRps = Traits::kRps;
        constexpr int kGs = Traits::kGs;
        constexpr int kPackFactor = Traits::kPackFactor;
        constexpr int kBytesPerPack = Traits::kBytesPerPack;
        constexpr int kPacksPerThread = Traits::kPacksPerThread;
        constexpr int kBlockSize = Traits::kBlockSize;
        constexpr uint kRpsShift = Traits::kRpsShift;
        constexpr uint kTileNShift = Traits::kTileNShift;

        const uint out_row = (tile << kTileNShift) + (simd_gid << kRpsShift);
        if (out_row >= n_out) {
            return;
        }
        const size_t k_stride = size_t(k_dim);
        const size_t in_vec_size_g = size_t(k_dim >> 6);
        const size_t in_vec_size_w = (Traits::kBits == 6)
            ? ((in_vec_size_g << 5) + (in_vec_size_g << 4))
            : (in_vec_size_g << 6);

        const size_t g_lane = size_t(simd_lid >> 3);
        const size_t w_lane = size_t(simd_lid * uint(kPacksPerThread * kBytesPerPack));
        const size_t g_off0 = size_t(out_row) * in_vec_size_g;
        const size_t w_off0 = (Traits::kBits == 6)
            ? ((g_off0 << 5) + (g_off0 << 4))
            : (g_off0 << 6);

        const device bfloat* xp0 = x + size_t(row0) * k_stride + size_t(simd_lid << 3);
        const device bfloat* xp1 = (kRows > 1 && row0 + 1u < m_dim) ? (xp0 + k_stride) : xp0;
        const device bfloat* xp2 = (kRows > 2 && row0 + 2u < m_dim) ? (xp1 + k_stride) : xp0;
        const device bfloat* xp3 = (kRows > 3 && row0 + 3u < m_dim) ? (xp2 + k_stride) : xp0;

        const device uint8_t* ws0 = reinterpret_cast<const device uint8_t*>(w) + w_off0 + w_lane;
        const device bfloat* sc0 = scales + g_off0 + g_lane;
        const device bfloat* bs0 = biases + g_off0 + g_lane;

        const device uint8_t* ws1 = ws0;
        const device bfloat* sc1 = sc0;
        const device bfloat* bs1 = bs0;
        const device uint8_t* ws2 = ws0;
        const device bfloat* sc2 = sc0;
        const device bfloat* bs2 = bs0;
        const device uint8_t* ws3 = ws0;
        const device bfloat* sc3 = sc0;
        const device bfloat* bs3 = bs0;

        if constexpr (kRps > 1) {
            if (out_row + 1u < n_out) {
                ws1 = ws0 + in_vec_size_w;
                sc1 = sc0 + in_vec_size_g;
                bs1 = bs0 + in_vec_size_g;
            }
        }
        if constexpr (kRps > 2) {
            const bool c2_in = (out_row + 2u < n_out);
            ws2 = c2_in ? (ws1 + in_vec_size_w) : ws1;
            sc2 = c2_in ? (sc1 + in_vec_size_g) : sc1;
            bs2 = c2_in ? (bs1 + in_vec_size_g) : bs1;
            const bool c3_in = (out_row + 3u < n_out);
            ws3 = c3_in ? (ws2 + in_vec_size_w) : ws2;
            sc3 = c3_in ? (sc2 + in_vec_size_g) : sc2;
            bs3 = c3_in ? (bs2 + in_vec_size_g) : bs2;
        }

        float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
        float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
        float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;

        constexpr size_t w_step = size_t(kBlockSize) * size_t(kBytesPerPack) / size_t(kPackFactor);
        constexpr size_t g_step = size_t(kBlockSize) / size_t(kGs);

        for (uint k = 0u; k < k_dim; k += uint(kBlockSize)) {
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

        const float v00 = metal::simd_sum(r00);
        float v01 = 0.0f, v02 = 0.0f, v03 = 0.0f;
        if constexpr (kRps > 1) v01 = metal::simd_sum(r01);
        if constexpr (kRps > 2) { v02 = metal::simd_sum(r02); v03 = metal::simd_sum(r03); }

        float v10 = 0.0f, v11 = 0.0f, v12 = 0.0f, v13 = 0.0f;
        if constexpr (kRows > 1) {
            v10 = metal::simd_sum(r10);
            if constexpr (kRps > 1) v11 = metal::simd_sum(r11);
            if constexpr (kRps > 2) { v12 = metal::simd_sum(r12); v13 = metal::simd_sum(r13); }
        }

        float v20 = 0.0f, v21 = 0.0f, v22 = 0.0f, v23 = 0.0f;
        if constexpr (kRows > 2) {
            v20 = metal::simd_sum(r20);
            if constexpr (kRps > 1) v21 = metal::simd_sum(r21);
            if constexpr (kRps > 2) { v22 = metal::simd_sum(r22); v23 = metal::simd_sum(r23); }
        }

        float v30 = 0.0f, v31 = 0.0f, v32 = 0.0f, v33 = 0.0f;
        if constexpr (kRows > 3) {
            v30 = metal::simd_sum(r30);
            if constexpr (kRps > 1) v31 = metal::simd_sum(r31);
            if constexpr (kRps > 2) { v32 = metal::simd_sum(r32); v33 = metal::simd_sum(r33); }
        }

        if (simd_lid == 0u) {
            const size_t n_stride = size_t(n_out);
            device typename StoreT::out_t* y_row = y_ptr + size_t(row0) * n_stride + size_t(out_row);
            if constexpr (kRps == 1) {
                StoreT::store1(y_row, v00);
                if constexpr (kRows > 1) if (row0 + 1u < m_dim) { y_row += n_stride; StoreT::store1(y_row, v10); }
                if constexpr (kRows > 2) if (row0 + 2u < m_dim) { y_row += n_stride; StoreT::store1(y_row, v20); }
                if constexpr (kRows > 3) if (row0 + 3u < m_dim) { y_row += n_stride; StoreT::store1(y_row, v30); }
            } else {
                const bool full_vec_n = (out_row + uint(kRps) <= n_out) && ((n_out & uint(kRps - 1)) == 0u);
                if (full_vec_n) {
                    store_row_vec<StoreT, kRps>(y_row, v00, v01, v02, v03);
                    if constexpr (kRows > 1) if (row0 + 1u < m_dim) { y_row += n_stride; store_row_vec<StoreT, kRps>(y_row, v10, v11, v12, v13); }
                    if constexpr (kRows > 2) if (row0 + 2u < m_dim) { y_row += n_stride; store_row_vec<StoreT, kRps>(y_row, v20, v21, v22, v23); }
                    if constexpr (kRows > 3) if (row0 + 3u < m_dim) { y_row += n_stride; store_row_vec<StoreT, kRps>(y_row, v30, v31, v32, v33); }
                } else {
                    store_row_tail<StoreT, kRps>(y_row, out_row, n_out, v00, v01, v02, v03);
                    if constexpr (kRows > 1) if (row0 + 1u < m_dim) { y_row += n_stride; store_row_tail<StoreT, kRps>(y_row, out_row, n_out, v10, v11, v12, v13); }
                    if constexpr (kRows > 2) if (row0 + 2u < m_dim) { y_row += n_stride; store_row_tail<StoreT, kRps>(y_row, out_row, n_out, v20, v21, v22, v23); }
                    if constexpr (kRows > 3) if (row0 + 3u < m_dim) { y_row += n_stride; store_row_tail<StoreT, kRps>(y_row, out_row, n_out, v30, v31, v32, v33); }
                }
            }
        }
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void step_row_2col_q8(
        const device bfloat* xp,
        qs_hooks::QsRowExactF8 wq0,
        float sv0,
        float bv0,
        qs_hooks::QsRowExactF8 wq1,
        float sv1,
        float bv1,
        thread float& a0,
        thread float& a1
    ) {
        float sum = 0.0f;
        const qs_hooks::QsRowExactF8 xr = Traits::load_x8(xp, sum);
        a0 += sv0 * Traits::wdot8(wq0, xr) + sum * bv0;
        a1 += sv1 * Traits::wdot8(wq1, xr) + sum * bv1;
    }

    template <typename Traits>
    static QS_DEVICE QS_FORCEINLINE void step_row_2col_q6(
        const device bfloat* xp,
        qs_hooks::QsRowExactW12 wq0,
        float sv0,
        float bv0,
        qs_hooks::QsRowExactW12 wq1,
        float sv1,
        float bv1,
        thread float& a0,
        thread float& a1
    ) {
        float sum = 0.0f;
        const qs_hooks::QsRowExactF8 xr = Traits::load_x8(xp, sum);
        a0 += sv0 * Traits::wdot6(wq0, xr) + sum * bv0;
        a1 += sv1 * Traits::wdot6(wq1, xr) + sum * bv1;
    }

    // Streaming-row schedule for `ROWS in 4..8, RPS == 2`: decodes the 2 output columns ONCE
    // per K-block and streams 1 activation row `xr` at a time so live `x` stays at 9 floats
    // (instead of `9 * ROWS` = 72 floats), keeping register count low with 0 stack allocas
    // and 0-ULP bit-exact parity vs `M = 1`.
    template <typename Traits, typename StoreT>
    static QS_DEVICE QS_FORCEINLINE void run_tile_wide_rows(
        const device bfloat* x,
        const device uint32_t* w,
        const device bfloat* scales,
        const device bfloat* biases,
        device typename StoreT::out_t* y_ptr,
        uint m_dim,
        uint n_out,
        uint k_dim,
        uint tile,
        uint row0,
        uint simd_gid,
        uint simd_lid
    ) {
        constexpr int kRows = Traits::kRows;
        constexpr int kRps = Traits::kRps;
        static_assert(kRows >= 4 && kRows <= 8 && kRps == 2, "run_tile_wide_rows serves ROWS in 4..8, RPS == 2");
        constexpr int kGs = Traits::kGs;
        constexpr int kPackFactor = Traits::kPackFactor;
        constexpr int kBytesPerPack = Traits::kBytesPerPack;
        constexpr int kPacksPerThread = Traits::kPacksPerThread;
        constexpr int kBlockSize = Traits::kBlockSize;
        constexpr uint kRpsShift = Traits::kRpsShift;
        constexpr uint kTileNShift = Traits::kTileNShift;

        const uint out_row = (tile << kTileNShift) + (simd_gid << kRpsShift);
        if (out_row >= n_out) {
            return;
        }
        const size_t k_stride = size_t(k_dim);
        const size_t in_vec_size_g = size_t(k_dim >> 6);
        const size_t in_vec_size_w = (Traits::kBits == 6)
            ? ((in_vec_size_g << 5) + (in_vec_size_g << 4))
            : (in_vec_size_g << 6);

        const size_t g_lane = size_t(simd_lid >> 3);
        const size_t w_lane = size_t(simd_lid * uint(kPacksPerThread * kBytesPerPack));
        const size_t g_off0 = size_t(out_row) * in_vec_size_g;
        const size_t w_off0 = (Traits::kBits == 6)
            ? ((g_off0 << 5) + (g_off0 << 4))
            : (g_off0 << 6);

        const device bfloat* xp0 = x + size_t(row0) * k_stride + size_t(simd_lid << 3);
        const uint rem_rows = m_dim - row0;
        const uint ro1 = (1u < rem_rows) ? k_dim : 0u;
        const uint ro2 = (2u < rem_rows) ? (2u * k_dim) : 0u;
        const uint ro3 = (3u < rem_rows) ? (3u * k_dim) : 0u;
        const uint ro4 = (kRows > 4 && 4u < rem_rows) ? (4u * k_dim) : 0u;
        const uint ro5 = (kRows > 5 && 5u < rem_rows) ? (5u * k_dim) : 0u;
        const uint ro6 = (kRows > 6 && 6u < rem_rows) ? (6u * k_dim) : 0u;
        const uint ro7 = (kRows > 7 && 7u < rem_rows) ? (7u * k_dim) : 0u;

        const device uint8_t* ws0 = reinterpret_cast<const device uint8_t*>(w) + w_off0 + w_lane;
        const device bfloat* sc0 = scales + g_off0 + g_lane;
        const device bfloat* bs0 = biases + g_off0 + g_lane;

        const bool c1_in = (out_row + 1u < n_out);
        const device uint8_t* ws1 = c1_in ? (ws0 + in_vec_size_w) : ws0;
        const device bfloat* sc1 = c1_in ? (sc0 + in_vec_size_g) : sc0;
        const device bfloat* bs1 = c1_in ? (bs0 + in_vec_size_g) : bs0;

        float r00 = 0.0f, r01 = 0.0f;
        float r10 = 0.0f, r11 = 0.0f;
        float r20 = 0.0f, r21 = 0.0f;
        float r30 = 0.0f, r31 = 0.0f;
        float r40 = 0.0f, r41 = 0.0f;
        float r50 = 0.0f, r51 = 0.0f;
        float r60 = 0.0f, r61 = 0.0f;
        float r70 = 0.0f, r71 = 0.0f;

        constexpr size_t w_step = size_t(kBlockSize) * size_t(kBytesPerPack) / size_t(kPackFactor);
        constexpr size_t g_step = size_t(kBlockSize) / size_t(kGs);

        for (uint k = 0u; k < k_dim; k += uint(kBlockSize)) {
            const float sv0 = float(sc0[0]);
            const float bv0 = float(bs0[0]);
            const float sv1 = float(sc1[0]);
            const float bv1 = float(bs1[0]);
            if constexpr (Traits::kBits == 6) {
                const qs_hooks::QsRowExactW12 wq0 = Traits::decode_w6(ws0);
                const qs_hooks::QsRowExactW12 wq1 = Traits::decode_w6(ws1);
                step_row_2col_q6<Traits>(xp0, wq0, sv0, bv0, wq1, sv1, bv1, r00, r01);
                step_row_2col_q6<Traits>(xp0 + ro1, wq0, sv0, bv0, wq1, sv1, bv1, r10, r11);
                step_row_2col_q6<Traits>(xp0 + ro2, wq0, sv0, bv0, wq1, sv1, bv1, r20, r21);
                step_row_2col_q6<Traits>(xp0 + ro3, wq0, sv0, bv0, wq1, sv1, bv1, r30, r31);
                if constexpr (kRows > 4) step_row_2col_q6<Traits>(xp0 + ro4, wq0, sv0, bv0, wq1, sv1, bv1, r40, r41);
                if constexpr (kRows > 5) step_row_2col_q6<Traits>(xp0 + ro5, wq0, sv0, bv0, wq1, sv1, bv1, r50, r51);
                if constexpr (kRows > 6) step_row_2col_q6<Traits>(xp0 + ro6, wq0, sv0, bv0, wq1, sv1, bv1, r60, r61);
                if constexpr (kRows > 7) step_row_2col_q6<Traits>(xp0 + ro7, wq0, sv0, bv0, wq1, sv1, bv1, r70, r71);
            } else {
                const qs_hooks::QsRowExactF8 wq0 = Traits::decode_w8(ws0);
                const qs_hooks::QsRowExactF8 wq1 = Traits::decode_w8(ws1);
                step_row_2col_q8<Traits>(xp0, wq0, sv0, bv0, wq1, sv1, bv1, r00, r01);
                step_row_2col_q8<Traits>(xp0 + ro1, wq0, sv0, bv0, wq1, sv1, bv1, r10, r11);
                step_row_2col_q8<Traits>(xp0 + ro2, wq0, sv0, bv0, wq1, sv1, bv1, r20, r21);
                step_row_2col_q8<Traits>(xp0 + ro3, wq0, sv0, bv0, wq1, sv1, bv1, r30, r31);
                if constexpr (kRows > 4) step_row_2col_q8<Traits>(xp0 + ro4, wq0, sv0, bv0, wq1, sv1, bv1, r40, r41);
                if constexpr (kRows > 5) step_row_2col_q8<Traits>(xp0 + ro5, wq0, sv0, bv0, wq1, sv1, bv1, r50, r51);
                if constexpr (kRows > 6) step_row_2col_q8<Traits>(xp0 + ro6, wq0, sv0, bv0, wq1, sv1, bv1, r60, r61);
                if constexpr (kRows > 7) step_row_2col_q8<Traits>(xp0 + ro7, wq0, sv0, bv0, wq1, sv1, bv1, r70, r71);
            }
            xp0 += kBlockSize;
            ws0 += w_step; sc0 += g_step; bs0 += g_step;
            ws1 += w_step; sc1 += g_step; bs1 += g_step;
        }

        const float v00 = metal::simd_sum(r00);
        const float v01 = metal::simd_sum(r01);
        const float v10 = metal::simd_sum(r10);
        const float v11 = metal::simd_sum(r11);
        const float v20 = metal::simd_sum(r20);
        const float v21 = metal::simd_sum(r21);
        const float v30 = metal::simd_sum(r30);
        const float v31 = metal::simd_sum(r31);
        float v40 = 0.0f, v41 = 0.0f;
        float v50 = 0.0f, v51 = 0.0f;
        float v60 = 0.0f, v61 = 0.0f;
        float v70 = 0.0f, v71 = 0.0f;
        if constexpr (kRows > 4) { v40 = metal::simd_sum(r40); v41 = metal::simd_sum(r41); }
        if constexpr (kRows > 5) { v50 = metal::simd_sum(r50); v51 = metal::simd_sum(r51); }
        if constexpr (kRows > 6) { v60 = metal::simd_sum(r60); v61 = metal::simd_sum(r61); }
        if constexpr (kRows > 7) { v70 = metal::simd_sum(r70); v71 = metal::simd_sum(r71); }

        if (simd_lid == 0u) {
            const size_t n_stride = size_t(n_out);
            device typename StoreT::out_t* y_row = y_ptr + size_t(row0) * n_stride + size_t(out_row);
            const bool full_vec_n = (out_row + 2u <= n_out) && ((n_out & 1u) == 0u);
            if (full_vec_n) {
                StoreT::store2(y_row, v00, v01);
                if (1u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v10, v11); }
                if (2u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v20, v21); }
                if (3u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v30, v31); }
                if constexpr (kRows > 4) if (4u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v40, v41); }
                if constexpr (kRows > 5) if (5u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v50, v51); }
                if constexpr (kRows > 6) if (6u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v60, v61); }
                if constexpr (kRows > 7) if (7u < rem_rows) { y_row += n_stride; StoreT::store2(y_row, v70, v71); }
            } else {
                store_row_tail<StoreT, 2>(y_row, out_row, n_out, v00, v01, 0.0f, 0.0f);
                if (1u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v10, v11, 0.0f, 0.0f); }
                if (2u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v20, v21, 0.0f, 0.0f); }
                if (3u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v30, v31, 0.0f, 0.0f); }
                if constexpr (kRows > 4) if (4u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v40, v41, 0.0f, 0.0f); }
                if constexpr (kRows > 5) if (5u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v50, v51, 0.0f, 0.0f); }
                if constexpr (kRows > 6) if (6u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v60, v61, 0.0f, 0.0f); }
                if constexpr (kRows > 7) if (7u < rem_rows) { y_row += n_stride; store_row_tail<StoreT, 2>(y_row, out_row, n_out, v70, v71, 0.0f, 0.0f); }
            }
        }
    }
    // Verbatim port of mlx-serve `src/kernels/qmm/rowqmv_header.metal` + `rowqmv_qmv.metal`
    // (Copyright (c) 2026 David Dalcu, MIT License) for Q8-G64, M=1, RPS=4, `.mlx_safe` exact math.
    // Scalar SSA form (zero C arrays / zero LLVM AIR stack allocas); `kb` and `kg` constant-fold
    // when `k_dim` is specialized via Metal function constant.
    static QS_DEVICE QS_FORCEINLINE float msv_rq_load8(
        const device bfloat* x,
        thread float& xt0, thread float& xt1, thread float& xt2, thread float& xt3,
        thread float& xt4, thread float& xt5, thread float& xt6, thread float& xt7
    ) {
        float sum = 0.0f;
        xt0 = float(x[0]); sum += xt0;
        xt1 = float(x[1]); sum += xt1;
        xt2 = float(x[2]); sum += xt2;
        xt3 = float(x[3]); sum += xt3;
        xt4 = float(x[4]); sum += xt4;
        xt5 = float(x[5]); sum += xt5;
        xt6 = float(x[6]); sum += xt6;
        xt7 = float(x[7]); sum += xt7;
        return sum;
    }

    static QS_DEVICE QS_FORCEINLINE float msv_rq_qdot8(
        const device uint8_t* w,
        float xt0, float xt1, float xt2, float xt3,
        float xt4, float xt5, float xt6, float xt7,
        float scale,
        float bias,
        float sum
    ) {
        float accum = 0.0f;
        accum += xt0 * w[0];
        accum += xt1 * w[1];
        accum += xt2 * w[2];
        accum += xt3 * w[3];
        accum += xt4 * w[4];
        accum += xt5 * w[5];
        accum += xt6 * w[6];
        accum += xt7 * w[7];
        return scale * accum + sum * bias;
    }

    static QS_DEVICE QS_FORCEINLINE void run_tile_msv_rps4_q8(
        const device bfloat* x,
        const device uint32_t* w_u32,
        const device bfloat* scales,
        const device bfloat* biases,
        device bfloat* y_ptr,
        uint n_out,
        uint k_dim,
        uint tile,
        uint simd_gid,
        uint simd_lid
    ) {
        constexpr uint VPL = 8u;
        constexpr uint BPL = 8u;
        constexpr uint BLOCK = 256u; // 32 * VPL
        const uint row0 = (tile * 2u + simd_gid) * 4u;
        if (row0 >= n_out) {
            return;
        }
        const uint kb = k_dim;
        const uint kg = k_dim >> 6;
        const device uint8_t* w = reinterpret_cast<const device uint8_t*>(w_u32) +
            size_t(row0) * size_t(kb) + size_t(simd_lid * BPL);
        const device bfloat* sc = scales + size_t(row0) * size_t(kg) + size_t(simd_lid >> 3);
        const device bfloat* bi = biases + size_t(row0) * size_t(kg) + size_t(simd_lid >> 3);
        const device bfloat* xp = x + size_t(simd_lid * VPL);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (((n_out & 3u) == 0u) || (row0 + 3u < n_out)) {
            for (uint k0 = 0u; k0 < k_dim; k0 += BLOCK) {
                float xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7;
                const float sum = msv_rq_load8(xp, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
                a0 += msv_rq_qdot8(w + 0u * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[0u * kg]), float(bi[0u * kg]), sum);
                a1 += msv_rq_qdot8(w + 1u * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[1u * kg]), float(bi[1u * kg]), sum);
                a2 += msv_rq_qdot8(w + 2u * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[2u * kg]), float(bi[2u * kg]), sum);
                a3 += msv_rq_qdot8(w + 3u * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[3u * kg]), float(bi[3u * kg]), sum);
                w += 32u * BPL;
                sc += BLOCK >> 6;
                bi += BLOCK >> 6;
                xp += BLOCK;
            }
            a0 = metal::simd_sum(a0);
            a1 = metal::simd_sum(a1);
            a2 = metal::simd_sum(a2);
            a3 = metal::simd_sum(a3);
            if (simd_lid == 0u) {
                y_ptr[row0 + 0u] = bfloat(a0);
                y_ptr[row0 + 1u] = bfloat(a1);
                y_ptr[row0 + 2u] = bfloat(a2);
                y_ptr[row0 + 3u] = bfloat(a3);
            }
        } else {
            const uint rem = n_out - row0;
            const uint o1 = (rem > 1u) ? 1u : 0u;
            const uint o2 = (rem > 2u) ? 2u : 0u;
            for (uint k0 = 0u; k0 < k_dim; k0 += BLOCK) {
                float xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7;
                const float sum = msv_rq_load8(xp, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7);
                a0 += msv_rq_qdot8(w, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[0]), float(bi[0]), sum);
                a1 += msv_rq_qdot8(w + o1 * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[o1 * kg]), float(bi[o1 * kg]), sum);
                a2 += msv_rq_qdot8(w + o2 * kb, xt0, xt1, xt2, xt3, xt4, xt5, xt6, xt7, float(sc[o2 * kg]), float(bi[o2 * kg]), sum);
                w += 32u * BPL;
                sc += BLOCK >> 6;
                bi += BLOCK >> 6;
                xp += BLOCK;
            }
            a0 = metal::simd_sum(a0);
            a1 = metal::simd_sum(a1);
            a2 = metal::simd_sum(a2);
            if (simd_lid == 0u) {
                y_ptr[row0] = bfloat(a0);
                if (rem > 1u) y_ptr[row0 + 1u] = bfloat(a1);
                if (rem > 2u) y_ptr[row0 + 2u] = bfloat(a2);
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
        if constexpr (Traits::kMsvRps4) {
            const uint tile = QS_BLOCK_IDX_Y();
            const uint sg = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint k_dim = p.qs__op_k_dim;
            const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
            if constexpr (!Traits::is_group4) {
                run_tile_msv_rps4_q8(
                    x,
                    reinterpret_cast<const device uint32_t*>(b.qs__op_w_q),
                    reinterpret_cast<const device bfloat*>(b.qs__op_scales),
                    reinterpret_cast<const device bfloat*>(b.qs__op_biases),
                    reinterpret_cast<device bfloat*>(b.qs__op_y_out),
                    p.qs__op_n_dim, k_dim, tile, sg, lane
                );
            } else {
                const uint n0 = p.qs__op_n0_dim;
                const uint n1 = p.qs__op_n1_dim;
                const uint n2 = p.qs__op_n2_dim;
                const uint n3 = p.qs__op_n3_dim;
                const uint t0 = (n0 + 7u) >> 3;
                const uint t1 = (n1 + 7u) >> 3;
                const uint t2 = (n2 + 7u) >> 3;
                if (tile < t0) {
                    run_tile_msv_rps4_q8(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w0),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s0),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b0),
                        reinterpret_cast<device bfloat*>(b.qs__op_y0),
                        n0, k_dim, tile, sg, lane
                    );
                } else if (tile < t0 + t1) {
                    run_tile_msv_rps4_q8(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w1),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s1),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b1),
                        reinterpret_cast<device bfloat*>(b.qs__op_y1),
                        n1, k_dim, tile - t0, sg, lane
                    );
                } else if (tile < t0 + t1 + t2) {
                    run_tile_msv_rps4_q8(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w2),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s2),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b2),
                        reinterpret_cast<device bfloat*>(b.qs__op_y2),
                        n2, k_dim, tile - t0 - t1, sg, lane
                    );
                } else {
                    run_tile_msv_rps4_q8(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w3),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s3),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b3),
                        reinterpret_cast<device bfloat*>(b.qs__op_y3),
                        n3, k_dim, tile - t0 - t1 - t2, sg, lane
                    );
                }
            }
            return;
        }
        if constexpr (!Traits::kVecBody) {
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
                run_tile_direct<Traits, StoreT>(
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
                    run_tile_direct<Traits, StoreT>(
                        b, x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w0),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s0),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b0),
                        0, m_dim, n0, k_dim, tile, row0, sg, lane
                    );
                } else if (tile < t0 + t1) {
                    run_tile_direct<Traits, StoreT>(
                        b, x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w1),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s1),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b1),
                        1, m_dim, n1, k_dim, tile - t0, row0, sg, lane
                    );
                } else if (tile < t0 + t1 + t2) {
                    run_tile_direct<Traits, StoreT>(
                        b, x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w2),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s2),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b2),
                        2, m_dim, n2, k_dim, tile - t0 - t1, row0, sg, lane
                    );
                } else {
                    run_tile_direct<Traits, StoreT>(
                        b, x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w3),
                        reinterpret_cast<const device bfloat*>(b.qs__op_s3),
                        reinterpret_cast<const device bfloat*>(b.qs__op_b3),
                        3, m_dim, n3, k_dim, tile - t0 - t1 - t2, row0, sg, lane
                    );
                }
            }
            return;
        } else {
            constexpr uint kRows = uint(Traits::kRows);
            constexpr uint kTileN = uint(2 * Traits::kRps);
            constexpr uint kTileNShift = Traits::kTileNShift;
            const uint row0 = QS_BLOCK_IDX_Y() * kRows;
            const uint tile = QS_BLOCK_IDX_Z();
            const uint sg = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint m_dim = p.qs__op_m_dim;
            const uint k_dim = p.qs__op_k_dim;
            if (row0 >= m_dim) {
                return;
            }
            const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);

            if constexpr (!Traits::is_group4) {
                if constexpr (Traits::kStreamRows) {
                    run_tile_wide_rows<Traits, StoreT>(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w_q),
                        reinterpret_cast<const device bfloat*>(b.qs__op_scales),
                        reinterpret_cast<const device bfloat*>(b.qs__op_biases),
                        reinterpret_cast<device typename StoreT::out_t*>(b.qs__op_y_out),
                        m_dim, p.qs__op_n_dim, k_dim, tile, row0, sg, lane
                    );
                } else {
                    run_tile<Traits, StoreT>(
                        x,
                        reinterpret_cast<const device uint32_t*>(b.qs__op_w_q),
                        reinterpret_cast<const device bfloat*>(b.qs__op_scales),
                        reinterpret_cast<const device bfloat*>(b.qs__op_biases),
                        reinterpret_cast<device typename StoreT::out_t*>(b.qs__op_y_out),
                        m_dim, p.qs__op_n_dim, k_dim, tile, row0, sg, lane
                    );
                }
            } else {
                const uint n0 = p.qs__op_n0_dim;
                const uint n1 = p.qs__op_n1_dim;
                const uint n2 = p.qs__op_n2_dim;
                const uint n3 = p.qs__op_n3_dim;
                const uint t0 = (n0 + (kTileN - 1u)) >> kTileNShift;
                const uint t1 = (n1 + (kTileN - 1u)) >> kTileNShift;
                const uint t2 = (n2 + (kTileN - 1u)) >> kTileNShift;
                const uint t01 = t0 + t1;
                const uint t012 = t01 + t2;

                const device uint32_t* wp;
                const device bfloat* sp;
                const device bfloat* bp;
                device bfloat* yp;
                uint n_sel;
                uint ltile;
                if (tile < t0) {
                    wp = reinterpret_cast<const device uint32_t*>(b.qs__op_w0);
                    sp = reinterpret_cast<const device bfloat*>(b.qs__op_s0);
                    bp = reinterpret_cast<const device bfloat*>(b.qs__op_b0);
                    yp = reinterpret_cast<device bfloat*>(b.qs__op_y0);
                    n_sel = n0;
                    ltile = tile;
                } else if (tile < t01) {
                    wp = reinterpret_cast<const device uint32_t*>(b.qs__op_w1);
                    sp = reinterpret_cast<const device bfloat*>(b.qs__op_s1);
                    bp = reinterpret_cast<const device bfloat*>(b.qs__op_b1);
                    yp = reinterpret_cast<device bfloat*>(b.qs__op_y1);
                    n_sel = n1;
                    ltile = tile - t0;
                } else if (tile < t012) {
                    wp = reinterpret_cast<const device uint32_t*>(b.qs__op_w2);
                    sp = reinterpret_cast<const device bfloat*>(b.qs__op_s2);
                    bp = reinterpret_cast<const device bfloat*>(b.qs__op_b2);
                    yp = reinterpret_cast<device bfloat*>(b.qs__op_y2);
                    n_sel = n2;
                    ltile = tile - t01;
                } else {
                    wp = reinterpret_cast<const device uint32_t*>(b.qs__op_w3);
                    sp = reinterpret_cast<const device bfloat*>(b.qs__op_s3);
                    bp = reinterpret_cast<const device bfloat*>(b.qs__op_b3);
                    yp = reinterpret_cast<device bfloat*>(b.qs__op_y3);
                    n_sel = n3;
                    ltile = tile - t012;
                }
                if constexpr (Traits::kStreamRows) {
                    run_tile_wide_rows<Traits, StoreT>(
                        x, wp, sp, bp, yp,
                        m_dim, n_sel, k_dim, ltile, row0, sg, lane
                    );
                } else {
                    run_tile<Traits, StoreT>(
                        x, wp, sp, bp, yp,
                        m_dim, n_sel, k_dim, ltile, row0, sg, lane
                    );
                }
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
