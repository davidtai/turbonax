// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (load_vector / qdot / qmv_fast_impl / qmv_loop / affine_dequantize),
// Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
// Single-owner parameterized MLX affine quantized weight unpacker & TGP tile loader
// (`BITS in {2, 4, 6, 8}`, `GROUP_SIZE in {32, 64, 128}`) for `turbonax_nax_bf16`.
//
// Packing contract (matches Apple MLX `quantized.h` `affine_dequantize` bit-for-bit):
//   - w_q:      [N, K * BITS / 32] uint32 packed LSB-first along K
//               (Q6 packs 4 values into 3 consecutive bytes / 16 values into 3 uint32 words)
//   - w_scales: [N, K / GROUP_SIZE] bfloat16 per-group scale
//   - w_biases: [N, K / GROUP_SIZE] bfloat16 per-group bias
//   - dequant:  w_bf16 = scale * q + bias
//
// Combines:
//   1. `MlxAffineLoaderImpl<BITS, GROUP_SIZE>`: row-selective embedding gather unpacker
//      (`dequant_embed_pack`) for `MlxAffineEmbedGatherCore`.
//   2. `MlxAffineG64LoaderImpl<BITS>`: double-buffered padded threadgroup SRAM tile loader
//      (`init` / `fetch` / `store_tgp`, stride = BK + 8) for `NaxBf16MatmulCore` and
//      `NaxBf16MoeCore`.

#ifndef QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
#define QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP

namespace qs_mlx_affine_detail {

template <qs_u32 BITS, qs_u32 GROUP_SIZE>
struct MlxAffineLoaderImpl {
    QS_STATIC_CONSTEXPR qs_u32 bits = BITS;
    QS_STATIC_CONSTEXPR qs_u32 group_size = GROUP_SIZE;
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = (BITS == 6u) ? 4u : (32u / BITS);
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = (BITS == 6u) ? 3u : 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_scales[0];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Row-Selective Embedding Gather Unpacker (matches MLX `affine_dequantize` bit-for-bit).
    // Unpacks `pack_factor_32` elements (`Q8 -> 4` via `uint32_t`, `Q6 -> 4` via 3 bytes,
    // `Q4 -> 8` via `uint32_t`) using MLX's exact `bfloat` `affine_dequantize` expression.
    static QS_DEVICE QS_FORCEINLINE void dequant_embed_pack(
        const device uint8_t* w_byte,
        bfloat scale,
        bfloat bias,
        device bfloat* out
    ) {
        if constexpr (BITS == 6u) {
            const uint8_t b0 = w_byte[0];
            const uint8_t b1 = w_byte[1];
            const uint8_t b2 = w_byte[2];
            out[0] = (b0 & 0x3fu) * scale + bias;
            out[1] = (((b0 >> 6) & 0x03u) + ((b1 & 0x0fu) << 2)) * scale + bias;
            out[2] = (((b1 >> 4) & 0x0fu) + ((b2 & 0x03u) << 4)) * scale + bias;
            out[3] = ((b2 >> 2) & 0x3fu) * scale + bias;
        } else if constexpr (BITS == 4u) {
            const uint32_t word = *reinterpret_cast<const device uint32_t*>(w_byte);
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < 8u; ++i) {
                const uint8_t q = static_cast<uint8_t>((word >> (i * 4u)) & 0x0fu);
                out[i] = scale * q + bias;
            }
        } else if constexpr (BITS == 8u) {
            const uchar4 d = as_type<uchar4>(*reinterpret_cast<const device uint32_t*>(w_byte));
            out[0] = scale * d.x + bias;
            out[1] = scale * d.y + bias;
            out[2] = scale * d.z + bias;
            out[3] = scale * d.w + bias;
        }
    }

    // Vectorized 16-element Q8 dequantization (`uint4` -> `2 x uint4` BF16).
    // Exact MLX `affine_dequantize` (`scale * d + bias` in `bfloat`, 0-ULP under `.mlx_safe`).
    static QS_DEVICE QS_FORCEINLINE void dequant_pack16(
        const device uint4* w_u4,
        bfloat scale,
        bfloat bias,
        device uint4* out_u4
    ) {
        if constexpr (BITS == 8u) {
            const uint4 w = *w_u4;
            const uchar4 d0 = as_type<uchar4>(w.x);
            const uchar4 d1 = as_type<uchar4>(w.y);
            const uchar4 d2 = as_type<uchar4>(w.z);
            const uchar4 d3 = as_type<uchar4>(w.w);
            const vec<bfloat, 4> b0(
                scale * d0.x + bias,
                scale * d0.y + bias,
                scale * d0.z + bias,
                scale * d0.w + bias
            );
            const vec<bfloat, 4> b1(
                scale * d1.x + bias,
                scale * d1.y + bias,
                scale * d1.z + bias,
                scale * d1.w + bias
            );
            const vec<bfloat, 4> b2(
                scale * d2.x + bias,
                scale * d2.y + bias,
                scale * d2.z + bias,
                scale * d2.w + bias
            );
            const vec<bfloat, 4> b3(
                scale * d3.x + bias,
                scale * d3.y + bias,
                scale * d3.z + bias,
                scale * d3.w + bias
            );
            out_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            out_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        }
    }

    // Exact MLX 0.33.0 `quantized.h` `load_vector` + `qdot` + `qmv_fast_impl`/`qmv_loop`
    // row traversal (`FAST = true` for K % (pack_factor * 2 * 32) == 0, `FAST = false` otherwise).
    // Rows `[0, NA)` read `(wa, sa, ba)` starting at `row_a`; rows `[NA, NA + NB)` read
    // `(wb, sb, bb)` starting at `row_b`. Leaves each row's `simd_sum` in `result[row]`.
    struct QmvVec {
        float4 v0;
        float4 v1;
        float4 v2;
        float4 v3;
    };

    static QS_DEVICE QS_FORCEINLINE void qmv_load_chunk4(
        const device bfloat* x,
        thread float4& v,
        thread float& sum
    ) {
        const float x0 = float(x[0]);
        const float x1 = float(x[1]);
        const float x2 = float(x[2]);
        const float x3 = float(x[3]);
        if constexpr (BITS == 4u) {
            sum += x0 + x1 + x2 + x3;
            v = float4(x0, x1 / 16.0f, x2 / 256.0f, x3 / 4096.0f);
        } else if constexpr (BITS == 8u) {
            sum += x0;
            sum += x1;
            sum += x2;
            sum += x3;
            v = float4(x0, x1, x2, x3);
        }
    }

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE float qmv_load_vector(
        const device bfloat* x,
        thread QmvVec& xv
    ) {
        QS_STATIC_ASSERT(VPT == 4 || VPT == 8 || VPT == 16, "qmv_load_vector supports VPT in {4, 8, 16}");
        float sum = 0.0f;
        qmv_load_chunk4(x, xv.v0, sum);
        if constexpr (VPT >= 8) {
            qmv_load_chunk4(x + 4, xv.v1, sum);
        }
        if constexpr (VPT >= 16) {
            qmv_load_chunk4(x + 8, xv.v2, sum);
            qmv_load_chunk4(x + 12, xv.v3, sum);
        }
        return sum;
    }

    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_q4_u16(
        uint16_t w0,
        float4 v,
        thread float& accum
    ) {
        accum += (v.x * (w0 & 0x000fu) +
                  v.y * (w0 & 0x00f0u) +
                  v.z * (w0 & 0x0f00u) +
                  v.w * (w0 & 0xf000u));
    }

    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_chunk4(
        const device uint8_t* w,
        float4 v,
        thread float& accum
    ) {
        if constexpr (BITS == 4u) {
            const uint16_t w0 = *reinterpret_cast<const device uint16_t*>(w);
            qmv_qdot_q4_u16(w0, v, accum);
        } else if constexpr (BITS == 8u) {
            accum += v.x * w[0];
            accum += v.y * w[1];
            accum += v.z * w[2];
            accum += v.w * w[3];
        }
    }

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE float qmv_qdot(
        const device uint8_t* w,
        const thread QmvVec& xv,
        float scale,
        float bias,
        float sum
    ) {
        constexpr int CHUNK_BYTES = (BITS == 4u) ? 2 : 4;
        float accum = 0.0f;
        qmv_qdot_chunk4(w, xv.v0, accum);
        if constexpr (VPT >= 8) {
            qmv_qdot_chunk4(w + CHUNK_BYTES, xv.v1, accum);
        }
        if constexpr (VPT >= 16) {
            qmv_qdot_chunk4(w + 2 * CHUNK_BYTES, xv.v2, accum);
            qmv_qdot_chunk4(w + 3 * CHUNK_BYTES, xv.v3, accum);
        }
        return scale * accum + sum * bias;
    }

    template <int VPT, int NA, int NB>
    static QS_DEVICE QS_FORCEINLINE void qmv_step_rows(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        const device uint8_t* wb,
        const device bfloat* sb,
        const device bfloat* bb,
        size_t in_vec_size_w,
        size_t in_vec_size_g,
        const thread QmvVec& xv,
        float sum,
        thread float& r0,
        thread float& r1,
        thread float& r2,
        thread float& r3
    ) {
        if constexpr (NA >= 1) {
            r0 += qmv_qdot<VPT>(wa, xv, float(sa[0]), float(ba[0]), sum);
        }
        if constexpr (NA >= 2) {
            r1 += qmv_qdot<VPT>(wa + in_vec_size_w, xv, float(sa[in_vec_size_g]), float(ba[in_vec_size_g]), sum);
        }
        if constexpr (NA >= 3) {
            r2 += qmv_qdot<VPT>(wa + 2u * in_vec_size_w, xv, float(sa[2u * in_vec_size_g]), float(ba[2u * in_vec_size_g]), sum);
        }
        if constexpr (NA >= 4) {
            r3 += qmv_qdot<VPT>(wa + 3u * in_vec_size_w, xv, float(sa[3u * in_vec_size_g]), float(ba[3u * in_vec_size_g]), sum);
        }
        if constexpr (NB >= 1) {
            const float val = qmv_qdot<VPT>(wb, xv, float(sb[0]), float(bb[0]), sum);
            if constexpr (NA == 1) r1 += val;
            else if constexpr (NA == 2) r2 += val;
            else if constexpr (NA == 3) r3 += val;
        }
        if constexpr (NB >= 2) {
            const float val = qmv_qdot<VPT>(wb + in_vec_size_w, xv, float(sb[in_vec_size_g]), float(bb[in_vec_size_g]), sum);
            if constexpr (NA == 1) r2 += val;
            else if constexpr (NA == 2) r3 += val;
        }
    }

    template <bool FAST, int NA, int NB>
    static QS_DEVICE QS_FORCEINLINE float4 qmv_rows(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        size_t row_a,
        const device uint8_t* wb,
        const device bfloat* sb,
        const device bfloat* bb,
        size_t row_b,
        const device bfloat* x,
        int K,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 8u, "qmv_rows supports 4-bit and 8-bit affine loaders");
        QS_STATIC_ASSERT(NA >= 1 && NB >= 0 && (NA + NB) <= 4, "qmv_rows supports 1..4 total output rows");
        constexpr int PACK_FACTOR = static_cast<int>(pack_factor_32);
        constexpr int BYTES_PER_PACK = static_cast<int>(bytes_per_pack_32);
        constexpr int GS = static_cast<int>(GROUP_SIZE);
        constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        QS_STATIC_ASSERT((GS % VALUES_PER_THREAD) == 0, "GROUP_SIZE must be divisible by VALUES_PER_THREAD");

        const size_t in_vec_size_w = static_cast<size_t>(K) * static_cast<size_t>(BYTES_PER_PACK) / static_cast<size_t>(PACK_FACTOR);
        const size_t in_vec_size_g = static_cast<size_t>(K) / static_cast<size_t>(GS);
        const size_t lane_w = static_cast<size_t>(simd_lid) * static_cast<size_t>(PACKS_PER_THREAD * BYTES_PER_PACK);
        const size_t lane_g = static_cast<size_t>(simd_lid) / static_cast<size_t>(SCALE_STEP_PER_THREAD);

        wa += row_a * in_vec_size_w + lane_w;
        sa += row_a * in_vec_size_g + lane_g;
        ba += row_a * in_vec_size_g + lane_g;
        if constexpr (NB > 0) {
            wb += row_b * in_vec_size_w + lane_w;
            sb += row_b * in_vec_size_g + lane_g;
            bb += row_b * in_vec_size_g + lane_g;
        }
        x += static_cast<size_t>(simd_lid) * static_cast<size_t>(VALUES_PER_THREAD);

        float r0 = 0.0f;
        float r1 = 0.0f;
        float r2 = 0.0f;
        float r3 = 0.0f;

        int k = 0;
        const int full_limit = FAST ? K : (K - BLOCK_SIZE + 1);
        for (; k < full_limit; k += BLOCK_SIZE) {
            QmvVec xv;
            const float sum = qmv_load_vector<VALUES_PER_THREAD>(x, xv);
            qmv_step_rows<VALUES_PER_THREAD, NA, NB>(
                wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, xv, sum, r0, r1, r2, r3
            );
            wa += static_cast<size_t>(BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR);
            sa += static_cast<size_t>(BLOCK_SIZE / GS);
            ba += static_cast<size_t>(BLOCK_SIZE / GS);
            if constexpr (NB > 0) {
                wb += static_cast<size_t>(BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR);
                sb += static_cast<size_t>(BLOCK_SIZE / GS);
                bb += static_cast<size_t>(BLOCK_SIZE / GS);
            }
            x += BLOCK_SIZE;
        }
        if constexpr (!FAST) {
            if (k < K && static_cast<int>(simd_lid) * VALUES_PER_THREAD < (K - k)) {
                QmvVec xv;
                const float sum = qmv_load_vector<VALUES_PER_THREAD>(x, xv);
                qmv_step_rows<VALUES_PER_THREAD, NA, NB>(
                    wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, xv, sum, r0, r1, r2, r3
                );
            }
        }
        r0 = metal::simd_sum(r0);
        if constexpr (NA + NB >= 2) r1 = metal::simd_sum(r1);
        if constexpr (NA + NB >= 3) r2 = metal::simd_sum(r2);
        if constexpr (NA + NB >= 4) r3 = metal::simd_sum(r3);
        return float4(r0, r1, r2, r3);
    }

    // Register-cached weight slice for one output row at one K-step (`VPT` elements).
    // Preserves 0-ULP bit-identical arithmetic to `qmv_qdot` while loading weights,
    // scale, and bias from device memory ONCE across up to 8 input vectors (0 allocas).
    struct QmvWeightCache {
        uint32_t w0;
        uint32_t w1;
        float scale;
        float bias;
    };

    // Per-input-row output bundle (`m0..m7`, each holding up to 4 output rows in `.xyzw`).
    struct QmvMulti8Result {
        float4 m0;
        float4 m1;
        float4 m2;
        float4 m3;
        float4 m4;
        float4 m5;
        float4 m6;
        float4 m7;
    };

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE QmvWeightCache qmv_load_weight(
        const device uint8_t* w,
        const device bfloat* s,
        const device bfloat* b
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 8u, "qmv_load_weight supports 4-bit and 8-bit");
        QS_STATIC_ASSERT(VPT == 4 || VPT == 8 || VPT == 16, "qmv_load_weight supports VPT in {4, 8, 16}");
        QmvWeightCache wc;
        wc.scale = float(s[0]);
        wc.bias = float(b[0]);
        if constexpr (BITS == 4u) {
            if constexpr (VPT == 16) {
                const device uint32_t* wu = reinterpret_cast<const device uint32_t*>(w);
                wc.w0 = wu[0];
                wc.w1 = wu[1];
            } else if constexpr (VPT == 8) {
                wc.w0 = *reinterpret_cast<const device uint32_t*>(w);
                wc.w1 = 0u;
            } else {
                wc.w0 = static_cast<uint32_t>(*reinterpret_cast<const device uint16_t*>(w));
                wc.w1 = 0u;
            }
        } else {
            const device uint32_t* wu = reinterpret_cast<const device uint32_t*>(w);
            if constexpr (VPT == 8) {
                wc.w0 = wu[0];
                wc.w1 = wu[1];
            } else {
                wc.w0 = wu[0];
                wc.w1 = 0u;
            }
        }
        return wc;
    }

    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_q8_u32(
        uint32_t word,
        float4 v,
        thread float& accum
    ) {
        const uchar4 d = as_type<uchar4>(word);
        accum += v.x * d.x;
        accum += v.y * d.y;
        accum += v.z * d.z;
        accum += v.w * d.w;
    }

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE float qmv_qdot_cached(
        QmvWeightCache wc,
        const thread QmvVec& xv,
        float sum
    ) {
        float accum = 0.0f;
        if constexpr (BITS == 4u) {
            qmv_qdot_q4_u16(static_cast<uint16_t>(wc.w0 & 0xffffu), xv.v0, accum);
            if constexpr (VPT >= 8) {
                qmv_qdot_q4_u16(static_cast<uint16_t>(wc.w0 >> 16), xv.v1, accum);
            }
            if constexpr (VPT >= 16) {
                qmv_qdot_q4_u16(static_cast<uint16_t>(wc.w1 & 0xffffu), xv.v2, accum);
                qmv_qdot_q4_u16(static_cast<uint16_t>(wc.w1 >> 16), xv.v3, accum);
            }
        } else if constexpr (BITS == 8u) {
            qmv_qdot_q8_u32(wc.w0, xv.v0, accum);
            if constexpr (VPT >= 8) {
                qmv_qdot_q8_u32(wc.w1, xv.v1, accum);
            }
        }
        return wc.scale * accum + sum * wc.bias;
    }

    template <int VPT, int NA, int NB>
    static QS_DEVICE QS_FORCEINLINE void qmv_load_weight_set(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        const device uint8_t* wb,
        const device bfloat* sb,
        const device bfloat* bb,
        size_t in_vec_size_w,
        size_t in_vec_size_g,
        thread QmvWeightCache& wc0,
        thread QmvWeightCache& wc1,
        thread QmvWeightCache& wc2,
        thread QmvWeightCache& wc3
    ) {
        if constexpr (NA >= 1) {
            wc0 = qmv_load_weight<VPT>(wa, sa, ba);
        }
        if constexpr (NA >= 2) {
            wc1 = qmv_load_weight<VPT>(wa + in_vec_size_w, sa + in_vec_size_g, ba + in_vec_size_g);
        }
        if constexpr (NA >= 3) {
            wc2 = qmv_load_weight<VPT>(wa + 2u * in_vec_size_w, sa + 2u * in_vec_size_g, ba + 2u * in_vec_size_g);
        }
        if constexpr (NA >= 4) {
            wc3 = qmv_load_weight<VPT>(wa + 3u * in_vec_size_w, sa + 3u * in_vec_size_g, ba + 3u * in_vec_size_g);
        }
        if constexpr (NB >= 1) {
            const QmvWeightCache wb0 = qmv_load_weight<VPT>(wb, sb, bb);
            if constexpr (NA == 1) wc1 = wb0;
            else if constexpr (NA == 2) wc2 = wb0;
            else if constexpr (NA == 3) wc3 = wb0;
        }
        if constexpr (NB >= 2) {
            const QmvWeightCache wb1 = qmv_load_weight<VPT>(wb + in_vec_size_w, sb + in_vec_size_g, bb + in_vec_size_g);
            if constexpr (NA == 1) wc2 = wb1;
            else if constexpr (NA == 2) wc3 = wb1;
        }
        (void)wb;
        (void)sb;
        (void)bb;
        (void)in_vec_size_w;
        (void)in_vec_size_g;
        (void)wc1;
        (void)wc2;
        (void)wc3;
    }

    template <int VPT, int NROWS>
    static QS_DEVICE QS_FORCEINLINE void qmv_accum_cached_one_x(
        const device bfloat* xp,
        QmvWeightCache wc0,
        QmvWeightCache wc1,
        QmvWeightCache wc2,
        QmvWeightCache wc3,
        thread float4& acc
    ) {
        QmvVec xv;
        const float sum = qmv_load_vector<VPT>(xp, xv);
        if constexpr (NROWS >= 1) acc.x += qmv_qdot_cached<VPT>(wc0, xv, sum);
        if constexpr (NROWS >= 2) acc.y += qmv_qdot_cached<VPT>(wc1, xv, sum);
        if constexpr (NROWS >= 3) acc.z += qmv_qdot_cached<VPT>(wc2, xv, sum);
        if constexpr (NROWS >= 4) acc.w += qmv_qdot_cached<VPT>(wc3, xv, sum);
        (void)wc1;
        (void)wc2;
        (void)wc3;
    }

    template <int NROWS>
    static QS_DEVICE QS_FORCEINLINE float4 qmv_simd_sum_f4(float4 v) {
        v.x = metal::simd_sum(v.x);
        if constexpr (NROWS >= 2) v.y = metal::simd_sum(v.y);
        if constexpr (NROWS >= 3) v.z = metal::simd_sum(v.z);
        if constexpr (NROWS >= 4) v.w = metal::simd_sum(v.w);
        return v;
    }

    // Weight-dedup multi-row QMV over a warp-uniform 8-bit `row_mask` of strided input rows
    // (`x_win + r * x_stride`). Loads each K-step weight tile ONCE into registers and reuses it
    // across all active rows in `row_mask` with 0-ULP parity to `qmv_rows` and 0 stack allocas.
    template <bool FAST, int NA, int NB>
    static QS_DEVICE QS_FORCEINLINE QmvMulti8Result qmv_rows_masked8(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        size_t row_a,
        const device uint8_t* wb,
        const device bfloat* sb,
        const device bfloat* bb,
        size_t row_b,
        const device bfloat* x_win,
        size_t x_stride,
        int K,
        uint row_mask,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 8u, "qmv_rows_masked8 supports 4-bit and 8-bit affine loaders");
        QS_STATIC_ASSERT(NA >= 1 && NB >= 0 && (NA + NB) <= 4, "qmv_rows_masked8 supports 1..4 total output rows");
        constexpr int NROWS = NA + NB;
        constexpr int PACK_FACTOR = static_cast<int>(pack_factor_32);
        constexpr int BYTES_PER_PACK = static_cast<int>(bytes_per_pack_32);
        constexpr int GS = static_cast<int>(GROUP_SIZE);
        constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        QS_STATIC_ASSERT((GS % VALUES_PER_THREAD) == 0, "GROUP_SIZE must be divisible by VALUES_PER_THREAD");

        const size_t in_vec_size_w = static_cast<size_t>(K) * static_cast<size_t>(BYTES_PER_PACK) / static_cast<size_t>(PACK_FACTOR);
        const size_t in_vec_size_g = static_cast<size_t>(K) / static_cast<size_t>(GS);
        const size_t lane_w = static_cast<size_t>(simd_lid) * static_cast<size_t>(PACKS_PER_THREAD * BYTES_PER_PACK);
        const size_t lane_g = static_cast<size_t>(simd_lid) / static_cast<size_t>(SCALE_STEP_PER_THREAD);

        wa += row_a * in_vec_size_w + lane_w;
        sa += row_a * in_vec_size_g + lane_g;
        ba += row_a * in_vec_size_g + lane_g;
        if constexpr (NB > 0) {
            wb += row_b * in_vec_size_w + lane_w;
            sb += row_b * in_vec_size_g + lane_g;
            bb += row_b * in_vec_size_g + lane_g;
        }
        (void)row_b;
        const device bfloat* x_base = x_win + static_cast<size_t>(simd_lid) * static_cast<size_t>(VALUES_PER_THREAD);

        QmvMulti8Result res;
        res.m0 = float4(0.0f); res.m1 = float4(0.0f); res.m2 = float4(0.0f); res.m3 = float4(0.0f);
        res.m4 = float4(0.0f); res.m5 = float4(0.0f); res.m6 = float4(0.0f); res.m7 = float4(0.0f);

        int k = 0;
        const int full_limit = FAST ? K : (K - BLOCK_SIZE + 1);
        for (; k < full_limit; k += BLOCK_SIZE) {
            QmvWeightCache wc0 = { 0u, 0u, 0.0f, 0.0f };
            QmvWeightCache wc1 = wc0;
            QmvWeightCache wc2 = wc0;
            QmvWeightCache wc3 = wc0;
            qmv_load_weight_set<VALUES_PER_THREAD, NA, NB>(
                wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, wc0, wc1, wc2, wc3
            );
            const device bfloat* xk = x_base + static_cast<size_t>(k);
            if (row_mask & 0x01u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 0u * x_stride, wc0, wc1, wc2, wc3, res.m0);
            if (row_mask & 0x02u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 1u * x_stride, wc0, wc1, wc2, wc3, res.m1);
            if (row_mask & 0x04u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 2u * x_stride, wc0, wc1, wc2, wc3, res.m2);
            if (row_mask & 0x08u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 3u * x_stride, wc0, wc1, wc2, wc3, res.m3);
            if (row_mask & 0xF0u) {
                if (row_mask & 0x10u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 4u * x_stride, wc0, wc1, wc2, wc3, res.m4);
                if (row_mask & 0x20u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 5u * x_stride, wc0, wc1, wc2, wc3, res.m5);
                if (row_mask & 0x40u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 6u * x_stride, wc0, wc1, wc2, wc3, res.m6);
                if (row_mask & 0x80u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 7u * x_stride, wc0, wc1, wc2, wc3, res.m7);
            }
            wa += static_cast<size_t>(BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR);
            sa += static_cast<size_t>(BLOCK_SIZE / GS);
            ba += static_cast<size_t>(BLOCK_SIZE / GS);
            if constexpr (NB > 0) {
                wb += static_cast<size_t>(BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR);
                sb += static_cast<size_t>(BLOCK_SIZE / GS);
                bb += static_cast<size_t>(BLOCK_SIZE / GS);
            }
        }
        if constexpr (!FAST) {
            if (k < K && static_cast<int>(simd_lid) * VALUES_PER_THREAD < (K - k)) {
                QmvWeightCache wc0 = { 0u, 0u, 0.0f, 0.0f };
                QmvWeightCache wc1 = wc0;
                QmvWeightCache wc2 = wc0;
                QmvWeightCache wc3 = wc0;
                qmv_load_weight_set<VALUES_PER_THREAD, NA, NB>(
                    wa, sa, ba, wb, sb, bb, in_vec_size_w, in_vec_size_g, wc0, wc1, wc2, wc3
                );
                const device bfloat* xk = x_base + static_cast<size_t>(k);
                if (row_mask & 0x01u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 0u * x_stride, wc0, wc1, wc2, wc3, res.m0);
                if (row_mask & 0x02u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 1u * x_stride, wc0, wc1, wc2, wc3, res.m1);
                if (row_mask & 0x04u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 2u * x_stride, wc0, wc1, wc2, wc3, res.m2);
                if (row_mask & 0x08u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 3u * x_stride, wc0, wc1, wc2, wc3, res.m3);
                if (row_mask & 0xF0u) {
                    if (row_mask & 0x10u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 4u * x_stride, wc0, wc1, wc2, wc3, res.m4);
                    if (row_mask & 0x20u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 5u * x_stride, wc0, wc1, wc2, wc3, res.m5);
                    if (row_mask & 0x40u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 6u * x_stride, wc0, wc1, wc2, wc3, res.m6);
                    if (row_mask & 0x80u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NROWS>(xk + 7u * x_stride, wc0, wc1, wc2, wc3, res.m7);
                }
            }
        }
        if (row_mask & 0x01u) res.m0 = qmv_simd_sum_f4<NROWS>(res.m0);
        if (row_mask & 0x02u) res.m1 = qmv_simd_sum_f4<NROWS>(res.m1);
        if (row_mask & 0x04u) res.m2 = qmv_simd_sum_f4<NROWS>(res.m2);
        if (row_mask & 0x08u) res.m3 = qmv_simd_sum_f4<NROWS>(res.m3);
        if (row_mask & 0xF0u) {
            if (row_mask & 0x10u) res.m4 = qmv_simd_sum_f4<NROWS>(res.m4);
            if (row_mask & 0x20u) res.m5 = qmv_simd_sum_f4<NROWS>(res.m5);
            if (row_mask & 0x40u) res.m6 = qmv_simd_sum_f4<NROWS>(res.m6);
            if (row_mask & 0x80u) res.m7 = qmv_simd_sum_f4<NROWS>(res.m7);
        }
        return res;
    }

    // Weight-dedup multi-input QMV over `cnt` (`1..8`) arbitrary element offsets `o0..o7`
    // relative to `x_win` (for colliding routed experts in Launch-2 down projection).
    template <bool FAST, int NA>
    static QS_DEVICE QS_FORCEINLINE QmvMulti8Result qmv_rows_indexed8(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        size_t row_a,
        const device bfloat* x_win,
        int K,
        uint cnt,
        uint32_t o0,
        uint32_t o1,
        uint32_t o2,
        uint32_t o3,
        uint32_t o4,
        uint32_t o5,
        uint32_t o6,
        uint32_t o7,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 8u, "qmv_rows_indexed8 supports 4-bit and 8-bit affine loaders");
        QS_STATIC_ASSERT(NA >= 1 && NA <= 4, "qmv_rows_indexed8 supports 1..4 output rows");
        constexpr int PACK_FACTOR = static_cast<int>(pack_factor_32);
        constexpr int BYTES_PER_PACK = static_cast<int>(bytes_per_pack_32);
        constexpr int GS = static_cast<int>(GROUP_SIZE);
        constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
        QS_STATIC_ASSERT((GS % VALUES_PER_THREAD) == 0, "GROUP_SIZE must be divisible by VALUES_PER_THREAD");

        const size_t in_vec_size_w = static_cast<size_t>(K) * static_cast<size_t>(BYTES_PER_PACK) / static_cast<size_t>(PACK_FACTOR);
        const size_t in_vec_size_g = static_cast<size_t>(K) / static_cast<size_t>(GS);
        const size_t lane_w = static_cast<size_t>(simd_lid) * static_cast<size_t>(PACKS_PER_THREAD * BYTES_PER_PACK);
        const size_t lane_g = static_cast<size_t>(simd_lid) / static_cast<size_t>(SCALE_STEP_PER_THREAD);

        wa += row_a * in_vec_size_w + lane_w;
        sa += row_a * in_vec_size_g + lane_g;
        ba += row_a * in_vec_size_g + lane_g;
        const device bfloat* x_base = x_win + static_cast<size_t>(simd_lid) * static_cast<size_t>(VALUES_PER_THREAD);

        QmvMulti8Result res;
        res.m0 = float4(0.0f); res.m1 = float4(0.0f); res.m2 = float4(0.0f); res.m3 = float4(0.0f);
        res.m4 = float4(0.0f); res.m5 = float4(0.0f); res.m6 = float4(0.0f); res.m7 = float4(0.0f);

        int k = 0;
        const int full_limit = FAST ? K : (K - BLOCK_SIZE + 1);
        for (; k < full_limit; k += BLOCK_SIZE) {
            QmvWeightCache wc0 = { 0u, 0u, 0.0f, 0.0f };
            QmvWeightCache wc1 = wc0;
            QmvWeightCache wc2 = wc0;
            QmvWeightCache wc3 = wc0;
            qmv_load_weight_set<VALUES_PER_THREAD, NA, 0>(
                wa, sa, ba, wa, sa, ba, in_vec_size_w, in_vec_size_g, wc0, wc1, wc2, wc3
            );
            const device bfloat* xk = x_base + static_cast<size_t>(k);
            qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o0), wc0, wc1, wc2, wc3, res.m0);
            if (cnt > 1u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o1), wc0, wc1, wc2, wc3, res.m1);
            if (cnt > 2u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o2), wc0, wc1, wc2, wc3, res.m2);
            if (cnt > 3u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o3), wc0, wc1, wc2, wc3, res.m3);
            if (cnt > 4u) {
                qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o4), wc0, wc1, wc2, wc3, res.m4);
                if (cnt > 5u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o5), wc0, wc1, wc2, wc3, res.m5);
                if (cnt > 6u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o6), wc0, wc1, wc2, wc3, res.m6);
                if (cnt > 7u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o7), wc0, wc1, wc2, wc3, res.m7);
            }
            wa += static_cast<size_t>(BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR);
            sa += static_cast<size_t>(BLOCK_SIZE / GS);
            ba += static_cast<size_t>(BLOCK_SIZE / GS);
        }
        if constexpr (!FAST) {
            if (k < K && static_cast<int>(simd_lid) * VALUES_PER_THREAD < (K - k)) {
                QmvWeightCache wc0 = { 0u, 0u, 0.0f, 0.0f };
                QmvWeightCache wc1 = wc0;
                QmvWeightCache wc2 = wc0;
                QmvWeightCache wc3 = wc0;
                qmv_load_weight_set<VALUES_PER_THREAD, NA, 0>(
                    wa, sa, ba, wa, sa, ba, in_vec_size_w, in_vec_size_g, wc0, wc1, wc2, wc3
                );
                const device bfloat* xk = x_base + static_cast<size_t>(k);
                qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o0), wc0, wc1, wc2, wc3, res.m0);
                if (cnt > 1u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o1), wc0, wc1, wc2, wc3, res.m1);
                if (cnt > 2u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o2), wc0, wc1, wc2, wc3, res.m2);
                if (cnt > 3u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o3), wc0, wc1, wc2, wc3, res.m3);
                if (cnt > 4u) {
                    qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o4), wc0, wc1, wc2, wc3, res.m4);
                    if (cnt > 5u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o5), wc0, wc1, wc2, wc3, res.m5);
                    if (cnt > 6u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o6), wc0, wc1, wc2, wc3, res.m6);
                    if (cnt > 7u) qmv_accum_cached_one_x<VALUES_PER_THREAD, NA>(xk + static_cast<size_t>(o7), wc0, wc1, wc2, wc3, res.m7);
                }
            }
        }
        res.m0 = qmv_simd_sum_f4<NA>(res.m0);
        if (cnt > 1u) res.m1 = qmv_simd_sum_f4<NA>(res.m1);
        if (cnt > 2u) res.m2 = qmv_simd_sum_f4<NA>(res.m2);
        if (cnt > 3u) res.m3 = qmv_simd_sum_f4<NA>(res.m3);
        if (cnt > 4u) {
            res.m4 = qmv_simd_sum_f4<NA>(res.m4);
            if (cnt > 5u) res.m5 = qmv_simd_sum_f4<NA>(res.m5);
            if (cnt > 6u) res.m6 = qmv_simd_sum_f4<NA>(res.m6);
            if (cnt > 7u) res.m7 = qmv_simd_sum_f4<NA>(res.m7);
        }
        return res;
    }
#endif
};

template <qs_u32 BITS>
struct MlxAffineG64LoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 64u;
    QS_STATIC_CONSTEXPR qs_u32 bits = BITS;
    QS_STATIC_CONSTEXPR qs_u32 group_size = 64u;
    QS_STATIC_CONSTEXPR qs_u32 pack_factor = 32u / BITS;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 mask = (1u << BITS) - 1u;
        const qs_u32 word = ctx.qs__op_w_q[ctx.k_idx / pack_factor];
        const qs_u32 q = (word >> ((ctx.k_idx % pack_factor) * BITS)) & mask;
        const float ws = qs_bf16_to_f32(ctx.qs__op_w_scales[ctx.group_idx]);
        const float wb = qs_bf16_to_f32(ctx.qs__op_w_biases[ctx.group_idx]);
        return qs_f32_to_bf16_rne((float)q * ws + wb);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        qs_u32 row_b;
        qs_u32 k_off;
        int K;
        int ng64;
        bool valid_n;
        bool w_al16;
        const device qs_u32* w_row;
        const device bfloat* s_row;
        const device bfloat* b_row;
    };

    template <qs_u32 WPT>
    struct RegTile {
        qs_u32 words[WPT];
        float ws;
        float wb;
        bool valid;
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BITS == 2u || BITS == 4u || BITS == 8u, "MLX affine G64 loader supports 2, 4, or 8 bits");
        QS_STATIC_ASSERT((BN * BK) % NT == 0u, "BN * BK must be divisible by NT");
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        QS_STATIC_ASSERT(ELEMS_PER_THREAD >= 16u && (ELEMS_PER_THREAD % 16u) == 0u, "ELEMS_PER_THREAD must be a multiple of 16");
        QS_STATIC_ASSERT((BK % ELEMS_PER_THREAD) == 0u, "BK must be divisible by ELEMS_PER_THREAD");
        QS_STATIC_ASSERT(ELEMS_PER_THREAD <= group_size, "Per-thread weight slice must lie within a single group of 64");
        constexpr qs_u32 THREADS_PER_ROW = BK / ELEMS_PER_THREAD;

        const qs_u32 row_b = (qs_u32)tid / THREADS_PER_ROW;
        const qs_u32 col_chunk = (qs_u32)tid % THREADS_PER_ROW;
        const qs_u32 k_off = col_chunk * ELEMS_PER_THREAD;
        const int gn = n0 + (int)row_b;
        const bool valid_n = (gn < N);
        const int ng64 = K >> 6;
        const int k_words = K / (int)pack_factor;
        const int safe_gn = valid_n ? gn : 0;

        State st;
        st.row_b = row_b;
        st.k_off = k_off;
        st.K = K;
        st.ng64 = ng64;
        st.valid_n = valid_n;
        st.w_al16 = ((reinterpret_cast<qs_u64>(b.qs__op_w_q) & 15ull) == 0ull);
        st.w_row = b.qs__op_w_q + (size_t)safe_gn * (size_t)k_words + (size_t)(k_off / pack_factor);
        st.s_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) + (size_t)safe_gn * (size_t)ng64;
        st.b_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) + (size_t)safe_gn * (size_t)ng64;
        (void)p;
        (void)BM;
        return st;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RegTile<((BN * BK) / NT) / pack_factor> fetch(
        const thread State& st,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 WORDS_PER_THREAD = ELEMS_PER_THREAD / pack_factor;
        RegTile<WORDS_PER_THREAD> reg;

        const int k_base = step * (int)BK + (int)st.k_off;
        const int g = k_base >> 6;
        const bool valid = st.valid_n && (k_base + (int)ELEMS_PER_THREAD <= st.K) && (g < st.ng64);
        reg.valid = valid;

        if (valid) {
            reg.ws = float(st.s_row[g]);
            reg.wb = float(st.b_row[g]);
            const device qs_u32* wp = st.w_row + (size_t)((step * (int)BK) / (int)pack_factor);
            if constexpr (WORDS_PER_THREAD == 4u && (BK % 32u) == 0u) {
                const uint4 w4 = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
                reg.words[0] = w4.x;
                reg.words[1] = w4.y;
                reg.words[2] = w4.z;
                reg.words[3] = w4.w;
            } else if constexpr (WORDS_PER_THREAD == 8u && (BK % 16u) == 0u) {
                const uint4 w4a = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
                const uint4 w4b = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp + 4u))
                    : uint4(wp[4], wp[5], wp[6], wp[7]);
                reg.words[0] = w4a.x;
                reg.words[1] = w4a.y;
                reg.words[2] = w4a.z;
                reg.words[3] = w4a.w;
                reg.words[4] = w4b.x;
                reg.words[5] = w4b.y;
                reg.words[6] = w4b.z;
                reg.words[7] = w4b.w;
            } else if constexpr (WORDS_PER_THREAD == 2u && (BK % 32u) == 0u) {
                const uint2 w2 = st.w_al16
                    ? (*reinterpret_cast<const device uint2*>(wp))
                    : uint2(wp[0], wp[1]);
                reg.words[0] = w2.x;
                reg.words[1] = w2.y;
            } else {
                #pragma clang loop unroll(full)
                for (qs_u32 i = 0u; i < WORDS_PER_THREAD; ++i) {
                    reg.words[i] = wp[i];
                }
            }
        } else {
            reg.ws = 0.0f;
            reg.wb = 0.0f;
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < WORDS_PER_THREAD; ++i) {
                reg.words[i] = 0u;
            }
        }
        (void)b;
        (void)BM;
        return reg;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& st,
        const thread RegTile<((BN * BK) / NT) / pack_factor>& reg,
        threadgroup bfloat* dst
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 WORDS_PER_THREAD = ELEMS_PER_THREAD / pack_factor;
        constexpr qs_u32 U4_STORES = ELEMS_PER_THREAD / 8u;
        QS_STATIC_ASSERT((SMB_STRIDE & 7u) == 0u, "SMB_STRIDE must be a multiple of 8 bfloat elements (16 bytes)");

        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(
            dst + (size_t)st.row_b * (size_t)SMB_STRIDE + (size_t)st.k_off
        );
        if (reg.valid) {
            const float ws = reg.ws;
            const float wb = reg.wb;
            const ushort4 q_mask = ushort4(0x6400u);
            const half4 q_bias = half4(1024.0h);
            if constexpr (BITS == 4u) {
                #pragma clang loop unroll(full)
                for (qs_u32 wi = 0u; wi < WORDS_PER_THREAD; ++wi) {
                    const uint uv = reg.words[wi];
                    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                    const float4 q0 = float4(as_type<half4>(nl | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(nh | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else if constexpr (BITS == 8u) {
                #pragma clang loop unroll(full)
                for (qs_u32 si = 0u; si < U4_STORES; ++si) {
                    const uchar4 c0 = as_type<uchar4>(reg.words[2u * si]);
                    const uchar4 c1 = as_type<uchar4>(reg.words[2u * si + 1u]);
                    const float4 q0 = float4(as_type<half4>(ushort4(c0) | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(ushort4(c1) | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    dst_u4[si] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else if constexpr (BITS == 2u) {
                #pragma clang loop unroll(full)
                for (qs_u32 wi = 0u; wi < WORDS_PER_THREAD; ++wi) {
                    const uint uv = reg.words[wi];
                    const ushort4 n0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(0x3u);
                    const ushort4 n1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(0x3u);
                    const ushort4 n2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(0x3u);
                    const ushort4 n3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(0x3u);
                    const float4 q0 = float4(as_type<half4>(n0 | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(n1 | q_mask) - q_bias);
                    const float4 q2 = float4(as_type<half4>(n2 | q_mask) - q_bias);
                    const float4 q3 = float4(as_type<half4>(n3 | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    const vec<bfloat, 4> b2 = vec<bfloat, 4>(metal::fma(q2, ws, wb));
                    const vec<bfloat, 4> b3 = vec<bfloat, 4>(metal::fma(q3, ws, wb));
                    dst_u4[2u * wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                    dst_u4[2u * wi + 1u] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (qs_u32 si = 0u; si < U4_STORES; ++si) {
                dst_u4[si] = uint4(0u);
            }
        }
        (void)BM;
    }
#endif
};

} // namespace qs_mlx_affine_detail

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_MLX_AFFINE_EMBED_METAL4_METHODS(ImplT)                                                      \
    static QS_DEVICE QS_FORCEINLINE void dequant_embed_pack(                                           \
        const device uint8_t* w_byte,                                                                  \
        bfloat scale,                                                                                  \
        bfloat bias,                                                                                   \
        device bfloat* out                                                                             \
    ) {                                                                                                \
        ImplT::dequant_embed_pack(w_byte, scale, bias, out);                                           \
    }                                                                                                  \
    static QS_DEVICE QS_FORCEINLINE void dequant_pack16(                                               \
        const device uint4* w_u4,                                                                      \
        bfloat scale,                                                                                  \
        bfloat bias,                                                                                   \
        device uint4* out_u4                                                                           \
    ) {                                                                                                \
        ImplT::dequant_pack16(w_u4, scale, bias, out_u4);                                              \
    }                                                                                                  \
    typedef typename ImplT::QmvMulti8Result QmvMulti8Result;                                           \
    template <bool FAST, int NA, int NB>                                                               \
    static QS_DEVICE QS_FORCEINLINE float4 qmv_rows(                                                   \
        const device uint8_t* wa,                                                                      \
        const device bfloat* sa,                                                                       \
        const device bfloat* ba,                                                                       \
        size_t row_a,                                                                                  \
        const device uint8_t* wb,                                                                      \
        const device bfloat* sb,                                                                       \
        const device bfloat* bb,                                                                       \
        size_t row_b,                                                                                  \
        const device bfloat* x,                                                                        \
        int K,                                                                                         \
        uint simd_lid                                                                                  \
    ) {                                                                                                \
        return ImplT::template qmv_rows<FAST, NA, NB>(wa, sa, ba, row_a, wb, sb, bb, row_b, x, K, simd_lid); \
    }                                                                                                  \
    template <bool FAST, int NA, int NB>                                                               \
    static QS_DEVICE QS_FORCEINLINE QmvMulti8Result qmv_rows_masked8(                                  \
        const device uint8_t* wa,                                                                      \
        const device bfloat* sa,                                                                       \
        const device bfloat* ba,                                                                       \
        size_t row_a,                                                                                  \
        const device uint8_t* wb,                                                                      \
        const device bfloat* sb,                                                                       \
        const device bfloat* bb,                                                                       \
        size_t row_b,                                                                                  \
        const device bfloat* x_win,                                                                    \
        size_t x_stride,                                                                               \
        int K,                                                                                         \
        uint row_mask,                                                                                 \
        uint simd_lid                                                                                  \
    ) {                                                                                                \
        return ImplT::template qmv_rows_masked8<FAST, NA, NB>(                                         \
            wa, sa, ba, row_a, wb, sb, bb, row_b, x_win, x_stride, K, row_mask, simd_lid               \
        );                                                                                             \
    }                                                                                                  \
    template <bool FAST, int NA>                                                                       \
    static QS_DEVICE QS_FORCEINLINE QmvMulti8Result qmv_rows_indexed8(                                 \
        const device uint8_t* wa,                                                                      \
        const device bfloat* sa,                                                                       \
        const device bfloat* ba,                                                                       \
        size_t row_a,                                                                                  \
        const device bfloat* x_win,                                                                    \
        int K,                                                                                         \
        uint cnt,                                                                                      \
        uint32_t o0,                                                                                   \
        uint32_t o1,                                                                                   \
        uint32_t o2,                                                                                   \
        uint32_t o3,                                                                                   \
        uint32_t o4,                                                                                   \
        uint32_t o5,                                                                                   \
        uint32_t o6,                                                                                   \
        uint32_t o7,                                                                                   \
        uint simd_lid                                                                                  \
    ) {                                                                                                \
        return ImplT::template qmv_rows_indexed8<FAST, NA>(                                            \
            wa, sa, ba, row_a, x_win, K, cnt, o0, o1, o2, o3, o4, o5, o6, o7, simd_lid                 \
        );                                                                                             \
    }

#define QS_MLX_AFFINE_G64_METAL4_METHODS(ImplT)                                                        \
    typedef typename ImplT::State State;                                                               \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>         \
    static QS_DEVICE QS_FORCEINLINE State init(                                                        \
        QS_CONST_REF(Bindings) b,                                                                      \
        QS_PARAM_REF(Params) p,                                                                        \
        int n0,                                                                                        \
        int N,                                                                                         \
        int K,                                                                                         \
        int tid                                                                                        \
    ) {                                                                                                \
        return ImplT::template init<BM, BN, BK, NT>(b, p, n0, N, K, tid);                              \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>                           \
    static QS_DEVICE QS_FORCEINLINE                                                                    \
    typename ImplT::template RegTile<((BN * BK) / NT) / ImplT::pack_factor> fetch(                     \
        const thread State& st,                                                                        \
        QS_CONST_REF(Bindings) b,                                                                      \
        int step                                                                                       \
    ) {                                                                                                \
        return ImplT::template fetch<BM, BN, BK, NT>(st, b, step);                                     \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>                           \
    static QS_DEVICE QS_FORCEINLINE void store_tgp(                                                    \
        const thread State& st,                                                                        \
        const thread typename ImplT::template RegTile<((BN * BK) / NT) / ImplT::pack_factor>& reg,     \
        threadgroup bfloat* dst                                                                        \
    ) {                                                                                                \
        ImplT::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(st, reg, dst);                           \
    }
#else
#define QS_MLX_AFFINE_EMBED_METAL4_METHODS(ImplT)
#define QS_MLX_AFFINE_G64_METAL4_METHODS(ImplT)
#endif

#define QS_MLX_AFFINE_LOADER_BODY(BITS_VAL, GS_VAL)                                                    \
    typedef ::qs_mlx_affine_detail::MlxAffineLoaderImpl<BITS_VAL, GS_VAL> Impl;                        \
    QS_STATIC_CONSTEXPR qs_u32 bits = Impl::bits;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 group_size = Impl::group_size;                                          \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = Impl::pack_factor_32;                                  \
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = Impl::bytes_per_pack_32;                            \
    template <typename CtxT>                                                                           \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                            \
        return Impl::apply(ctx);                                                                       \
    }                                                                                                  \
    QS_MLX_AFFINE_EMBED_METAL4_METHODS(Impl)

#define QS_MLX_AFFINE_G64_COMBINED_BODY(BITS_VAL)                                                      \
    typedef ::qs_mlx_affine_detail::MlxAffineLoaderImpl<BITS_VAL, 64u> EmbedImpl;                      \
    typedef ::qs_mlx_affine_detail::MlxAffineG64LoaderImpl<BITS_VAL> TileImpl;                         \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = TileImpl::is_direct_tensor;                            \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = TileImpl::uses_tgp_staging;                            \
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = TileImpl::k_quantum;                                        \
    QS_STATIC_CONSTEXPR qs_u32 bits = TileImpl::bits;                                                  \
    QS_STATIC_CONSTEXPR qs_u32 group_size = TileImpl::group_size;                                      \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor = TileImpl::pack_factor;                                    \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = EmbedImpl::pack_factor_32;                             \
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = EmbedImpl::bytes_per_pack_32;                       \
    static constexpr qs_u32 tgp_stride(qs_u32 bk) {                                                    \
        return TileImpl::tgp_stride(bk);                                                               \
    }                                                                                                  \
    template <typename CtxT>                                                                           \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                            \
        return TileImpl::apply(ctx);                                                                   \
    }                                                                                                  \
    QS_MLX_AFFINE_EMBED_METAL4_METHODS(EmbedImpl)                                                      \
    QS_MLX_AFFINE_G64_METAL4_METHODS(TileImpl)

namespace qs_hooks {

// Parameterized MLX affine weight loader family: bits in {2, 4, 6, 8} x group_size in {32, 64, 128}.
struct MlxAffineQ2G64WeightLoader  { QS_MLX_AFFINE_G64_COMBINED_BODY(2u) };
struct MlxAffineQ4G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(4u, 32u)  };
struct MlxAffineQ4G64WeightLoader  { QS_MLX_AFFINE_G64_COMBINED_BODY(4u) };
struct MlxAffineQ4G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(4u, 128u) };
struct MlxAffineQ6G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(6u, 32u)  };
struct MlxAffineQ6G64WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(6u, 64u)  };
struct MlxAffineQ6G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(6u, 128u) };
struct MlxAffineQ8G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(8u, 32u)  };
struct MlxAffineQ8G64WeightLoader  { QS_MLX_AFFINE_G64_COMBINED_BODY(8u) };
struct MlxAffineQ8G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(8u, 128u) };

} // namespace qs_hooks

#undef QS_MLX_AFFINE_EMBED_METAL4_METHODS
#undef QS_MLX_AFFINE_G64_METAL4_METHODS
#undef QS_MLX_AFFINE_LOADER_BODY
#undef QS_MLX_AFFINE_G64_COMBINED_BODY

#endif // QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
