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

    static QS_DEVICE QS_FORCEINLINE void qmv_unpack_chunk4(
        metal::vec<bfloat, 4> xb,
        thread float4& v,
        thread float& sum
    ) {
        const float x0 = float(xb[0]);
        const float x1 = float(xb[1]);
        const float x2 = float(xb[2]);
        const float x3 = float(xb[3]);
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

    template <int VPT, bool X_AL16 = true>
    static QS_DEVICE QS_FORCEINLINE float qmv_load_vector(
        const device bfloat* x,
        thread QmvVec& xv
    ) {
        QS_STATIC_ASSERT(VPT == 4 || VPT == 8 || VPT == 16, "qmv_load_vector supports VPT in {4, 8, 16}");
        float sum = 0.0f;
        if constexpr (X_AL16) {
            if constexpr (VPT == 16) {
                const uint4 r0 = *reinterpret_cast<const device uint4*>(x);
                const uint4 r1 = *reinterpret_cast<const device uint4*>(x + 8);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r0.xy), xv.v0, sum);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r0.zw), xv.v1, sum);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r1.xy), xv.v2, sum);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r1.zw), xv.v3, sum);
            } else if constexpr (VPT == 8) {
                const uint4 r0 = *reinterpret_cast<const device uint4*>(x);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r0.xy), xv.v0, sum);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(r0.zw), xv.v1, sum);
            } else {
                const metal::vec<bfloat, 4> r0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x);
                qmv_unpack_chunk4(r0, xv.v0, sum);
            }
        } else {
            // 2-byte aligned 64-bit packed loads (safe for odd row strides like TOPK*K + KS + 1).
            const device packed_ushort4* xp = reinterpret_cast<const device packed_ushort4*>(x);
            qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(ushort4(xp[0])), xv.v0, sum);
            if constexpr (VPT >= 8) {
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(ushort4(xp[1])), xv.v1, sum);
            }
            if constexpr (VPT >= 16) {
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(ushort4(xp[2])), xv.v2, sum);
                qmv_unpack_chunk4(as_type<metal::vec<bfloat, 4>>(ushort4(xp[3])), xv.v3, sum);
            }
        }
        return sum;
    }

    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_chunk4_u16(
        uint16_t w0,
        float4 v,
        thread float& accum
    ) {
        accum += (v.x * (w0 & 0x000fu) +
                  v.y * (w0 & 0x00f0u) +
                  v.z * (w0 & 0x0f00u) +
                  v.w * (w0 & 0xf000u));
    }

    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_chunk4_u8(
        uchar4 c,
        float4 v,
        thread float& accum
    ) {
        accum += v.x * float(c.x);
        accum += v.y * float(c.y);
        accum += v.z * float(c.z);
        accum += v.w * float(c.w);
    }

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE float qmv_qdot(
        const device uint8_t* w,
        const thread QmvVec& xv,
        float scale,
        float bias,
        float sum
    ) {
        float accum = 0.0f;
        if constexpr (BITS == 4u) {
            if constexpr (VPT == 16) {
                const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
                const ushort4 ws = as_type<ushort4>(w2);
                qmv_qdot_chunk4_u16(ws[0], xv.v0, accum);
                qmv_qdot_chunk4_u16(ws[1], xv.v1, accum);
                qmv_qdot_chunk4_u16(ws[2], xv.v2, accum);
                qmv_qdot_chunk4_u16(ws[3], xv.v3, accum);
            } else if constexpr (VPT == 8) {
                const uint w1 = *reinterpret_cast<const device uint*>(w);
                const ushort2 ws = as_type<ushort2>(w1);
                qmv_qdot_chunk4_u16(ws[0], xv.v0, accum);
                qmv_qdot_chunk4_u16(ws[1], xv.v1, accum);
            } else {
                const uint16_t w0 = *reinterpret_cast<const device uint16_t*>(w);
                qmv_qdot_chunk4_u16(w0, xv.v0, accum);
            }
        } else if constexpr (BITS == 8u) {
            if constexpr (VPT == 8) {
                const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
                qmv_qdot_chunk4_u8(as_type<uchar4>(w2.x), xv.v0, accum);
                qmv_qdot_chunk4_u8(as_type<uchar4>(w2.y), xv.v1, accum);
            } else {
                const uint w1 = *reinterpret_cast<const device uint*>(w);
                qmv_qdot_chunk4_u8(as_type<uchar4>(w1), xv.v0, accum);
            }
        }
        return scale * accum + sum * bias;
    }

    template <int VPT>
    static QS_DEVICE QS_FORCEINLINE void qmv_qdot_m4(
        const device uint8_t* w,
        float scale,
        float bias,
        const thread QmvVec& x0, float s0, thread float& r0,
        const thread QmvVec& x1, float s1, thread float& r1,
        const thread QmvVec& x2, float s2, thread float& r2,
        const thread QmvVec& x3, float s3, thread float& r3
    ) {
        if constexpr (BITS == 8u && VPT == 8) {
            const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
            const uchar4 c0 = as_type<uchar4>(w2.x);
            const uchar4 c1 = as_type<uchar4>(w2.y);
            float a0 = 0.0f; qmv_qdot_chunk4_u8(c0, x0.v0, a0); qmv_qdot_chunk4_u8(c1, x0.v1, a0); r0 += scale * a0 + s0 * bias;
            float a1 = 0.0f; qmv_qdot_chunk4_u8(c0, x1.v0, a1); qmv_qdot_chunk4_u8(c1, x1.v1, a1); r1 += scale * a1 + s1 * bias;
            float a2 = 0.0f; qmv_qdot_chunk4_u8(c0, x2.v0, a2); qmv_qdot_chunk4_u8(c1, x2.v1, a2); r2 += scale * a2 + s2 * bias;
            float a3 = 0.0f; qmv_qdot_chunk4_u8(c0, x3.v0, a3); qmv_qdot_chunk4_u8(c1, x3.v1, a3); r3 += scale * a3 + s3 * bias;
        } else {
            r0 += qmv_qdot<VPT>(w, x0, scale, bias, s0);
            r1 += qmv_qdot<VPT>(w, x1, scale, bias, s1);
            r2 += qmv_qdot<VPT>(w, x2, scale, bias, s2);
            r3 += qmv_qdot<VPT>(w, x3, scale, bias, s3);
        }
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

    template <bool FAST, int NA, int NB, bool X_AL16 = true>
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
        constexpr uint GS_SHIFT = (GROUP_SIZE == 32u) ? 5u : ((GROUP_SIZE == 64u) ? 6u : 7u);
        constexpr uint VPT_SHIFT = (VALUES_PER_THREAD == 4) ? 2u : ((VALUES_PER_THREAD == 8) ? 3u : 4u);
        constexpr uint SCALE_SHIFT = GS_SHIFT - VPT_SHIFT;
        QS_STATIC_ASSERT((GS % VALUES_PER_THREAD) == 0, "GROUP_SIZE must be divisible by VALUES_PER_THREAD");

        const size_t in_vec_size_w = (BITS == 4u)
            ? (static_cast<size_t>(uint(K)) >> 1u)
            : static_cast<size_t>(uint(K));
        const size_t in_vec_size_g = static_cast<size_t>(uint(K) >> GS_SHIFT);
        const size_t lane_w = static_cast<size_t>(simd_lid) * static_cast<size_t>(PACKS_PER_THREAD * BYTES_PER_PACK);
        const size_t lane_g = static_cast<size_t>(simd_lid >> SCALE_SHIFT);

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
            const float sum = qmv_load_vector<VALUES_PER_THREAD, X_AL16>(x, xv);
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
                const float sum = qmv_load_vector<VALUES_PER_THREAD, X_AL16>(x, xv);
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

    // Multi-row (up to 4 rows) weight-amortized QMV for shared expert gate+up (NA=2, NB=2)
    // and shared gate (NA=1, NB=0). Loads each weight tile ONCE and applies to 4 rows.
    template <bool FAST, int NA, int NB>
    static QS_DEVICE QS_FORCEINLINE void qmv_rows_m4(
        const device uint8_t* wa,
        const device bfloat* sa,
        const device bfloat* ba,
        size_t row_a,
        const device uint8_t* wb,
        const device bfloat* sb,
        const device bfloat* bb,
        size_t row_b,
        const device bfloat* x0_p,
        const device bfloat* x1_p,
        const device bfloat* x2_p,
        const device bfloat* x3_p,
        int K,
        uint simd_lid,
        thread float4& out0,
        thread float4& out1,
        thread float4& out2,
        thread float4& out3
    ) {
        QS_STATIC_ASSERT(BITS == 8u && FAST, "qmv_rows_m4 serves FAST Q8 shared expert");
        QS_STATIC_ASSERT((NA == 2 && NB == 2) || (NA == 1 && NB == 0), "qmv_rows_m4 supports (2,2) and (1,0)");
        constexpr int PACK_FACTOR = static_cast<int>(pack_factor_32);
        constexpr int BYTES_PER_PACK = static_cast<int>(bytes_per_pack_32);
        constexpr int GS = static_cast<int>(GROUP_SIZE);
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * 2;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr uint GS_SHIFT = (GROUP_SIZE == 32u) ? 5u : ((GROUP_SIZE == 64u) ? 6u : 7u);
        constexpr uint VPT_SHIFT = (VALUES_PER_THREAD == 4) ? 2u : ((VALUES_PER_THREAD == 8) ? 3u : 4u);
        constexpr uint SCALE_SHIFT = GS_SHIFT - VPT_SHIFT;

        const size_t in_vec_size_w = static_cast<size_t>(uint(K));
        const size_t in_vec_size_g = static_cast<size_t>(uint(K) >> GS_SHIFT);
        const size_t lane_w = static_cast<size_t>(simd_lid) * static_cast<size_t>(2 * BYTES_PER_PACK);
        const size_t lane_g = static_cast<size_t>(simd_lid >> SCALE_SHIFT);
        const size_t lane_x = static_cast<size_t>(simd_lid) * static_cast<size_t>(VALUES_PER_THREAD);

        wa += row_a * in_vec_size_w + lane_w;
        sa += row_a * in_vec_size_g + lane_g;
        ba += row_a * in_vec_size_g + lane_g;
        if constexpr (NB > 0) {
            wb += row_b * in_vec_size_w + lane_w;
            sb += row_b * in_vec_size_g + lane_g;
            bb += row_b * in_vec_size_g + lane_g;
        }
        x0_p += lane_x; x1_p += lane_x; x2_p += lane_x; x3_p += lane_x;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
        float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;

        for (int k = 0; k < K; k += BLOCK_SIZE) {
            QmvVec xv0, xv1, xv2, xv3;
            const float s0 = qmv_load_vector<VALUES_PER_THREAD, true>(x0_p, xv0);
            const float s1 = qmv_load_vector<VALUES_PER_THREAD, true>(x1_p, xv1);
            const float s2 = qmv_load_vector<VALUES_PER_THREAD, true>(x2_p, xv2);
            const float s3 = qmv_load_vector<VALUES_PER_THREAD, true>(x3_p, xv3);
            qmv_qdot_m4<VALUES_PER_THREAD>(wa, float(sa[0]), float(ba[0]), xv0, s0, a00, xv1, s1, a01, xv2, s2, a02, xv3, s3, a03);
            if constexpr (NA >= 2) {
                qmv_qdot_m4<VALUES_PER_THREAD>(wa + in_vec_size_w, float(sa[in_vec_size_g]), float(ba[in_vec_size_g]), xv0, s0, a10, xv1, s1, a11, xv2, s2, a12, xv3, s3, a13);
            }
            if constexpr (NB >= 1) {
                qmv_qdot_m4<VALUES_PER_THREAD>(wb, float(sb[0]), float(bb[0]), xv0, s0, b00, xv1, s1, b01, xv2, s2, b02, xv3, s3, b03);
            }
            if constexpr (NB >= 2) {
                qmv_qdot_m4<VALUES_PER_THREAD>(wb + in_vec_size_w, float(sb[in_vec_size_g]), float(bb[in_vec_size_g]), xv0, s0, b10, xv1, s1, b11, xv2, s2, b12, xv3, s3, b13);
            }
            wa += static_cast<size_t>(BLOCK_SIZE);
            sa += static_cast<size_t>(BLOCK_SIZE / GS);
            ba += static_cast<size_t>(BLOCK_SIZE / GS);
            if constexpr (NB > 0) {
                wb += static_cast<size_t>(BLOCK_SIZE);
                sb += static_cast<size_t>(BLOCK_SIZE / GS);
                bb += static_cast<size_t>(BLOCK_SIZE / GS);
            }
            x0_p += BLOCK_SIZE; x1_p += BLOCK_SIZE; x2_p += BLOCK_SIZE; x3_p += BLOCK_SIZE;
        }

        if constexpr (NA == 1 && NB == 0) {
            out0 = float4(metal::simd_sum(a00), 0.0f, 0.0f, 0.0f);
            out1 = float4(metal::simd_sum(a01), 0.0f, 0.0f, 0.0f);
            out2 = float4(metal::simd_sum(a02), 0.0f, 0.0f, 0.0f);
            out3 = float4(metal::simd_sum(a03), 0.0f, 0.0f, 0.0f);
        } else {
            out0 = float4(metal::simd_sum(a00), metal::simd_sum(a10), metal::simd_sum(b00), metal::simd_sum(b10));
            out1 = float4(metal::simd_sum(a01), metal::simd_sum(a11), metal::simd_sum(b01), metal::simd_sum(b11));
            out2 = float4(metal::simd_sum(a02), metal::simd_sum(a12), metal::simd_sum(b02), metal::simd_sum(b12));
            out3 = float4(metal::simd_sum(a03), metal::simd_sum(a13), metal::simd_sum(b03), metal::simd_sum(b13));
        }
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
    template <bool FAST, int NA, int NB, bool X_AL16 = true>                                             \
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
        return ImplT::template qmv_rows<FAST, NA, NB, X_AL16>(wa, sa, ba, row_a, wb, sb, bb, row_b, x, K, simd_lid); \
    }                                                                                                  \
    template <bool FAST, int NA, int NB>                                                               \
    static QS_DEVICE QS_FORCEINLINE void qmv_rows_m4(                                                  \
        const device uint8_t* wa,                                                                      \
        const device bfloat* sa,                                                                       \
        const device bfloat* ba,                                                                       \
        size_t row_a,                                                                                  \
        const device uint8_t* wb,                                                                      \
        const device bfloat* sb,                                                                       \
        const device bfloat* bb,                                                                       \
        size_t row_b,                                                                                  \
        const device bfloat* x0_p,                                                                     \
        const device bfloat* x1_p,                                                                     \
        const device bfloat* x2_p,                                                                     \
        const device bfloat* x3_p,                                                                     \
        int K,                                                                                         \
        uint simd_lid,                                                                                 \
        thread float4& out0,                                                                           \
        thread float4& out1,                                                                           \
        thread float4& out2,                                                                           \
        thread float4& out3                                                                            \
    ) {                                                                                                \
        ImplT::template qmv_rows_m4<FAST, NA, NB>(wa, sa, ba, row_a, wb, sb, bb, row_b, x0_p, x1_p, x2_p, x3_p, K, simd_lid, out0, out1, out2, out3); \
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
