// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX mlx/backend/metal/kernels/quantized_nax.h,
// Copyright (c) 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT and NOTICE).
//
// Composable Apple Metal 4.0 Tiled-Weight Lossy INT8 NAX Prefill Core
// (`LaneQmmInt8PrefillCore`).
//
// Computes `Y[M, N] = XQ[m_pad, K] @ dequant_int(W_tiled, ST, BT)^T` in `bfloat16` for
// 4-, 6-, and 8-bit tiled weights (`GS = 64`, `N % 64 == 0`, `NT in {32, 64}`), using
// 4 simdgroups running double-buffered 16x64x32 int8 `matmul2d` with inline per-group
// FP32 scale/bias accumulation and zero `mlx::steel` dependency.
//
// Bit-identical to TurboNAX v1 `src/qmm/lane_qmm_int8.metal` + `lane_qmm_int8_head.metal`.
// Threadgroup memory: `10,752 B` (`2*64*80 + 2*64*2 + 2*64*2`, 16-byte aligned).
// Zero stack allocas.

#ifndef QS_LANE_QMM_INT8_PREFILL_CORE_QKH_HPP
#define QS_LANE_QMM_INT8_PREFILL_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_li_n        [[function_constant(19)]];
constant int  tnx_fc_li_k        [[function_constant(20)]];
constant int  tnx_fc_li_n_tot    [[function_constant(21)]];
constant int  tnx_fc_li_r0       [[function_constant(22)]];
constant uint tnx_fc_li_nt_shift [[function_constant(23)]];
#endif

namespace qs_hooks {

#define QS_DEFINE_LANE_INT8_PREFILL_LOADER(Name, Bits) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kBits = Bits; \
        QS_STATIC_CONSTEXPR int kOffset = 1 << (Bits - 1); \
        QS_STATIC_CONSTEXPR int kGb = 8 * Bits; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }

QS_DEFINE_LANE_INT8_PREFILL_LOADER(LaneInt8PrefillB4, 4);
QS_DEFINE_LANE_INT8_PREFILL_LOADER(LaneInt8PrefillB6, 6);
QS_DEFINE_LANE_INT8_PREFILL_LOADER(LaneInt8PrefillB8, 8);

#undef QS_DEFINE_LANE_INT8_PREFILL_LOADER

} // namespace qs_hooks

namespace qs_cores {

struct LaneQmmInt8PrefillCore {
    QS_STATIC_CONSTEXPR int kBm = 64;
    QS_STATIC_CONSTEXPR int kBn = 64;
    QS_STATIC_CONSTEXPR int kBk = 64;
    QS_STATIC_CONSTEXPR int kBkPadded = 80;
    QS_STATIC_CONSTEXPR int kTileSize = kBn * kBkPadded; // 5,120 B
    // Ws: 2 * 5120 = 10,240 B; Sb: 2 * 64 * 2 = 256 B; Fb: 2 * 64 * 2 = 256 B -> 10,752 B
    QS_STATIC_CONSTEXPR int kSmemBytes = 2 * kTileSize + 2 * kBn * 2 + 2 * kBn * 2; // 10,752 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BITS>
    static QS_DEVICE QS_FORCEINLINE void fetch_group(
        const device uint8_t* src,
        const device bfloat* st,
        const device bfloat* bt,
        int g,
        int kg,
        int n_tot,
        int nrow,
        int nt,
        thread uint4& raw0,
        thread uint4& raw1,
        thread bfloat& scale,
        thread bfloat& bias
    ) {
        constexpr int GB = 8 * BITS;
        const device uint32_t* p = reinterpret_cast<const device uint32_t*>(src + int64_t(g) * int64_t(nt * GB));
        if constexpr (BITS == 4) {
            raw0 = uint4(p[0], p[1], p[2], p[3]);
            raw1 = uint4(0u);
        } else if constexpr (BITS == 6) {
            raw0 = uint4(p[0], p[1], p[2], p[3]);
            raw1 = uint4(p[4], p[5], 0u, 0u);
        } else {
            raw0 = uint4(p[0], p[1], p[2], p[3]);
            raw1 = uint4(p[4], p[5], p[6], p[7]);
        }
        const int half_kg = kg >> 1;
        const device bfloat* sb = (g < half_kg ? st : bt) +
            (size_t(g - (g < half_kg ? 0 : half_kg)) * size_t(n_tot) + size_t(nrow)) * 2u;
        scale = sb[0];
        bias = sb[1];
    }

    template <int BITS>
    static QS_DEVICE QS_FORCEINLINE void store_group(
        uint4 raw0,
        uint4 raw1,
        bfloat scale,
        bfloat bias,
        int bi,
        int bj,
        threadgroup int8_t* dst,
        threadgroup bfloat* sb,
        threadgroup bfloat* fb
    ) {
        constexpr int PACK_FACTOR = (BITS == 6) ? 4 : (8 / BITS);
        threadgroup int8_t* d = dst + bi * kBkPadded + bj * PACK_FACTOR;
        uint q0, q1, q2, q3, q4, q5, q6, q7;
        if constexpr (BITS == 4) {
            q0 = ((raw0.x & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q1 = (((raw0.x >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q2 = ((raw0.y & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q3 = (((raw0.y >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q4 = ((raw0.z & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q5 = (((raw0.z >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q6 = ((raw0.w & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            q7 = (((raw0.w >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
        } else if constexpr (BITS == 6) {
            const uint s0 = raw0.x & 0xffffffu;
            const uint s1 = (raw0.x >> 24) | ((raw0.y & 0xffffu) << 8);
            const uint s2 = (raw0.y >> 16) | ((raw0.z & 0xffu) << 16);
            const uint s3 = raw0.z >> 8;
            q0 = (((s0 & 0x3fu) | ((s0 << 2) & 0x3f00u) | ((s0 << 4) & 0x3f0000u) | ((s0 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q1 = (((s1 & 0x3fu) | ((s1 << 2) & 0x3f00u) | ((s1 << 4) & 0x3f0000u) | ((s1 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q2 = (((s2 & 0x3fu) | ((s2 << 2) & 0x3f00u) | ((s2 << 4) & 0x3f0000u) | ((s2 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q3 = (((s3 & 0x3fu) | ((s3 << 2) & 0x3f00u) | ((s3 << 4) & 0x3f0000u) | ((s3 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;

            const uint s4 = raw0.w & 0xffffffu;
            const uint s5 = (raw0.w >> 24) | ((raw1.x & 0xffffu) << 8);
            const uint s6 = (raw1.x >> 16) | ((raw1.y & 0xffu) << 16);
            const uint s7 = raw1.y >> 8;
            q4 = (((s4 & 0x3fu) | ((s4 << 2) & 0x3f00u) | ((s4 << 4) & 0x3f0000u) | ((s4 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q5 = (((s5 & 0x3fu) | ((s5 << 2) & 0x3f00u) | ((s5 << 4) & 0x3f0000u) | ((s5 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q6 = (((s6 & 0x3fu) | ((s6 << 2) & 0x3f00u) | ((s6 << 4) & 0x3f0000u) | ((s6 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
            q7 = (((s7 & 0x3fu) | ((s7 << 2) & 0x3f00u) | ((s7 << 4) & 0x3f0000u) | ((s7 << 6) & 0x3f000000u)) + 0x60606060u) ^ 0x80808080u;
        } else {
            q0 = raw0.x ^ 0x80808080u; q1 = raw0.y ^ 0x80808080u;
            q2 = raw0.z ^ 0x80808080u; q3 = raw0.w ^ 0x80808080u;
            q4 = raw1.x ^ 0x80808080u; q5 = raw1.y ^ 0x80808080u;
            q6 = raw1.z ^ 0x80808080u; q7 = raw1.w ^ 0x80808080u;
        }
        *reinterpret_cast<threadgroup uint4*>(d) = uint4(q0, q2, q4, q6);
        *reinterpret_cast<threadgroup uint4*>(d + 16) = uint4(q1, q3, q5, q7);
        if (bj == 0) {
            const int slot = ((bi & 15) >> 2) * 16 + (bi >> 4) * 4 + (bi & 3);
            sb[slot] = scale;
            fb[slot] = bias;
        }
    }

    template <int OFFSET, typename CTC>
    static QS_DEVICE QS_FORCEINLINE void accum_col16(
        thread metal::vec<float, 8>& dst,
        thread const CTC& ct_c,
        short c_off,
        metal::vec<bfloat, 8> sw,
        metal::vec<bfloat, 8> bw,
        short half_off,
        float xg0,
        float xg1,
        float xsum0,
        float xsum1
    ) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 8; ++e) {
            const float s = float(sw[half_off + (e & 3)]);
            const float f = metal::fma(float(OFFSET), s, float(bw[half_off + (e & 3)]));
            const float xg = (e < 4) ? xg0 : xg1;
            const float xs = (e < 4) ? xsum0 : xsum1;
            float acc = dst[e];
            acc = metal::fma(float(ct_c[c_off + e]), xg * s, acc);
            dst[e] = metal::fma(xs, f, acc);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        constexpr int BITS = Loader::kBits;
        constexpr int OFFSET = Loader::kOffset;
        constexpr int GB = Loader::kGb;
        constexpr int PACK_FACTOR = (BITS == 6) ? 4 : (8 / BITS);
        constexpr int BYTES_PER_PACK = (BITS == 6) ? 3 : 1;
        constexpr int BCOLS_PACKED = 64 / PACK_FACTOR;
        constexpr int N_READS = (BCOLS_PACKED * 64) / 128;
        constexpr int BM = kBm;
        constexpr int BN = kBn;
        constexpr int BK = kBk;
        constexpr int SM = 16;

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();
        const int tidx = int(simd_gid * 32u + simd_lid);

        const int M = int(p.qs__op_m_dim);
        const int N = tnx_fc_li_n;
        const int K = tnx_fc_li_k;
        const int NTOT = tnx_fc_li_n_tot;
        const int R0 = tnx_fc_li_r0;
        const uint nt_shift = tnx_fc_li_nt_shift;
        const int NT = 1 << int(nt_shift);
        const int nt_mask = NT - 1;
        const int KG = K >> 6;

        threadgroup int8_t* Ws = reinterpret_cast<threadgroup int8_t*>(qs_smem);
        threadgroup bfloat* Sb = reinterpret_cast<threadgroup bfloat*>(qs_smem + 2 * kTileSize);
        threadgroup bfloat* Fb = reinterpret_cast<threadgroup bfloat*>(qs_smem + 2 * kTileSize + 2 * BN * sizeof(bfloat));

        const device int8_t* XQ = reinterpret_cast<const device int8_t*>(b.qs__op_xq_in);
        const device float* XS = reinterpret_cast<const device float*>(b.qs__op_xs_in);
        const device uint8_t* W_u8 = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
        const device bfloat* ST = reinterpret_cast<const device bfloat*>(b.qs__op_st_in);
        const device bfloat* BT = reinterpret_cast<const device bfloat*>(b.qs__op_bt_in);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        const int y_row = int(QS_BLOCK_IDX_Y()) * BM;
        const int y_col = int(QS_BLOCK_IDX_X()) * BN;

        const int bi = (N_READS * tidx) / BCOLS_PACKED;
        const int bj = (N_READS * tidx) % BCOLS_PACKED;
        const int nrow = R0 + y_col + bi;
        const device uint8_t* wsrc = W_u8 +
            int64_t(nrow >> int(nt_shift)) * int64_t(KG) * int64_t(NT * GB) +
            int64_t(nrow & nt_mask) * int64_t(GB) + bj * BYTES_PER_PACK;

        const int sm = SM * int(simd_gid);
        const int rows = metal::min(SM, M - y_row - sm);
        const short qid = short(simd_lid >> 2);
        const int fm = int((qid & 4) | short((simd_lid >> 1) & 3));
        const int fn = int(((qid & 2) | short(simd_lid & 1)) * 4);

        const device uint2* x0 = reinterpret_cast<const device uint2*>(
            XQ + int64_t(y_row + sm + fm) * int64_t(K) + 2 * fn);
        const device uint2* x1 = x0 + K;
        const device float* xs = XS + int64_t(y_row + sm + fm) * 2 * int64_t(KG);

        constexpr auto desc = matmul2d_descriptor(
            16, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> gemm_op;
        using b_extents = metal::extents<int, 32, BN>;
        using b_tensor = metal::tensor<threadgroup int8_t, b_extents, metal::tensor_inline>;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) ct_c[i] = 0;

        metal::vec<float, 8> d0(0.0f), d1(0.0f), d2(0.0f), d3(0.0f);
        uint2 a_cur0 = uint2(0u), a_cur1 = uint2(0u);
        uint4 raw0 = uint4(0u), raw1 = uint4(0u);
        bfloat sc_reg = bfloat(0.0f), bi_reg = bfloat(0.0f);

        fetch_group<BITS>(wsrc, ST, BT, 0, KG, NTOT, nrow, NT, raw0, raw1, sc_reg, bi_reg);
        store_group<BITS>(raw0, raw1, sc_reg, bi_reg, bi, bj, Ws, Sb, Fb);
        if (rows > 0) {
            a_cur0 = x0[0];
            a_cur1 = x1[0];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int k = 0, it = 0; k < K; k += BK, ++it) {
            const bool more = (k + BK) < K;
            if (more) {
                fetch_group<BITS>(wsrc, ST, BT, (k + BK) >> 6, KG, NTOT, nrow, NT, raw0, raw1, sc_reg, bi_reg);
            }
            if (rows > 0) {
                threadgroup int8_t* ws = Ws + (it & 1) * kTileSize;
                const threadgroup bfloat* sb = Sb + (it & 1) * BN;
                const threadgroup bfloat* fb = Fb + (it & 1) * BN;
                const int g = k >> 6;
                const float xg0 = xs[g];
                const float xg1 = xs[16 * KG + g];
                const float xsum0 = xs[KG + g];
                const float xsum1 = xs[16 * KG + KG + g];

                #pragma clang loop unroll(full)
                for (short s = 0; s < 2; ++s) {
                    const int kn = (s == 0) ? (k + 32) : (more ? (k + BK) : k);
                    const uint2 a_next0 = x0[kn >> 3];
                    const uint2 a_next1 = x1[kn >> 3];
                    const char4 lo0 = as_type<char4>(a_cur0.x);
                    const char4 hi0 = as_type<char4>(a_cur0.y);
                    const char4 lo1 = as_type<char4>(a_cur1.x);
                    const char4 hi1 = as_type<char4>(a_cur1.y);
                    ct_a[0] = lo0[0]; ct_a[1] = lo0[1]; ct_a[2] = lo0[2]; ct_a[3] = lo0[3];
                    ct_a[4] = lo1[0]; ct_a[5] = lo1[1]; ct_a[6] = lo1[2]; ct_a[7] = lo1[3];
                    ct_a[8] = hi0[0]; ct_a[9] = hi0[1]; ct_a[10] = hi0[2]; ct_a[11] = hi0[3];
                    ct_a[12] = hi1[0]; ct_a[13] = hi1[1]; ct_a[14] = hi1[2]; ct_a[15] = hi1[3];
                    b_tensor tB(ws + 32 * int(s), b_extents(), metal::array<int, 2>{1, kBkPadded});
                    gemm_op.run(ct_a, tB, ct_c);
                    a_cur0 = a_next0;
                    a_cur1 = a_next1;
                }

                const threadgroup metal::vec<bfloat, 8>* sv =
                    reinterpret_cast<const threadgroup metal::vec<bfloat, 8>*>(sb + 4 * fn);
                const threadgroup metal::vec<bfloat, 8>* fv =
                    reinterpret_cast<const threadgroup metal::vec<bfloat, 8>*>(fb + 4 * fn);
                const metal::vec<bfloat, 8> sw0 = sv[0], sw1 = sv[1];
                const metal::vec<bfloat, 8> bw0 = fv[0], bw1 = fv[1];

                accum_col16<OFFSET>(d0, ct_c,  0, sw0, bw0, 0, xg0, xg1, xsum0, xsum1);
                accum_col16<OFFSET>(d1, ct_c,  8, sw0, bw0, 4, xg0, xg1, xsum0, xsum1);
                accum_col16<OFFSET>(d2, ct_c, 16, sw1, bw1, 0, xg0, xg1, xsum0, xsum1);
                accum_col16<OFFSET>(d3, ct_c, 24, sw1, bw1, 4, xg0, xg1, xsum0, xsum1);

                #pragma clang loop unroll(full)
                for (short i = 0; i < 32; ++i) ct_c[i] = 0;
            }
            if (more) {
                store_group<BITS>(raw0, raw1, sc_reg, bi_reg, bi, bj,
                                  Ws + ((it + 1) & 1) * kTileSize,
                                  Sb + ((it + 1) & 1) * BN,
                                  Fb + ((it + 1) & 1) * BN);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (rows <= 0) return;
        device bfloat* y = Y + int64_t(y_row + sm) * int64_t(N) + y_col;
        if (rows == SM) {
            auto dT = gemm_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, bfloat>();
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) {
                dT[ 0 + e] = static_cast<bfloat>(d0[e]);
                dT[ 8 + e] = static_cast<bfloat>(d1[e]);
                dT[16 + e] = static_cast<bfloat>(d2[e]);
                dT[24 + e] = static_cast<bfloat>(d3[e]);
            }
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                y,
                metal::dextents<int32_t, 2>(BN, SM),
                metal::array<int32_t, 2>({1, N}));
            dT.store(tC);
        } else {
            if (fm < rows) {
                device bfloat* r0 = y + int64_t(fm) * int64_t(N) + fn;
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r0 +  0) =
                    metal::vec<bfloat, 4>(bfloat(d0[0]), bfloat(d0[1]), bfloat(d0[2]), bfloat(d0[3]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r0 + 16) =
                    metal::vec<bfloat, 4>(bfloat(d1[0]), bfloat(d1[1]), bfloat(d1[2]), bfloat(d1[3]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r0 + 32) =
                    metal::vec<bfloat, 4>(bfloat(d2[0]), bfloat(d2[1]), bfloat(d2[2]), bfloat(d2[3]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r0 + 48) =
                    metal::vec<bfloat, 4>(bfloat(d3[0]), bfloat(d3[1]), bfloat(d3[2]), bfloat(d3[3]));
            }
            if (fm + 8 < rows) {
                device bfloat* r1 = y + int64_t(fm + 8) * int64_t(N) + fn;
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r1 +  0) =
                    metal::vec<bfloat, 4>(bfloat(d0[4]), bfloat(d0[5]), bfloat(d0[6]), bfloat(d0[7]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r1 + 16) =
                    metal::vec<bfloat, 4>(bfloat(d1[4]), bfloat(d1[5]), bfloat(d1[6]), bfloat(d1[7]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r1 + 32) =
                    metal::vec<bfloat, 4>(bfloat(d2[4]), bfloat(d2[5]), bfloat(d2[6]), bfloat(d2[7]));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(r1 + 48) =
                    metal::vec<bfloat, 4>(bfloat(d3[4]), bfloat(d3[5]), bfloat(d3[6]), bfloat(d3[7]));
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LANE_QMM_INT8_PREFILL_CORE_QKH_HPP
