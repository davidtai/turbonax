// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q8-G64 Hyper-Connection Prefill Up+Mix NAX Core
// (`HcAffineQ8G64PrefillUpMixCore`) and stateless KGDAG hooks.
//
// Fused prefill (any M >= 1) NAX up-projection + sigmoid mix + 4-stream mean (`HC=4, H=2048, R=256, GS=64`):
//   - Tiles `[M, 256] @ [4 * 2048, 256]^T` in `(BM=64, BN=64, BK=64)` tiles using Metal 4.0
//     `mpp::tensor_ops::matmul2d(16, 32, 16, false, true, true, multiply_accumulate)` in the exact
//     `k = 0, 64, 128, 192` K-order of `qmm_t_nax`.
//   - Each threadgroup covers 16 hidden columns across all 4 streams (`wrow = (bi / 16) * H + h0 + (bi % 16)`):
//     simdgroup column half 0 holds streams 0 and 1, half 1 holds streams 2 and 3.
//   - Epilogue applies `sigtab[as_type<ushort>(bfloat(acc))]`, multiplies by `xn`, sums streams in exact
//     BF16 stream order `(s0 + s1) + s2 + s3`, and stores `mixed[M, 2048] = bfloat(sum * 0.25f)`.
//   - Never materializes `[M, 8192]` `up`, `mix`, or `prod` in DRAM.
//
// All tile accumulators and fragments live in explicit named SSA registers (0 LLVM AIR stack allocas).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcAffineQ8PrefillUpMixLoader`)
//   - `Binding::store_t` (`HcAffineQ8PrefillUpMixStore`)
//
// Grid: `(128, ceilDiv(M, 64), 1)` threadgroups (`128 = 2048 / 16`), Threadgroup: `(128, 1, 1)` (4 simdgroups).

#ifndef QS_HC_AFFINE_Q8G64_PREFILL_UPMIX_CORE_QKH_HPP
#define QS_HC_AFFINE_Q8G64_PREFILL_UPMIX_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcAffineQ8G64PrefillUpMixCore serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcAffineQ8G64PrefillUpMixCore serves HIDDEN == 2048");
static_assert(TNX_HC_N_DOWN == 256, "HcAffineQ8G64PrefillUpMixCore serves N_DOWN == 256");

namespace qs_hooks {

struct HcAffineQ8PrefillUpMixLoader {
    typedef HcAffineQ8PrefillUpMixLoader Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_act[(size_t)ctx.row_idx * (size_t)TNX_HC_N_DOWN + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE short2 fragCoord(ushort lane) {
        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
        const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
        return short2(fn, fm);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadWeightTileQ8G64(
        QS_CONST_REF(Bindings) b,
        int wrow,
        int k,
        int bj,
        threadgroup qs_native_bf16* wdst
    ) {
        // R=256 -> 64 uint32 words/row, 4 G64 groups/row.
        // Each of 128 threads unpacks 32 Q8 elements (8 uint32 words) into Ws[bi * 72 + bj .. +31].
        const device uint32_t* wsrc = reinterpret_cast<const device uint32_t*>(b.qs__op_up_w)
            + size_t(wrow) * 64u + size_t(k >> 2) + size_t(bj >> 2);
        const size_t gi = size_t(wrow) * 4u + size_t(k >> 6);
        const float sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_s)[gi]);
        const float bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_b)[gi]);

        const uint32_t w0 = wsrc[0];
        const uint32_t w1 = wsrc[1];
        const uint32_t w2 = wsrc[2];
        const uint32_t w3 = wsrc[3];
        const uint32_t w4 = wsrc[4];
        const uint32_t w5 = wsrc[5];
        const uint32_t w6 = wsrc[6];
        const uint32_t w7 = wsrc[7];

        threadgroup metal::vec<bfloat, 4>* dst4 = reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(wdst);
        dst4[0] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w0 & 0xffu) + bi),
            bfloat(sc * float((w0 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w0 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w0 >> 24) & 0xffu) + bi)
        );
        dst4[1] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w1 & 0xffu) + bi),
            bfloat(sc * float((w1 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w1 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w1 >> 24) & 0xffu) + bi)
        );
        dst4[2] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w2 & 0xffu) + bi),
            bfloat(sc * float((w2 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w2 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w2 >> 24) & 0xffu) + bi)
        );
        dst4[3] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w3 & 0xffu) + bi),
            bfloat(sc * float((w3 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w3 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w3 >> 24) & 0xffu) + bi)
        );
        dst4[4] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w4 & 0xffu) + bi),
            bfloat(sc * float((w4 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w4 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w4 >> 24) & 0xffu) + bi)
        );
        dst4[5] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w5 & 0xffu) + bi),
            bfloat(sc * float((w5 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w5 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w5 >> 24) & 0xffu) + bi)
        );
        dst4[6] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w6 & 0xffu) + bi),
            bfloat(sc * float((w6 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w6 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w6 >> 24) & 0xffu) + bi)
        );
        dst4[7] = metal::vec<bfloat, 4>(
            bfloat(sc * float(w7 & 0xffu) + bi),
            bfloat(sc * float((w7 >> 8) & 0xffu) + bi),
            bfloat(sc * float((w7 >> 16) & 0xffu) + bi),
            bfloat(sc * float((w7 >> 24) & 0xffu) + bi)
        );
    }

    template <bool Full, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadAFrag(
        QS_CONST_REF(Bindings) b,
        int base_row,
        int k_col,
        short2 fc,
        int rows_left
    ) {
        const device bfloat* act = reinterpret_cast<const device bfloat*>(b.qs__op_act);
        const int r0 = int(fc.y);
        const int r1 = int(fc.y) + 8;
        metal::vec<bfloat, 4> q0 = metal::vec<bfloat, 4>(bfloat(0.0f));
        metal::vec<bfloat, 4> q1 = metal::vec<bfloat, 4>(bfloat(0.0f));
        if (Full || r0 < rows_left) {
            q0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                act + size_t(base_row + r0) * 256u + size_t(k_col + int(fc.x))
            );
        }
        if (Full || r1 < rows_left) {
            q1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                act + size_t(base_row + r1) * 256u + size_t(k_col + int(fc.x))
            );
        }
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadBFrag(
        const threadgroup qs_native_bf16* src,
        short2 fc
    ) {
        constexpr int BKP = 72;
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + int(fc.y) * BKP + int(fc.x)
        );
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + (int(fc.y) + 8) * BKP + int(fc.x)
        );
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE void mma16x32x16(
        thread metal::vec<float, 8>& c0,
        thread metal::vec<float, 8>& c1,
        metal::vec<bfloat, 8> a,
        metal::vec<bfloat, 8> b0,
        metal::vec<bfloat, 8> b1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            float
        >();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_b[i] = b0[i];
            ct_b[8 + i] = b1[i];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_c[i] = c0[i];
            ct_c[8 + i] = c1[i];
        }
        gemm_op.run(ct_a, ct_b, ct_c);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            c0[i] = ct_c[i];
            c1[i] = ct_c[8 + i];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadXn4(
        QS_CONST_REF(Bindings) b,
        int row,
        int stream_idx,
        int col
    ) {
        const device bfloat* xn = reinterpret_cast<const device bfloat*>(b.qs__op_xn);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            xn + size_t(row) * 8192u + size_t(stream_idx) * 2048u + size_t(col)
        );
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat lookupSigmoid(QS_CONST_REF(Bindings) b, bfloat x) {
        const device bfloat* sigtab = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
        return sigtab[as_type<ushort>(x)];
    }
#endif
};

struct HcAffineQ8PrefillUpMixStore {
    typedef HcAffineQ8PrefillUpMixStore Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * (size_t)TNX_HC_HIDDEN + (size_t)ctx.col_idx] = qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed4(
        QS_CONST_REF(Bindings) b,
        int row,
        int col,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* mixed = reinterpret_cast<device bfloat*>(b.qs__op_mixed);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(mixed + size_t(row) * 2048u + size_t(col)) = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_affine_pf_upmix_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_affine_pf_upmix_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcAffineQ8G64PrefillUpMixCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool Full, typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void runGemmKLoop(
        QS_CONST_REF(Bindings) b,
        int base_row,
        int rows_left,
        int wrow,
        int bj,
        const threadgroup qs_native_bf16* wt,
        threadgroup qs_native_bf16* wdst,
        short2 fc,
        thread metal::vec<float, 8>& c00,
        thread metal::vec<float, 8>& c01,
        thread metal::vec<float, 8>& c10,
        thread metal::vec<float, 8>& c11
    ) {
        constexpr int R = TNX_HC_N_DOWN;  // 256
        constexpr int BKP = 72;
        for (int k = 0; k < R; k += 64) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            Loader::loadWeightTileQ8G64(b, wrow, k, bj, wdst);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(disable)
            for (short kk1 = 0; kk1 < 64; kk1 += 32) {
                const metal::vec<bfloat, 8> a00 = Loader::template loadAFrag<Full>(b, base_row + 0,  k + int(kk1) + 0,  fc, rows_left - 0);
                const metal::vec<bfloat, 8> a01 = Loader::template loadAFrag<Full>(b, base_row + 0,  k + int(kk1) + 16, fc, rows_left - 0);
                const metal::vec<bfloat, 8> a10 = Loader::template loadAFrag<Full>(b, base_row + 16, k + int(kk1) + 0,  fc, rows_left - 16);
                const metal::vec<bfloat, 8> a11 = Loader::template loadAFrag<Full>(b, base_row + 16, k + int(kk1) + 16, fc, rows_left - 16);

                const metal::vec<bfloat, 8> b00 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 0,  fc);
                const metal::vec<bfloat, 8> b01 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 16, fc);
                const metal::vec<bfloat, 8> b10 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 0,  fc);
                const metal::vec<bfloat, 8> b11 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 16, fc);

                Loader::mma16x32x16(c00, c01, a00, b00, b10);
                Loader::mma16x32x16(c00, c01, a01, b01, b11);
                Loader::mma16x32x16(c10, c11, a10, b00, b10);
                Loader::mma16x32x16(c10, c11, a11, b01, b11);
            }
        }
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeHalf01Row(
        QS_CONST_REF(Bindings) b,
        int y_row,
        int tm,
        int lr,
        int rows,
        int h0,
        short fc_x,
        metal::vec<float, 4> u0,
        metal::vec<float, 4> u1,
        threadgroup qs_native_bf16* half01
    ) {
        if (lr >= rows) return;
        const int row = y_row + tm + lr;
        const int col = h0 + int(fc_x);
        const metal::vec<bfloat, 4> x0 = Loader::loadXn4(b, row, 0, col);
        const metal::vec<bfloat, 4> x1 = Loader::loadXn4(b, row, 1, col);
        const float p00 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[0]))) * float(x0[0])));
        const float p01 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[1]))) * float(x0[1])));
        const float p02 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[2]))) * float(x0[2])));
        const float p03 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[3]))) * float(x0[3])));
        const float p10 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[0]))) * float(x1[0])));
        const float p11 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[1]))) * float(x1[1])));
        const float p12 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[2]))) * float(x1[2])));
        const float p13 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[3]))) * float(x1[3])));
        threadgroup bfloat* dst = reinterpret_cast<threadgroup bfloat*>(half01) + (tm + lr) * 16 + int(fc_x);
        dst[0] = bfloat(p00 + p10);
        dst[1] = bfloat(p01 + p11);
        dst[2] = bfloat(p02 + p12);
        dst[3] = bfloat(p03 + p13);
    }

    template <typename Loader, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finishHalf23Row(
        QS_CONST_REF(Bindings) b,
        int y_row,
        int tm,
        int lr,
        int rows,
        int h0,
        short fc_x,
        metal::vec<float, 4> u2,
        metal::vec<float, 4> u3,
        const threadgroup qs_native_bf16* half01
    ) {
        if (lr >= rows) return;
        const int row = y_row + tm + lr;
        const int col = h0 + int(fc_x);
        const metal::vec<bfloat, 4> x2 = Loader::loadXn4(b, row, 2, col);
        const metal::vec<bfloat, 4> x3 = Loader::loadXn4(b, row, 3, col);
        const threadgroup bfloat* h01 = reinterpret_cast<const threadgroup bfloat*>(half01) + (tm + lr) * 16 + int(fc_x);

        const float p20 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u2[0]))) * float(x2[0])));
        const float p21 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u2[1]))) * float(x2[1])));
        const float p22 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u2[2]))) * float(x2[2])));
        const float p23 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u2[3]))) * float(x2[3])));
        const float p30 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u3[0]))) * float(x3[0])));
        const float p31 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u3[1]))) * float(x3[1])));
        const float p32 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u3[2]))) * float(x3[2])));
        const float p33 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u3[3]))) * float(x3[3])));

        const bfloat m0 = bfloat(float(bfloat(float(bfloat(float(h01[0]) + p20)) + p30)) * 0.25f);
        const bfloat m1 = bfloat(float(bfloat(float(bfloat(float(h01[1]) + p21)) + p31)) * 0.25f);
        const bfloat m2 = bfloat(float(bfloat(float(bfloat(float(h01[2]) + p22)) + p32)) * 0.25f);
        const bfloat m3 = bfloat(float(bfloat(float(bfloat(float(h01[3]) + p23)) + p33)) * 0.25f);
        Store::storeMixed4(b, row, col, metal::vec<bfloat, 4>(m0, m1, m2, m3));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) ws,
        QS_SHARED_PTR(qs_native_bf16) half01
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_affine_pf_upmix_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int H = TNX_HC_HIDDEN;  // 2048
        constexpr int BKP = 72;           // 64 + 16 / sizeof(bfloat)

        const int M = int(params.qs__op_m_rows);
        const uint t = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int h0 = int(QS_BLOCK_IDX_X()) * 16;
        const int y_row = int(QS_BLOCK_IDX_Y()) * 64;

        const int bi = int(t) >> 1;          // 0..63
        const int bj = (int(t) & 1) * 32;    // 0 or 32
        const int wrow = (bi >> 4) * H + h0 + (bi & 15);
        threadgroup qs_native_bf16* wdst = ws + bi * BKP + bj;

        const int tm = 32 * int(sg >> 1);    // 0 or 32
        const int tn = 32 * int(sg & 1u);    // 0 or 32
        const short2 fc = Loader::fragCoord(lane);
        const int base_row = y_row + tm;
        const int rows = M - base_row;

        metal::vec<float, 8> c00 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c01 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c10 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c11 = metal::vec<float, 8>(0.0f);

        if (y_row + 64 <= M) {
            runGemmKLoop<true, Loader>(b, base_row, rows, wrow, bj, ws + tn * BKP, wdst, fc, c00, c01, c10, c11);
        } else {
            runGemmKLoop<false, Loader>(b, base_row, rows, wrow, bj, ws + tn * BKP, wdst, fc, c00, c01, c10, c11);
        }

        const int s0 = 2 * int(sg & 1u);
        const int lr00 = 0 + int(fc.y);
        const int lr01 = 8 + int(fc.y);
        const int lr10 = 16 + int(fc.y);
        const int lr11 = 24 + int(fc.y);

        const metal::vec<float, 4> c00_lo(c00[0], c00[1], c00[2], c00[3]);
        const metal::vec<float, 4> c00_hi(c00[4], c00[5], c00[6], c00[7]);
        const metal::vec<float, 4> c01_lo(c01[0], c01[1], c01[2], c01[3]);
        const metal::vec<float, 4> c01_hi(c01[4], c01[5], c01[6], c01[7]);
        const metal::vec<float, 4> c10_lo(c10[0], c10[1], c10[2], c10[3]);
        const metal::vec<float, 4> c10_hi(c10[4], c10[5], c10[6], c10[7]);
        const metal::vec<float, 4> c11_lo(c11[0], c11[1], c11[2], c11[3]);
        const metal::vec<float, 4> c11_hi(c11[4], c11[5], c11[6], c11[7]);

        if (s0 == 0) {
            storeHalf01Row<Loader>(b, y_row, tm, lr00, rows, h0, fc.x, c00_lo, c01_lo, half01);
            storeHalf01Row<Loader>(b, y_row, tm, lr01, rows, h0, fc.x, c00_hi, c01_hi, half01);
            storeHalf01Row<Loader>(b, y_row, tm, lr10, rows, h0, fc.x, c10_lo, c11_lo, half01);
            storeHalf01Row<Loader>(b, y_row, tm, lr11, rows, h0, fc.x, c10_hi, c11_hi, half01);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (s0 != 0) {
            finishHalf23Row<Loader, Store>(b, y_row, tm, lr00, rows, h0, fc.x, c00_lo, c01_lo, half01);
            finishHalf23Row<Loader, Store>(b, y_row, tm, lr01, rows, h0, fc.x, c00_hi, c01_hi, half01);
            finishHalf23Row<Loader, Store>(b, y_row, tm, lr10, rows, h0, fc.x, c10_lo, c11_lo, half01);
            finishHalf23Row<Loader, Store>(b, y_row, tm, lr11, rows, h0, fc.x, c10_hi, c11_hi, half01);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_AFFINE_Q8G64_PREFILL_UPMIX_CORE_QKH_HPP
