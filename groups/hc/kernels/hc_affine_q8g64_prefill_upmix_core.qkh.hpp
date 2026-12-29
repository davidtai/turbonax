// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q8-G64 Hyper-Connection Prefill Up+Mix NAX Core
// (`HcAffineQ8G64PrefillUpMixCore`) and stateless KGDAG hooks.
//
// Fused prefill (any M >= 1) NAX up-projection + sigmoid mix + 4-stream mean (`HC=4, H=2048, R=256, GS=64`):
//   - Tiles `[M, 256] @ [4 * 2048, 256]^T` in `(BM, BN=64, BK=64)` tiles (`BM=64/NSG=4` or `BM=128/NSG=8`)
//     using Metal 4.0 `mpp::tensor_ops::matmul2d(16, 32, 16, false, true, true, multiply_accumulate)`
//     in the exact `k = 0, 64, 128, 192` K-order of `qmm_t_nax`.
//   - Double-buffered weight staging (`2 x 64 x 72` BF16 = 18,432 B) with 128-bit `uint4` weight loads
//     and 1 barrier per K-step (prefetching `k + 64` raw weights across the `k` NAX MMAs).
//   - Epilogue aliases `half01` onto stage 0 of `ws` (free after the `k = 192` barrier since `k = 192`
//     reads stage 1), applies `sigtab[as_type<ushort>(bfloat(acc))]`, multiplies by `xn`, sums streams
//     in exact BF16 stream order `((s0 + s1) + s2) + s3`, and stores `mixed[M, 2048] = bfloat(sum * 0.25f)`.
//   - Never materializes `[M, 8192]` `up`, `mix`, or `prod` in DRAM.
//
// All tile accumulators and fragments live in explicit named SSA registers (0 non-MPP LLVM AIR allocas).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcAffineQ8PrefillUpMixLoader` [BM=64, NSG=4] / `HcAffineQ8PrefillUpMixBm128Loader` [BM=128, NSG=8])
//   - `Binding::store_t` (`HcAffineQ8PrefillUpMixStore`)
//
// Grid: `(128, ceilDiv(M, BM), 1)` threadgroups (`128 = 2048 / 16`), Threadgroup: `(NSG * 32, 1, 1)`.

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

template <int kBmVal, int kNsgVal>
struct HcAffineQ8PrefillUpMixLoaderT {
    typedef HcAffineQ8PrefillUpMixLoaderT<kBmVal, kNsgVal> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR int kNsg = kNsgVal;
    static_assert((kBm == 64 && kNsg == 4) || (kBm == 128 && kNsg == 8), "HcAffineQ8PrefillUpMixLoaderT supports (64,4) or (128,8)");

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_act[(size_t)ctx.row_idx * (size_t)TNX_HC_N_DOWN + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct RawWeightTile {
        uint4 v0;
        uint4 v1; // unused when kNsg == 8
        float sc;
        float bi;
    };

    static QS_DEVICE QS_FORCEINLINE short2 fragCoord(ushort lane) {
        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
        const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
        return short2(fn, fm);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RawWeightTile prefetchWeightTileQ8G64(
        QS_CONST_REF(Bindings) b,
        int wrow,
        int k,
        int bj
    ) {
        // R=256 -> 64 uint32 words/row, 4 G64 groups/row.
        // kNsg==4 (128 threads): 2x uint4 (32 Q8 elems/thread); kNsg==8 (256 threads): 1x uint4 (16 Q8 elems/thread).
        // `wrow * 64`, `k >> 2` (0/16/32/48), and `bj >> 2` (0/4/8/12) are all 16-byte aligned; dispatcher enforces up_w 16B alignment.
        const device uint32_t* wsrc = reinterpret_cast<const device uint32_t*>(b.qs__op_up_w)
            + size_t(wrow) * 64u + size_t(k >> 2) + size_t(bj >> 2);
        const size_t gi = size_t(wrow) * 4u + size_t(k >> 6);
        RawWeightTile raw;
        raw.v0 = *reinterpret_cast<const device uint4*>(wsrc);
        if constexpr (kNsg == 4) {
            raw.v1 = *reinterpret_cast<const device uint4*>(wsrc + 4);
        } else {
            raw.v1 = uint4(0u);
        }
        raw.sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_s)[gi]);
        raw.bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_b)[gi]);
        return raw;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> unpackWord4(uint32_t w, float sc, float bi) {
        return metal::vec<bfloat, 4>(
            bfloat(sc * float(w & 0xffu) + bi),
            bfloat(sc * float((w >> 8) & 0xffu) + bi),
            bfloat(sc * float((w >> 16) & 0xffu) + bi),
            bfloat(sc * float((w >> 24) & 0xffu) + bi)
        );
    }

    static QS_DEVICE QS_FORCEINLINE void storeWeightTileQ8G64(
        RawWeightTile raw,
        threadgroup qs_native_bf16* wdst
    ) {
        threadgroup metal::vec<bfloat, 4>* dst4 = reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(wdst);
        dst4[0] = unpackWord4(raw.v0.x, raw.sc, raw.bi);
        dst4[1] = unpackWord4(raw.v0.y, raw.sc, raw.bi);
        dst4[2] = unpackWord4(raw.v0.z, raw.sc, raw.bi);
        dst4[3] = unpackWord4(raw.v0.w, raw.sc, raw.bi);
        if constexpr (kNsg == 4) {
            dst4[4] = unpackWord4(raw.v1.x, raw.sc, raw.bi);
            dst4[5] = unpackWord4(raw.v1.y, raw.sc, raw.bi);
            dst4[6] = unpackWord4(raw.v1.z, raw.sc, raw.bi);
            dst4[7] = unpackWord4(raw.v1.w, raw.sc, raw.bi);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* actRowPtr(
        QS_CONST_REF(Bindings) b,
        int row,
        short fc_x
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_act) + size_t(row) * 256u + size_t(int(fc_x));
    }

    template <bool Full>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadAFragPtr(
        const device bfloat* row0_ptr,
        const device bfloat* row1_ptr,
        int k_col,
        int r0,
        int r1,
        int rows_left
    ) {
        metal::vec<bfloat, 4> q0 = metal::vec<bfloat, 4>(bfloat(0.0f));
        metal::vec<bfloat, 4> q1 = metal::vec<bfloat, 4>(bfloat(0.0f));
        if (Full || r0 < rows_left) {
            q0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(row0_ptr + k_col);
        }
        if (Full || r1 < rows_left) {
            q1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(row1_ptr + k_col);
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
    static QS_DEVICE QS_FORCEINLINE const device bfloat* xnRowPtr(
        QS_CONST_REF(Bindings) b,
        int row,
        int col
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_xn) + size_t(row) * 8192u + size_t(col);
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadXn4Ptr(
        const device bfloat* xn_row,
        int stream_idx
    ) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xn_row + stream_idx * 2048);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat lookupSigmoid(QS_CONST_REF(Bindings) b, bfloat x) {
        const device bfloat* sigtab = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
        return sigtab[as_type<ushort>(x)];
    }
#endif
};

struct HcAffineQ8PrefillUpMixLoader {
    typedef HcAffineQ8PrefillUpMixLoaderT<64, 4> Impl;
};
struct HcAffineQ8PrefillUpMixBm128Loader {
    typedef HcAffineQ8PrefillUpMixLoaderT<128, 8> Impl;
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
    static QS_DEVICE QS_FORCEINLINE device bfloat* mixedRowPtr(
        QS_CONST_REF(Bindings) b,
        int row,
        int col
    ) {
        return reinterpret_cast<device bfloat*>(b.qs__op_mixed) + size_t(row) * 2048u + size_t(col);
    }

    static QS_DEVICE QS_FORCEINLINE void storeMixed4Ptr(
        device bfloat* dst,
        metal::vec<bfloat, 4> val
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst) = val;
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
    template <bool Full, typename Loader>
    static QS_DEVICE QS_FORCEINLINE void runKStep(
        const device bfloat* act_r0,
        const device bfloat* act_r1,
        const device bfloat* act_r2,
        const device bfloat* act_r3,
        int k,
        int r0,
        int rows_left,
        const threadgroup qs_native_bf16* wt,
        short2 fc,
        thread metal::vec<float, 8>& c00,
        thread metal::vec<float, 8>& c01,
        thread metal::vec<float, 8>& c10,
        thread metal::vec<float, 8>& c11
    ) {
        constexpr int BKP = 72;
        #pragma clang loop unroll(full)
        for (short kk1 = 0; kk1 < 64; kk1 += 32) {
            const metal::vec<bfloat, 8> a00 = Loader::template loadAFragPtr<Full>(act_r0, act_r1, k + int(kk1) + 0,  r0,      r0 + 8,  rows_left);
            const metal::vec<bfloat, 8> a01 = Loader::template loadAFragPtr<Full>(act_r0, act_r1, k + int(kk1) + 16, r0,      r0 + 8,  rows_left);
            const metal::vec<bfloat, 8> a10 = Loader::template loadAFragPtr<Full>(act_r2, act_r3, k + int(kk1) + 0,  r0 + 16, r0 + 24, rows_left);
            const metal::vec<bfloat, 8> a11 = Loader::template loadAFragPtr<Full>(act_r2, act_r3, k + int(kk1) + 16, r0 + 16, r0 + 24, rows_left);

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

    template <bool Full, typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void runGemmKLoop(
        QS_CONST_REF(Bindings) b,
        int base_row,
        int rows_left,
        int wrow,
        int bj,
        int tn,
        int w_off,
        threadgroup qs_native_bf16* ws0,
        short2 fc,
        thread metal::vec<float, 8>& c00,
        thread metal::vec<float, 8>& c01,
        thread metal::vec<float, 8>& c10,
        thread metal::vec<float, 8>& c11
    ) {
        constexpr int BKP = 72;
        constexpr int STAGE = 64 * BKP; // 4608 bf16
        threadgroup qs_native_bf16* ws1 = ws0 + STAGE;

        const int r0 = int(fc.y);
        const device bfloat* act_r0 = Loader::actRowPtr(b, base_row + r0, fc.x);
        const device bfloat* act_r1 = act_r0 + 8 * 256;
        const device bfloat* act_r2 = act_r0 + 16 * 256;
        const device bfloat* act_r3 = act_r0 + 24 * 256;

        // Prefetch k = 0 into stage 0 (ws0).
        Loader::storeWeightTileQ8G64(Loader::prefetchWeightTileQ8G64(b, wrow, 0, bj), ws0 + w_off);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Steps s = 0, 1, 2 (k = 0, 64, 128): prefetch raw k+64 weights across the k MMAs.
        for (int s = 0; s < 3; ++s) {
            const int k = s * 64;
            threadgroup qs_native_bf16* cur_ws = (s & 1) ? ws1 : ws0;
            threadgroup qs_native_bf16* nxt_ws = (s & 1) ? ws0 : ws1;
            const auto raw_next = Loader::prefetchWeightTileQ8G64(b, wrow, k + 64, bj);
            runKStep<Full, Loader>(act_r0, act_r1, act_r2, act_r3, k, r0, rows_left, cur_ws + tn * BKP, fc, c00, c01, c10, c11);
            Loader::storeWeightTileQ8G64(raw_next, nxt_ws + w_off);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Final step k = 192 reads stage 1 (ws1); stage 0 (ws0) is synchronized and free for half01.
        runKStep<Full, Loader>(act_r0, act_r1, act_r2, act_r3, 192, r0, rows_left, ws1 + tn * BKP, fc, c00, c01, c10, c11);
    }

    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeHalf01Row(
        QS_CONST_REF(Bindings) b,
        const device bfloat* xn_row,
        int tm,
        int lr,
        int rows,
        short fc_x,
        metal::vec<float, 4> u0,
        metal::vec<float, 4> u1,
        threadgroup qs_native_bf16* half01
    ) {
        if (lr >= rows) return;
        const metal::vec<bfloat, 4> x0 = Loader::loadXn4Ptr(xn_row, 0);
        const metal::vec<bfloat, 4> x1 = Loader::loadXn4Ptr(xn_row, 1);
        const float p00 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[0]))) * float(x0[0])));
        const float p01 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[1]))) * float(x0[1])));
        const float p02 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[2]))) * float(x0[2])));
        const float p03 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u0[3]))) * float(x0[3])));
        const float p10 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[0]))) * float(x1[0])));
        const float p11 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[1]))) * float(x1[1])));
        const float p12 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[2]))) * float(x1[2])));
        const float p13 = float(bfloat(float(Loader::lookupSigmoid(b, bfloat(u1[3]))) * float(x1[3])));
        threadgroup bfloat* dst = reinterpret_cast<threadgroup bfloat*>(half01) + (tm + lr) * 16 + int(fc_x);
        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) = metal::vec<bfloat, 4>(
            bfloat(p00 + p10), bfloat(p01 + p11), bfloat(p02 + p12), bfloat(p03 + p13)
        );
    }

    template <typename Loader, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finishHalf23Row(
        QS_CONST_REF(Bindings) b,
        const device bfloat* xn_row,
        device bfloat* mix_row,
        int tm,
        int lr,
        int rows,
        short fc_x,
        metal::vec<float, 4> u2,
        metal::vec<float, 4> u3,
        const threadgroup qs_native_bf16* half01
    ) {
        if (lr >= rows) return;
        const metal::vec<bfloat, 4> x2 = Loader::loadXn4Ptr(xn_row, 2);
        const metal::vec<bfloat, 4> x3 = Loader::loadXn4Ptr(xn_row, 3);
        const threadgroup bfloat* h01p = reinterpret_cast<const threadgroup bfloat*>(half01) + (tm + lr) * 16 + int(fc_x);
        const metal::vec<bfloat, 4> h01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(h01p);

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
        Store::storeMixed4Ptr(mix_row, metal::vec<bfloat, 4>(m0, m1, m2, m3));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) ws
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_affine_pf_upmix_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int H = TNX_HC_HIDDEN;  // 2048
        constexpr int BKP = 72;           // 64 + 16 / sizeof(bfloat)
        constexpr int BM = Loader::kBm;
        constexpr int NSG = Loader::kNsg;

        const int M = int(params.qs__op_m_rows);
        const uint t = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int h0 = int(QS_BLOCK_IDX_X()) * 16;
        const int y_row = int(QS_BLOCK_IDX_Y()) * BM;

        const int bi = (NSG == 4) ? (int(t) >> 1) : (int(t) >> 2);
        const int bj = (NSG == 4) ? ((int(t) & 1) * 32) : ((int(t) & 3) * 16);
        const int wrow = (bi >> 4) * H + h0 + (bi & 15);
        const int w_off = bi * BKP + bj;

        const int tm = 32 * int(sg >> 1);
        const int tn = 32 * int(sg & 1u);
        const short2 fc = Loader::fragCoord(lane);
        const int base_row = y_row + tm;
        const int rows = M - base_row;

        metal::vec<float, 8> c00 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c01 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c10 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c11 = metal::vec<float, 8>(0.0f);

        if (y_row + BM <= M) {
            runGemmKLoop<true, Loader>(b, base_row, rows, wrow, bj, tn, w_off, ws, fc, c00, c01, c10, c11);
        } else {
            runGemmKLoop<false, Loader>(b, base_row, rows, wrow, bj, tn, w_off, ws, fc, c00, c01, c10, c11);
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

        const int col = h0 + int(fc.x);
        const device bfloat* xn_r0 = Loader::xnRowPtr(b, base_row + lr00, col);
        device bfloat* mix_r0 = Store::mixedRowPtr(b, base_row + lr00, col);

        // half01 (BM * 16 bf16 <= 2048 bf16) safely aliases stage 0 of ws (4608 bf16),
        // which was last read during k = 128 before the k = 192 barrier.
        if (s0 == 0) {
            storeHalf01Row<Loader>(b, xn_r0 + 0 * 8192,  tm, lr00, rows, fc.x, c00_lo, c01_lo, ws);
            storeHalf01Row<Loader>(b, xn_r0 + 8 * 8192,  tm, lr01, rows, fc.x, c00_hi, c01_hi, ws);
            storeHalf01Row<Loader>(b, xn_r0 + 16 * 8192, tm, lr10, rows, fc.x, c10_lo, c11_lo, ws);
            storeHalf01Row<Loader>(b, xn_r0 + 24 * 8192, tm, lr11, rows, fc.x, c10_hi, c11_hi, ws);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (s0 != 0) {
            finishHalf23Row<Loader, Store>(b, xn_r0 + 0 * 8192,  mix_r0 + 0 * 2048,  tm, lr00, rows, fc.x, c00_lo, c01_lo, ws);
            finishHalf23Row<Loader, Store>(b, xn_r0 + 8 * 8192,  mix_r0 + 8 * 2048,  tm, lr01, rows, fc.x, c00_hi, c01_hi, ws);
            finishHalf23Row<Loader, Store>(b, xn_r0 + 16 * 8192, mix_r0 + 16 * 2048, tm, lr10, rows, fc.x, c10_lo, c11_lo, ws);
            finishHalf23Row<Loader, Store>(b, xn_r0 + 24 * 8192, mix_r0 + 24 * 2048, tm, lr11, rows, fc.x, c10_hi, c11_hi, ws);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_AFFINE_Q8G64_PREFILL_UPMIX_CORE_QKH_HPP
