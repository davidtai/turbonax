// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q8-G64 Hyper-Connection Decode Launch 1 Core
// (`HcAffineQ8G64L1Core`) and stateless KGDAG hooks.
//
// Fused decode/small-batch (1 <= M <= 16) Launch 1 for 4-stream BF16 Hyper-Connections
// with affine 8-bit group-size-64 projections (`HC=4, H=2048, K=8192, R=256, GS=64`):
//   1. Optional deferred residual write (`h_next = bf16(h_in + bf16(prev_out * prev_inj))`)
//   2. Per-stream RMSNorm into threadgroup `xs[2048]` (`y = bf16(v * rsqrt(ss/H + eps) * (norm_add + w))`)
//   3. Per-stream K-slice affine Q8-G64 down GEMV (`parts[row][s][0..255]`) and optional
//      branch-inject GEMV (`parts[row][s][256..259]`)
//   4. Strip-partitioned device stores of `xn` (and optional `h_next`) emitted LAST so
//      device weight loads never stall behind unproven-disjoint stores.
//
// All thread-local intermediates stay in explicit scalar / `float4` SSA registers (0 LLVM AIR
// stack allocas across all 12 graphs).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcAffineQ8L1Loader<WithWrite, WithInj, Rps>`)
//   - `Binding::store_t` (`HcAffineQ8L1Store<WithWrite>`)
//
// Grid: `(1, 4 * (256 / (8 * RPS) + WithInj), M)` threadgroups, Threadgroup: `(256, 1, 1)`.

#ifndef QS_HC_AFFINE_Q8G64_L1_CORE_QKH_HPP
#define QS_HC_AFFINE_Q8G64_L1_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcAffineQ8G64L1Core serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcAffineQ8G64L1Core serves HIDDEN == 2048");
static_assert(TNX_HC_N_DOWN == 256, "HcAffineQ8G64L1Core serves N_DOWN == 256");

namespace qs_hooks {

template <bool WithWrite, bool WithInj, int Rps>
struct HcAffineQ8L1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR int kRps = Rps;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(
            ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]
        );
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW(
        QS_CONST_REF(Bindings) b,
        uint s,
        uint t,
        thread float4& wv0,
        thread float4& wv1
    ) {
        const device bfloat* wp = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + size_t(s) * size_t(TNX_HC_HIDDEN);
        wv0 = float4(
            float(wp[int(t) + 0 * 256]),
            float(wp[int(t) + 1 * 256]),
            float(wp[int(t) + 2 * 256]),
            float(wp[int(t) + 3 * 256])
        );
        wv1 = float4(
            float(wp[int(t) + 4 * 256]),
            float(wp[int(t) + 5 * 256]),
            float(wp[int(t) + 6 * 256]),
            float(wp[int(t) + 7 * 256])
        );
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadStream(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint s,
        uint g,
        uint t,
        size_t base,
        thread float4& v0,
        thread float4& v1,
        thread bfloat& y_mine
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_h_in) + base;
        float ss = 0.0f;
        y_mine = bfloat(0.0f);
        if constexpr (WithWrite) {
            const device bfloat* bq = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out) + size_t(row) * size_t(TNX_HC_HIDDEN);
            const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            const float g_s = float(gate[size_t(row) * size_t(TNX_HC_COUNT) + size_t(s)]);
            const bfloat y0 = bfloat(float(xp[int(t) + 0 * 256]) + float(bfloat(float(bq[int(t) + 0 * 256]) * g_s)));
            const bfloat y1 = bfloat(float(xp[int(t) + 1 * 256]) + float(bfloat(float(bq[int(t) + 1 * 256]) * g_s)));
            const bfloat y2 = bfloat(float(xp[int(t) + 2 * 256]) + float(bfloat(float(bq[int(t) + 2 * 256]) * g_s)));
            const bfloat y3 = bfloat(float(xp[int(t) + 3 * 256]) + float(bfloat(float(bq[int(t) + 3 * 256]) * g_s)));
            const bfloat y4 = bfloat(float(xp[int(t) + 4 * 256]) + float(bfloat(float(bq[int(t) + 4 * 256]) * g_s)));
            const bfloat y5 = bfloat(float(xp[int(t) + 5 * 256]) + float(bfloat(float(bq[int(t) + 5 * 256]) * g_s)));
            const bfloat y6 = bfloat(float(xp[int(t) + 6 * 256]) + float(bfloat(float(bq[int(t) + 6 * 256]) * g_s)));
            const bfloat y7 = bfloat(float(xp[int(t) + 7 * 256]) + float(bfloat(float(bq[int(t) + 7 * 256]) * g_s)));
            if (g == 0u) y_mine = y0;
            if (g == 1u) y_mine = y1;
            if (g == 2u) y_mine = y2;
            if (g == 3u) y_mine = y3;
            if (g == 4u) y_mine = y4;
            if (g == 5u) y_mine = y5;
            if (g == 6u) y_mine = y6;
            if (g == 7u) y_mine = y7;
            v0 = float4(float(y0), float(y1), float(y2), float(y3));
            v1 = float4(float(y4), float(y5), float(y6), float(y7));
        } else {
            v0 = float4(
                float(xp[int(t) + 0 * 256]),
                float(xp[int(t) + 1 * 256]),
                float(xp[int(t) + 2 * 256]),
                float(xp[int(t) + 3 * 256])
            );
            v1 = float4(
                float(xp[int(t) + 4 * 256]),
                float(xp[int(t) + 5 * 256]),
                float(xp[int(t) + 6 * 256]),
                float(xp[int(t) + 7 * 256])
            );
        }
        ss += v0.x * v0.x;
        ss += v0.y * v0.y;
        ss += v0.z * v0.z;
        ss += v0.w * v0.w;
        ss += v1.x * v1.x;
        ss += v1.y * v1.y;
        ss += v1.z * v1.z;
        ss += v1.w * v1.w;
        return ss;
    }

    static QS_DEVICE QS_FORCEINLINE float qdotU8x8(
        const device uint8_t* w,
        float4 x0,
        float4 x1,
        float scale,
        float bias,
        float sum
    ) {
        float accum = 0.0f;
        accum += x0.x * float(w[0]);
        accum += x0.y * float(w[1]);
        accum += x0.z * float(w[2]);
        accum += x0.w * float(w[3]);
        accum += x1.x * float(w[4]);
        accum += x1.y * float(w[5]);
        accum += x1.z * float(w[6]);
        accum += x1.w * float(w[7]);
        return scale * accum + sum * bias;
    }

    static QS_DEVICE QS_FORCEINLINE float qdotU8x4(
        const device uint8_t* w,
        float4 x0,
        float scale,
        float bias,
        float sum
    ) {
        float accum = 0.0f;
        accum += x0.x * float(w[0]);
        accum += x0.y * float(w[1]);
        accum += x0.z * float(w[2]);
        accum += x0.w * float(w[3]);
        return scale * accum + sum * bias;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void runDownSlice(
        QS_CONST_REF(Bindings) b,
        int ks,
        int out_row,
        uint lane,
        const threadgroup bfloat* xs,
        thread float& r0,
        thread float& r1,
        thread float& r2,
        thread float& r3
    ) {
        constexpr int K = TNX_HC_COUNT * TNX_HC_HIDDEN; // 8192
        constexpr int SLICE = TNX_HC_HIDDEN;            // 2048
        constexpr int GS = 64;
        constexpr int GROUPS = K / GS;                  // 128
        constexpr int ROW_BYTES = K;                    // 8192 (bits=8)
        constexpr int VPT = 8;
        constexpr int BLOCK = VPT * 32;                 // 256
        constexpr int SCALE_STEP = GS / VPT;            // 8

        const device uint8_t* wq = reinterpret_cast<const device uint8_t*>(b.qs__op_down_w)
            + size_t(out_row) * size_t(ROW_BYTES) + size_t(ks) * size_t(SLICE) + size_t(lane) * size_t(VPT);
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_down_s)
            + size_t(out_row) * size_t(GROUPS) + size_t(ks) * size_t(SLICE / GS) + size_t(lane / SCALE_STEP);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_down_b)
            + size_t(out_row) * size_t(GROUPS) + size_t(ks) * size_t(SLICE / GS) + size_t(lane / SCALE_STEP);
        const threadgroup bfloat* xp = xs + size_t(lane) * size_t(VPT);

        r0 = 0.0f;
        r1 = 0.0f;
        r2 = 0.0f;
        r3 = 0.0f;

        for (int k = 0; k < SLICE; k += BLOCK) {
            const float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            const float4 x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
            float sum = 0.0f;
            sum += x0.x;
            sum += x0.y;
            sum += x0.z;
            sum += x0.w;
            sum += x1.x;
            sum += x1.y;
            sum += x1.z;
            sum += x1.w;

            r0 += qdotU8x8(wq, x0, x1, float(sp[0]), float(bp[0]), sum);
            if constexpr (Rps >= 2) {
                r1 += qdotU8x8(wq + size_t(ROW_BYTES), x0, x1, float(sp[GROUPS]), float(bp[GROUPS]), sum);
            }
            if constexpr (Rps >= 4) {
                r2 += qdotU8x8(wq + size_t(2 * ROW_BYTES), x0, x1, float(sp[2 * GROUPS]), float(bp[2 * GROUPS]), sum);
                r3 += qdotU8x8(wq + size_t(3 * ROW_BYTES), x0, x1, float(sp[3 * GROUPS]), float(bp[3 * GROUPS]), sum);
            }
            wq += BLOCK;
            sp += BLOCK / GS;
            bp += BLOCK / GS;
            xp += BLOCK;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float runInjectSlice(
        QS_CONST_REF(Bindings) b,
        int ks,
        int r,
        uint lane,
        const threadgroup bfloat* xs
    ) {
        if constexpr (WithInj) {
            constexpr int K = TNX_HC_COUNT * TNX_HC_HIDDEN; // 8192
            constexpr int SLICE = TNX_HC_HIDDEN;            // 2048
            constexpr int GS = 64;
            constexpr int GROUPS = K / GS;                  // 128
            constexpr int ROW_BYTES = K;                    // 8192
            constexpr int VPT = 4;
            constexpr int BLOCK = VPT * 32;                 // 128
            constexpr int SCALE_STEP = GS / VPT;            // 16

            const device uint8_t* wq = reinterpret_cast<const device uint8_t*>(b.qs__op_inject_w)
                + size_t(r) * size_t(ROW_BYTES) + size_t(ks) * size_t(SLICE) + size_t(lane) * size_t(VPT);
            const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_s)
                + size_t(r) * size_t(GROUPS) + size_t(ks) * size_t(SLICE / GS) + size_t(lane / SCALE_STEP);
            const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_b)
                + size_t(r) * size_t(GROUPS) + size_t(ks) * size_t(SLICE / GS) + size_t(lane / SCALE_STEP);
            const threadgroup bfloat* xp = xs + size_t(lane) * size_t(VPT);

            float result = 0.0f;
            for (int k = 0; k < SLICE; k += BLOCK) {
                const float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                float sum = 0.0f;
                sum += x0.x;
                sum += x0.y;
                sum += x0.z;
                sum += x0.w;
                result += qdotU8x4(wq, x0, float(sp[0]), float(bp[0]), sum);
                wq += BLOCK;
                sp += BLOCK / GS;
                bp += BLOCK / GS;
                xp += BLOCK;
            }
            return result;
        } else {
            return 0.0f;
        }
    }
#endif
};

struct HcAffineQ8L1NoWriteNoInjRps1Loader   { typedef HcAffineQ8L1Loader<false, false, 1> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1NoWriteNoInjRps2Loader   { typedef HcAffineQ8L1Loader<false, false, 2> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1NoWriteNoInjRps4Loader   { typedef HcAffineQ8L1Loader<false, false, 4> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1NoWriteWithInjRps1Loader { typedef HcAffineQ8L1Loader<false, true,  1> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1NoWriteWithInjRps2Loader { typedef HcAffineQ8L1Loader<false, true,  2> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1NoWriteWithInjRps4Loader { typedef HcAffineQ8L1Loader<false, true,  4> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteNoInjRps1Loader     { typedef HcAffineQ8L1Loader<true,  false, 1> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteNoInjRps2Loader     { typedef HcAffineQ8L1Loader<true,  false, 2> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteNoInjRps4Loader     { typedef HcAffineQ8L1Loader<true,  false, 4> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteWithInjRps1Loader   { typedef HcAffineQ8L1Loader<true,  true,  1> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteWithInjRps2Loader   { typedef HcAffineQ8L1Loader<true,  true,  2> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L1WriteWithInjRps4Loader   { typedef HcAffineQ8L1Loader<true,  true,  4> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

template <bool WithWrite>
struct HcAffineQ8L1Store {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_parts[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * (TNX_HC_N_DOWN + TNX_HC_COUNT)) + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePart(
        QS_CONST_REF(Bindings) b,
        uint row,
        int ks,
        int idx,
        float val
    ) {
        constexpr int KS = TNX_HC_COUNT;
        constexpr int PR = TNX_HC_N_DOWN + TNX_HC_COUNT; // 260
        device float* pp = reinterpret_cast<device float*>(b.qs__op_parts)
            + (size_t(row) * size_t(KS) + size_t(ks)) * size_t(PR);
        pp[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStreamStrip(
        QS_CONST_REF(Bindings) b,
        size_t at,
        bfloat n_mine,
        bfloat y_mine
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_xn)[at] = n_mine;
        if constexpr (WithWrite) {
            reinterpret_cast<device bfloat*>(b.qs__op_h_next)[at] = y_mine;
        }
    }
#endif
};

struct HcAffineQ8L1NoWriteStore { typedef HcAffineQ8L1Store<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcAffineQ8L1WriteStore   { typedef HcAffineQ8L1Store<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_affine_q8_l1_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_affine_q8_l1_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcAffineQ8G64L1Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) xs,
        QS_SHARED_PTR(float) npart
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_affine_q8_l1_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int HC = TNX_HC_COUNT;      // 4
        constexpr int H = TNX_HC_HIDDEN;      // 2048
        constexpr int K = HC * H;             // 8192
        constexpr int R = TNX_HC_N_DOWN;      // 256
        constexpr int PER = H / 256;          // 8
        constexpr int RPS = Loader::kRps;     // 1, 2, or 4
        constexpr int ROWS_TG = 8 * RPS;
        constexpr int NDG = R / ROWS_TG;      // 32, 16, or 8
        static_assert(R % ROWS_TG == 0 && PER <= NDG, "every stream strip has a dedicated TG");

        const uint gy = QS_BLOCK_IDX_Y();
        const uint row = QS_BLOCK_IDX_Z();
        const uint t = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint s = gy & 3u;
        const uint g = gy >> 2u;
        const size_t base = size_t(row) * size_t(K) + size_t(s) * size_t(H);

        float4 wv0, wv1;
        Loader::loadNormW(b, s, t, wv0, wv1);

        float4 v0, v1;
        bfloat y_mine = bfloat(0.0f);
        float ss = Loader::loadStream(b, row, s, g, t, base, v0, v1, y_mine);

        ss = metal::simd_sum(ss);
        if (lane == 0u) npart[sg] = ss;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) tot += npart[i];
        const float inv = metal::rsqrt(tot / float(H) + params.qs__op_eps);
        const float norm_add = params.qs__op_norm_add;

        const bfloat n0 = bfloat(v0.x * inv * (norm_add + wv0.x));
        const bfloat n1 = bfloat(v0.y * inv * (norm_add + wv0.y));
        const bfloat n2 = bfloat(v0.z * inv * (norm_add + wv0.z));
        const bfloat n3 = bfloat(v0.w * inv * (norm_add + wv0.w));
        const bfloat n4 = bfloat(v1.x * inv * (norm_add + wv1.x));
        const bfloat n5 = bfloat(v1.y * inv * (norm_add + wv1.y));
        const bfloat n6 = bfloat(v1.z * inv * (norm_add + wv1.z));
        const bfloat n7 = bfloat(v1.w * inv * (norm_add + wv1.w));
        xs[int(t) + 0 * 256] = n0;
        xs[int(t) + 1 * 256] = n1;
        xs[int(t) + 2 * 256] = n2;
        xs[int(t) + 3 * 256] = n3;
        xs[int(t) + 4 * 256] = n4;
        xs[int(t) + 5 * 256] = n5;
        xs[int(t) + 6 * 256] = n6;
        xs[int(t) + 7 * 256] = n7;
        bfloat n_mine = bfloat(0.0f);
        if (g == 0u) n_mine = n0;
        if (g == 1u) n_mine = n1;
        if (g == 2u) n_mine = n2;
        if (g == 3u) n_mine = n3;
        if (g == 4u) n_mine = n4;
        if (g == 5u) n_mine = n5;
        if (g == 6u) n_mine = n6;
        if (g == 7u) n_mine = n7;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int ks = int(s);
        if (int(g) < NDG) {
            const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
            float r0, r1, r2, r3;
            Loader::runDownSlice(b, ks, out_row, lane, xs, r0, r1, r2, r3);
            {
                const float val = metal::simd_sum(r0);
                if (lane == 0u) Store::storePart(b, row, ks, out_row + 0, val);
            }
            if constexpr (RPS >= 2) {
                const float val = metal::simd_sum(r1);
                if (lane == 0u) Store::storePart(b, row, ks, out_row + 1, val);
            }
            if constexpr (RPS >= 4) {
                const float val2 = metal::simd_sum(r2);
                if (lane == 0u) Store::storePart(b, row, ks, out_row + 2, val2);
                const float val3 = metal::simd_sum(r3);
                if (lane == 0u) Store::storePart(b, row, ks, out_row + 3, val3);
            }
        } else if constexpr (Loader::kWithInj) {
            if (int(sg) < HC) {
                const int r = int(sg);
                const float result = Loader::runInjectSlice(b, ks, r, lane, xs);
                const float val = metal::simd_sum(result);
                if (lane == 0u) Store::storePart(b, row, ks, R + r, val);
            }
        }

        // Device stores last so weight loads never stall on unproven-disjoint stores.
        if (int(g) < PER) {
            const size_t at = base + size_t(t) + size_t(g) * 256u;
            Store::storeStreamStrip(b, at, n_mine, y_mine);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_AFFINE_Q8G64_L1_CORE_QKH_HPP
