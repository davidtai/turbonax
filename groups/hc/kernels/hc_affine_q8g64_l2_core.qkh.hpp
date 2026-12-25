// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q8-G64 Hyper-Connection Decode Launch 2 Core
// (`HcAffineQ8G64L2Core`) and stateless KGDAG hooks.
//
// Fused decode/small-batch (1 <= M <= 16) Launch 2 for 4-stream BF16 Hyper-Connections
// with affine 8-bit group-size-64 up projection (`HC=4, H=2048, K=8192, R=256, GS=64`):
//   1. Prefetch normed stream element `xnv` before weight traffic
//   2. Combine 4 K-slice partials `parts[row][0..3][i]` * `inv_hc` -> `silu` into `acts[256]`
//      (and optional `2 * sigmoid` for inject rows `256..259` on `tgid.y == 0`)
//   3. Chunk-parallel affine Q8-G64 up GEMV into `q[NO * 33]` (bank-conflict padded stride 33)
//   4. Fixed chunk-order sum (`c = 0..31`) -> `sigmoid(acc) * xnv` -> 4-stream simd shuffle-down
//      mean -> `mixed[row][h]` (and optional `inj[row][0..3]`).
//
// All thread-local intermediates stay in explicit `float4` SSA registers (0 LLVM AIR stack allocas).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcAffineQ8L2Loader<WithInj, No>`)
//   - `Binding::store_t` (`HcAffineQ8L2Store<WithInj>`)
//
// Grid: `(1, 8192 / NO, M)` threadgroups, Threadgroup: `(320, 1, 1)`.

#ifndef QS_HC_AFFINE_Q8G64_L2_CORE_QKH_HPP
#define QS_HC_AFFINE_Q8G64_L2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcAffineQ8G64L2Core serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcAffineQ8G64L2Core serves HIDDEN == 2048");
static_assert(TNX_HC_N_DOWN == 256, "HcAffineQ8G64L2Core serves N_DOWN == 256");

namespace qs_hooks {

template <bool WithInj, int No>
struct HcAffineQ8L2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR int kNo = No;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_parts[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * (TNX_HC_N_DOWN + TNX_HC_COUNT)) + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadXn(
        QS_CONST_REF(Bindings) b,
        int row,
        int n
    ) {
        constexpr int K = TNX_HC_COUNT * TNX_HC_HIDDEN; // 8192
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_xn)[size_t(row) * size_t(K) + size_t(n)]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float sumPart(
        QS_CONST_REF(Bindings) b,
        int row,
        int idx
    ) {
        constexpr int KS = TNX_HC_COUNT;                 // 4
        constexpr int PR = TNX_HC_N_DOWN + TNX_HC_COUNT; // 260
        const device float* pp = reinterpret_cast<const device float*>(b.qs__op_parts)
            + size_t(row) * size_t(KS) * size_t(PR);
        return pp[idx] + pp[PR + idx] + pp[2 * PR + idx] + pp[3 * PR + idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float upDot8(
        QS_CONST_REF(Bindings) b,
        int nj,
        int gq,
        int e,
        float4 x0,
        float4 x1,
        float sum
    ) {
        constexpr int R = TNX_HC_N_DOWN;  // 256
        constexpr int GS = 64;
        constexpr int GROUPS_R = R / GS;  // 4
        const device uint8_t* w = reinterpret_cast<const device uint8_t*>(b.qs__op_up_w)
            + size_t(nj) * size_t(R) + size_t(e);
        const float sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_s)[size_t(nj) * size_t(GROUPS_R) + size_t(gq)]);
        const float bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_b)[size_t(nj) * size_t(GROUPS_R) + size_t(gq)]);
        float accum = 0.0f;
        accum += x0.x * float(w[0]);
        accum += x0.y * float(w[1]);
        accum += x0.z * float(w[2]);
        accum += x0.w * float(w[3]);
        accum += x1.x * float(w[4]);
        accum += x1.y * float(w[5]);
        accum += x1.z * float(w[6]);
        accum += x1.w * float(w[7]);
        return sc * accum + sum * bi;
    }
#endif
};

struct HcAffineQ8L2NoInjNo32Loader    { typedef HcAffineQ8L2Loader<false, 32>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L2NoInjNo64Loader    { typedef HcAffineQ8L2Loader<false, 64>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L2NoInjNo128Loader   { typedef HcAffineQ8L2Loader<false, 128> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L2WithInjNo32Loader  { typedef HcAffineQ8L2Loader<true,  32>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L2WithInjNo64Loader  { typedef HcAffineQ8L2Loader<true,  64>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8L2WithInjNo128Loader { typedef HcAffineQ8L2Loader<true,  128> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

template <bool WithInj>
struct HcAffineQ8L2Store {
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * (size_t)TNX_HC_HIDDEN + (size_t)ctx.col_idx] = qs_f32_to_bf16_rne(v);
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed(
        QS_CONST_REF(Bindings) b,
        int row,
        int h,
        bfloat val
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_mixed)[size_t(row) * size_t(TNX_HC_HIDDEN) + size_t(h)] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(
        QS_CONST_REF(Bindings) b,
        int row,
        int idx,
        bfloat val
    ) {
        if constexpr (WithInj) {
            reinterpret_cast<device bfloat*>(b.qs__op_inj)[size_t(row) * size_t(TNX_HC_COUNT) + size_t(idx)] = val;
        }
    }
#endif
};

struct HcAffineQ8L2NoInjStore   { typedef HcAffineQ8L2Store<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcAffineQ8L2WithInjStore { typedef HcAffineQ8L2Store<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_affine_q8_l2_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_affine_q8_l2_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcAffineQ8G64L2Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) acts,
        QS_SHARED_PTR(float) q
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_affine_q8_l2_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int HC = TNX_HC_COUNT;  // 4
        constexpr int H = TNX_HC_HIDDEN;  // 2048
        constexpr int R = TNX_HC_N_DOWN;  // 256
        constexpr int CH = 8;
        constexpr int NC = R / CH;        // 32
        constexpr int NCP = NC + 1;       // 33
        constexpr int TGS = 320;
        constexpr int JS = TGS / NC;      // 10
        constexpr int NO = Loader::kNo;   // 32, 64, or 128
        constexpr int HB = NO / HC;       // 8, 16, or 32
        static_assert(NO % 32 == 0 && TGS % NC == 0 && JS > 0, "up tile invariants");

        const uint t = QS_THREAD_IDX_FLAT();
        const uint tg_y = QS_BLOCK_IDX_Y();
        const int r = int(QS_BLOCK_IDX_Z());
        const int h0 = int(tg_y) * HB;
        const int s = int(t & 3u);
        const int h = h0 + int(t >> 2u);
        const int n = s * H + h;

        // Epilogue threads prefetch their normed element before the weight pass.
        const float xnv = (int(t) < NO) ? Loader::loadXn(b, r, n) : 0.0f;
        const float inv_hc = params.qs__op_inv_hc;

        if (int(t) < R) {
            const int i = int(t);
            const float v = Loader::sumPart(b, r, i) * inv_hc;
            acts[i] = bfloat(v / (1.0f + metal::exp(-v)));
        }

        const bool inj_thread = Loader::kWithInj && (tg_y == 0u) && (t < uint(HC));
        bfloat injv = bfloat(0.0f);
        if constexpr (Loader::kWithInj) {
            if (inj_thread) {
                const int i = R + int(t);
                const float v = Loader::sumPart(b, r, i) * inv_hc;
                injv = bfloat(2.0f / (1.0f + metal::exp(-v)));
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        {
            const int c = int(t) & (NC - 1);
            const int gq = c >> 3;
            const int e = c << 3;
            const float4 x0 = float4(float(acts[e + 0]), float(acts[e + 1]), float(acts[e + 2]), float(acts[e + 3]));
            const float4 x1 = float4(float(acts[e + 4]), float(acts[e + 5]), float(acts[e + 6]), float(acts[e + 7]));
            float sum = 0.0f;
            sum += x0.x;
            sum += x0.y;
            sum += x0.z;
            sum += x0.w;
            sum += x1.x;
            sum += x1.y;
            sum += x1.z;
            sum += x1.w;
            for (int j = int(t) / NC; j < NO; j += JS) {
                const int nj = (j / HB) * H + h0 + (j % HB);
                q[j * NCP + c] = Loader::upDot8(b, nj, gq, e, x0, x1, sum);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (int(t) >= NO) return;
        const threadgroup float* qp = q + (s * HB + int(t >> 2u)) * NCP;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int c = 0; c < NC; ++c) {
            acc += qp[c];
        }
        const float gate = 1.0f / (1.0f + metal::exp(-acc));
        float v = gate * xnv;
        v += metal::simd_shuffle_down(v, ushort(1));
        v += metal::simd_shuffle_down(v, ushort(2));
        if (s == 0) Store::storeMixed(b, r, h, bfloat(v / float(HC)));
        if constexpr (Loader::kWithInj) {
            if (inj_thread) Store::storeInj(b, r, int(t), injv);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_AFFINE_Q8G64_L2_CORE_QKH_HPP
