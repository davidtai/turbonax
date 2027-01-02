// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Affine Q8-G64 Hyper-Connection Prefill Norm + Inject Core
// (`HcAffineQ8G64PrefillNormCore`) and stateless KGDAG hooks.
//
// Fused prefill (any M >= 1) Launch 1 for 4-stream BF16 Hyper-Connections (`HC=4, H=2048, K=8192`):
//   1. Optional deferred residual write (`h_next = bf16(h_in + bf16(prev_out * prev_inj))`)
//   2. Per-stream RMSNorm (`xn = bf16(v * precise::rsqrt(ss/H + eps) * (norm_add + norm_w))`) with
//      stock's one rounding (`common/stock_rounding.qkh.hpp`)
//   3. Optional inline affine Q8-G64 branch-inject projection (`inj_raw = xn @ dequant(inject)^T`)
//      with fused `2 * sigtab[inj_raw]` epilogue — eliminating both the load-time BF16 inject copy
//      and a separate `2 * sigmoid` kernel launch.
//
// All thread-local intermediates live in explicit scalar registers (0 LLVM AIR stack allocas).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcAffinePrefillNormLoader<WithWrite, WithInj>`)
//   - `Binding::store_t` (`HcAffinePrefillNormStore<WithWrite, WithInj>`)
//
// Grid: `(M, 1, 1)` threadgroups, Threadgroup: `(512, 1, 1)` (16 simdgroups, 4 cols/thread).

#ifndef QS_HC_AFFINE_Q8G64_PREFILL_NORM_CORE_QKH_HPP
#define QS_HC_AFFINE_Q8G64_PREFILL_NORM_CORE_QKH_HPP

#include "common/stock_rounding.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN)
#error "TNX_HC_{COUNT,HIDDEN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcAffineQ8G64PrefillNormCore serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcAffineQ8G64PrefillNormCore serves HIDDEN == 2048");

namespace qs_hooks {

template <bool WithWrite, bool WithInj>
struct HcAffinePrefillNormLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(
            ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]
        );
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadStream4(
        QS_CONST_REF(Bindings) b,
        uint token,
        int h,
        uint tid
    ) {
        const size_t base = (size_t(token) * 4u + size_t(h)) * 2048u + size_t(tid) * 4u;
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_h_in);
        metal::vec<bfloat, 4> val = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xp + base);
        if constexpr (WithWrite) {
            const device bfloat* wo = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out);
            const device bfloat* wi = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            const metal::vec<bfloat, 4> o4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                wo + size_t(token) * 2048u + size_t(tid) * 4u
            );
            const float gate = float(wi[size_t(token) * 4u + size_t(h)]);
            const bfloat d0 = bfloat(float(o4.x) * gate);
            const bfloat d1 = bfloat(float(o4.y) * gate);
            const bfloat d2 = bfloat(float(o4.z) * gate);
            const bfloat d3 = bfloat(float(o4.w) * gate);
            val.x = bfloat(float(val.x) + float(d0));
            val.y = bfloat(float(val.y) + float(d1));
            val.z = bfloat(float(val.z) + float(d2));
            val.w = bfloat(float(val.w) + float(d3));
        }
        return val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadNormW4(
        QS_CONST_REF(Bindings) b,
        int h,
        uint tid
    ) {
        const device bfloat* wp = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(wp + size_t(h) * 2048u + size_t(tid) * 4u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void accumInject4(
        QS_CONST_REF(Bindings) b,
        int h,
        uint tid,
        float v0,
        float v1,
        float v2,
        float v3,
        thread float& ij0,
        thread float& ij1,
        thread float& ij2,
        thread float& ij3
    ) {
        if constexpr (WithInj) {
            const device uint32_t* iq = reinterpret_cast<const device uint32_t*>(b.qs__op_inject_w);
            const device bfloat* is = reinterpret_cast<const device bfloat*>(b.qs__op_inject_s);
            const device bfloat* ib = reinterpret_cast<const device bfloat*>(b.qs__op_inject_b);
            const size_t w_off = size_t(h) * 512u + size_t(tid);
            const size_t g_off = size_t(h) * 32u + size_t(tid >> 4);
            {
                const uint32_t qw = iq[0u * 2048u + w_off];
                const float sc = float(is[0u * 128u + g_off]);
                const float bi = float(ib[0u * 128u + g_off]);
                ij0 += v0 * float(bfloat(sc * float(qw & 0xffu) + bi));
                ij0 += v1 * float(bfloat(sc * float((qw >> 8) & 0xffu) + bi));
                ij0 += v2 * float(bfloat(sc * float((qw >> 16) & 0xffu) + bi));
                ij0 += v3 * float(bfloat(sc * float((qw >> 24) & 0xffu) + bi));
            }
            {
                const uint32_t qw = iq[1u * 2048u + w_off];
                const float sc = float(is[1u * 128u + g_off]);
                const float bi = float(ib[1u * 128u + g_off]);
                ij1 += v0 * float(bfloat(sc * float(qw & 0xffu) + bi));
                ij1 += v1 * float(bfloat(sc * float((qw >> 8) & 0xffu) + bi));
                ij1 += v2 * float(bfloat(sc * float((qw >> 16) & 0xffu) + bi));
                ij1 += v3 * float(bfloat(sc * float((qw >> 24) & 0xffu) + bi));
            }
            {
                const uint32_t qw = iq[2u * 2048u + w_off];
                const float sc = float(is[2u * 128u + g_off]);
                const float bi = float(ib[2u * 128u + g_off]);
                ij2 += v0 * float(bfloat(sc * float(qw & 0xffu) + bi));
                ij2 += v1 * float(bfloat(sc * float((qw >> 8) & 0xffu) + bi));
                ij2 += v2 * float(bfloat(sc * float((qw >> 16) & 0xffu) + bi));
                ij2 += v3 * float(bfloat(sc * float((qw >> 24) & 0xffu) + bi));
            }
            {
                const uint32_t qw = iq[3u * 2048u + w_off];
                const float sc = float(is[3u * 128u + g_off]);
                const float bi = float(ib[3u * 128u + g_off]);
                ij3 += v0 * float(bfloat(sc * float(qw & 0xffu) + bi));
                ij3 += v1 * float(bfloat(sc * float((qw >> 8) & 0xffu) + bi));
                ij3 += v2 * float(bfloat(sc * float((qw >> 16) & 0xffu) + bi));
                ij3 += v3 * float(bfloat(sc * float((qw >> 24) & 0xffu) + bi));
            }
        } else {
            (void)b;
            (void)h;
            (void)tid;
            (void)v0;
            (void)v1;
            (void)v2;
            (void)v3;
            (void)ij0;
            (void)ij1;
            (void)ij2;
            (void)ij3;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat lookupSigmoid(QS_CONST_REF(Bindings) b, bfloat raw) {
        if constexpr (WithInj) {
            const device bfloat* sigtab = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
            return sigtab[as_type<ushort>(raw)];
        } else {
            (void)b;
            (void)raw;
            return bfloat(0.0f);
        }
    }
#endif
};

template <bool WithWrite, bool WithInj>
struct HcAffinePrefillNormStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_xn[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx] =
            qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStream4(
        QS_CONST_REF(Bindings) b,
        uint token,
        int h,
        uint tid,
        metal::vec<bfloat, 4> val
    ) {
        if constexpr (WithWrite) {
            const size_t base = (size_t(token) * 4u + size_t(h)) * 2048u + size_t(tid) * 4u;
            device bfloat* ho = reinterpret_cast<device bfloat*>(b.qs__op_h_next);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(ho + base) = val;
        } else {
            (void)b;
            (void)token;
            (void)h;
            (void)tid;
            (void)val;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeNormed4(
        QS_CONST_REF(Bindings) b,
        uint token,
        int h,
        uint tid,
        metal::vec<bfloat, 4> val
    ) {
        const size_t base = (size_t(token) * 4u + size_t(h)) * 2048u + size_t(tid) * 4u;
        device bfloat* xn = reinterpret_cast<device bfloat*>(b.qs__op_xn);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(xn + base) = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(
        QS_CONST_REF(Bindings) b,
        uint token,
        uint j,
        bfloat val
    ) {
        if constexpr (WithInj) {
            device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            out[size_t(token) * 4u + size_t(j)] = val;
        } else {
            (void)b;
            (void)token;
            (void)j;
            (void)val;
        }
    }
#endif
};

struct HcAffinePrefillNormNoWriteNoInjLoader  { typedef HcAffinePrefillNormLoader<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffinePrefillNormNoWriteWithInjLoader { typedef HcAffinePrefillNormLoader<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffinePrefillNormWriteNoInjLoader    { typedef HcAffinePrefillNormLoader<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffinePrefillNormWriteWithInjLoader  { typedef HcAffinePrefillNormLoader<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcAffinePrefillNormNoWriteNoInjStore   { typedef HcAffinePrefillNormStore<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); } };
struct HcAffinePrefillNormNoWriteWithInjStore { typedef HcAffinePrefillNormStore<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); } };
struct HcAffinePrefillNormWriteNoInjStore     { typedef HcAffinePrefillNormStore<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); } };
struct HcAffinePrefillNormWriteWithInjStore   { typedef HcAffinePrefillNormStore<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_affine_pf_norm_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_affine_pf_norm_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcAffineQ8G64PrefillNormCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(float) partial,
        QS_SHARED_PTR(float) ipart
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_affine_pf_norm_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int HC = TNX_HC_COUNT;  // 4
        constexpr int H = TNX_HC_HIDDEN;  // 2048
        constexpr uint NSG = 16u;         // 512 / 32

        const uint token = QS_BLOCK_IDX_X();
        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();

        float ij0 = 0.0f;
        float ij1 = 0.0f;
        float ij2 = 0.0f;
        float ij3 = 0.0f;

        #pragma clang loop unroll(disable)
        for (int h = 0; h < HC; ++h) {
            const metal::vec<bfloat, 4> sv = Loader::loadStream4(b, token, h, tid);
            Store::storeStream4(b, token, h, tid, sv);

            const float x0 = float(sv.x);
            const float x1 = float(sv.y);
            const float x2 = float(sv.z);
            const float x3 = float(sv.w);
            float acc = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            acc = metal::simd_sum(acc);
            if (lane == 0u) partial[sg] = acc;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg == 0u) {
                const float pv = (lane < NSG) ? partial[lane] : 0.0f;
                const float tot = metal::simd_sum(pv);
                if (lane == 0u) {
                    partial[NSG] = metal::precise::rsqrt(tot / float(H) + params.qs__op_eps);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const float inv = partial[NSG];
            const metal::vec<bfloat, 4> w4 = Loader::loadNormW4(b, h, tid);
            const float add = params.qs__op_norm_add;
            const bfloat n0 = ::qs_hooks::QsStockRounding::norm(x0, inv, w4.x, add);
            const bfloat n1 = ::qs_hooks::QsStockRounding::norm(x1, inv, w4.y, add);
            const bfloat n2 = ::qs_hooks::QsStockRounding::norm(x2, inv, w4.z, add);
            const bfloat n3 = ::qs_hooks::QsStockRounding::norm(x3, inv, w4.w, add);
            Store::storeNormed4(b, token, h, tid, metal::vec<bfloat, 4>(n0, n1, n2, n3));

            Loader::accumInject4(b, h, tid, float(n0), float(n1), float(n2), float(n3), ij0, ij1, ij2, ij3);
        }

        if constexpr (Loader::kWithInj) {
            const float s0 = metal::simd_sum(ij0);
            const float s1 = metal::simd_sum(ij1);
            const float s2 = metal::simd_sum(ij2);
            const float s3 = metal::simd_sum(ij3);
            if (lane == 0u) {
                ipart[sg * 4u + 0u] = s0;
                ipart[sg * 4u + 1u] = s1;
                ipart[sg * 4u + 2u] = s2;
                ipart[sg * 4u + 3u] = s3;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg == 0u) {
                const float r0 = metal::simd_sum(lane < NSG ? ipart[lane * 4u + 0u] : 0.0f);
                const float r1 = metal::simd_sum(lane < NSG ? ipart[lane * 4u + 1u] : 0.0f);
                const float r2 = metal::simd_sum(lane < NSG ? ipart[lane * 4u + 2u] : 0.0f);
                const float r3 = metal::simd_sum(lane < NSG ? ipart[lane * 4u + 3u] : 0.0f);
                if (lane == 0u) {
                    const bfloat two = bfloat(2.0f);
                    Store::storeInj(b, token, 0u, Loader::lookupSigmoid(b, bfloat(r0)) * two);
                    Store::storeInj(b, token, 1u, Loader::lookupSigmoid(b, bfloat(r1)) * two);
                    Store::storeInj(b, token, 2u, Loader::lookupSigmoid(b, bfloat(r2)) * two);
                    Store::storeInj(b, token, 3u, Loader::lookupSigmoid(b, bfloat(r3)) * two);
                }
            }
        } else {
            (void)ipart;
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_AFFINE_Q8G64_PREFILL_NORM_CORE_QKH_HPP
