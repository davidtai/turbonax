// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX 32-Column Narrow BF16 GEMM Core (`groups/gemm_gather/`).
// Bit-identical KGDAG port of `src/narrow/gemm_n32.metal` (`turbonax.narrow.gemmN32`):
//   y[L, 32] (bf16 | f16 | f32) = x[L, K] (bf16) . w[32, K]^T (bf16), K % 256 == 0, any L >= 1.
//
// Schedule:
//   - Grid: (1, ceil(L / 16), 1), Threadgroup: (256, 1, 1) = 8 simdgroups.
//   - Each simdgroup accumulates an eighth of K (`KQ = K / 8`, multiple of 32) using 16-byte
//     `vec<bfloat, 8>` loads feeding two 16-deep NAX matmul2d steps (`ca` first 4, `cb` last 4).
//   - Threadgroup reduction buffer `part[8][16][32]` (16,384 B) followed by exact binary-tree
//     reduction `((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))`, rounded once by `Store`.

#ifndef QS_NARROW_GEMM_N32_CORE_QKH_HPP
#define QS_NARROW_GEMM_N32_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant int tnx_fc_narrow_kd [[function_constant(0)]];
#endif

namespace qs_hooks {

struct NarrowGemmN32Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_x[0]) + float(ctx.qs__op_w[0]);
    }
};

template <typename OutT>
struct NarrowGemmN32StoreImpl {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pair(
        QS_CONST_REF(Bindings) b,
        size_t row,
        int h0,
        float v0,
        float v1
    ) {
        device OutT* y_p = reinterpret_cast<device OutT*>(b.qs__op_y);
        metal::vec<OutT, 2> o;
        o[0] = OutT(v0);
        o[1] = OutT(v1);
        *reinterpret_cast<device metal::vec<OutT, 2>*>(y_p + row * 32u + size_t(h0)) = o;
    }
#endif
};

struct NarrowGemmN32Bf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef NarrowGemmN32StoreImpl<bfloat> Impl;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = qs_f32_to_bf16_rne(v);
        return qs_f32_to_bf16_rne(v);
    }
};

struct NarrowGemmN32F16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef NarrowGemmN32StoreImpl<half> Impl;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        out.bits = as_type<ushort>(half(v));
#else
        (void)v;
        out.bits = 0u;
#endif
        ctx.qs__op_y[0] = out;
        return out;
    }
};

struct NarrowGemmN32F32Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef NarrowGemmN32StoreImpl<float> Impl;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct NarrowGemmN32Core {
    QS_STATIC_CONSTEXPR qs_u32 kN = 32u;
    QS_STATIC_CONSTEXPR qs_u32 kNsg = 8u;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 8u * 16u * 32u * 4u; // 16,384 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return kSmemBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t::Impl Store;

        const int L = int(p.qs__op_l_rows);
        const int KD = tnx_fc_narrow_kd;
        const int KQ = KD >> 3;
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int r0 = int(QS_BLOCK_IDX_Y()) * 16;
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        threadgroup float* part = reinterpret_cast<threadgroup float*>(smem_raw);
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const device bfloat* w = reinterpret_cast<const device bfloat*>(b.qs__op_w);

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto bb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ca = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,
            metal::remove_addrspace_t<decltype(bb)>,
            float
        >();
        auto cb = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,
            metal::remove_addrspace_t<decltype(bb)>,
            float
        >();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) {
            ca[e] = 0.0f;
            cb[e] = 0.0f;
        }

        const int k0 = int(sg) * KQ + 2 * int(fn);
        const device bfloat* xr0 = x + size_t(metal::min(r0 + int(fm), L - 1)) * size_t(KD) + size_t(k0);
        const device bfloat* xr1 = x + size_t(metal::min(r0 + int(fm) + 8, L - 1)) * size_t(KD) + size_t(k0);
        const device bfloat* wr00 = w + uint(int(fm)) * uint(KD) + uint(k0);
        const device bfloat* wr01 = w + uint(int(fm) + 8) * uint(KD) + uint(k0);
        const device bfloat* wr10 = w + uint(16 + int(fm)) * uint(KD) + uint(k0);
        const device bfloat* wr11 = w + uint(24 + int(fm)) * uint(KD) + uint(k0);

        #pragma clang loop unroll_count(2)
        for (int kk = 0; kk < KQ; kk += 32) {
            const metal::vec<bfloat, 8> wv00 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(wr00 + kk);
            const metal::vec<bfloat, 8> wv01 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(wr01 + kk);
            const metal::vec<bfloat, 8> wv10 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(wr10 + kk);
            const metal::vec<bfloat, 8> wv11 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(wr11 + kk);
            const metal::vec<bfloat, 8> xv0 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(xr0 + kk);
            const metal::vec<bfloat, 8> xv1 = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(xr1 + kk);

            // Step A: first 4 values of each 8-element vector
            for (short j = 0; j < 4; ++j) {
                bb[j] = wv00[j];
                bb[4 + j] = wv01[j];
                bb[8 + j] = wv10[j];
                bb[12 + j] = wv11[j];
            }
            for (short j = 0; j < 4; ++j) {
                a[j] = xv0[j];
                a[4 + j] = xv1[j];
            }
            op.run(a, bb, ca);

            // Step B: last 4 values of each 8-element vector
            for (short j = 0; j < 4; ++j) {
                bb[j] = wv00[4 + j];
                bb[4 + j] = wv01[4 + j];
                bb[8 + j] = wv10[4 + j];
                bb[12 + j] = wv11[4 + j];
            }
            for (short j = 0; j < 4; ++j) {
                a[j] = xv0[4 + j];
                a[4 + j] = xv1[4 + j];
            }
            op.run(a, bb, cb);
        }

        // Write this simdgroup's eighth partial (A + B) to threadgroup memory [sg][16][32].
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) {
            const short tn = e >> 3;
            const short i = (e >> 2) & 1;
            const short j = e & 3;
            part[sg * 512u + uint(fm + 8 * i) * 32u + uint(16 * tn + fn + j)] = ca[e] + cb[e];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // 256 threads, 2 outputs each: thread t owns row t / 16, columns 2 * (t % 16) and +1.
        const uint t = sg * 32u + lane;
        const int rr = int(t >> 4);
        const int row = r0 + rr;
        if (row < L) {
            const int h0 = 2 * int(t & 15u);
            const uint base0 = uint(rr) * 32u + uint(h0);
            const uint base1 = base0 + 1u;
            const float v0 =
                ((part[0u * 512u + base0] + part[1u * 512u + base0]) +
                 (part[2u * 512u + base0] + part[3u * 512u + base0])) +
                ((part[4u * 512u + base0] + part[5u * 512u + base0]) +
                 (part[6u * 512u + base0] + part[7u * 512u + base0]));
            const float v1 =
                ((part[0u * 512u + base1] + part[1u * 512u + base1]) +
                 (part[2u * 512u + base1] + part[3u * 512u + base1])) +
                ((part[4u * 512u + base1] + part[5u * 512u + base1]) +
                 (part[6u * 512u + base1] + part[7u * 512u + base1]));
            Store::store_pair(b, size_t(row), h0, v0, v1);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NARROW_GEMM_N32_CORE_QKH_HPP
