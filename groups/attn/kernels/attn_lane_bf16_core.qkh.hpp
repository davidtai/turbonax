// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX BF16 Split-KV Lane Attention KGDAG cores (`D=256`, `CK=512`, `TK=64`).
// Adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT)
// via `src/attention/lane_attn_{partial,tail,merge}.metal`. See NOTICE.
// Static threadgroup SRAM: PARTIAL = 0 B; TAIL = myP[16*64] (2 KiB) + KV[32*256] (16 KiB) = 18 KiB; MERGE = 0 B.
// Hoists `qT` and `S`/`Pc` cooperative tensors outside the key loop: zero mixed device/threadgroup `matmul2d`
// operands and zero loop-local scratch cooperative tensors.
// Assembled after `qs_kernel.h`, `attn_tiles.qkh.hpp`, and `attn_score_hooks.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_LANE_BF16_CORE_QKH_HPP
#define TNX_ATTN_LANE_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant int tnx_fc_lane_gqa  [[function_constant(0)]];
constant int tnx_fc_lane_maxd [[function_constant(1)]];
#endif

#include "common/split_attn_nonfinite.qkh.hpp"

namespace qs_hooks {

struct AttnLanePartialLoaderD256 {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;
    QS_STATIC_CONSTEXPR int kTK = 64;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* k_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v);
    }
#endif
};

struct AttnLaneTailLoaderD256 {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;
    QS_STATIC_CONSTEXPR int kTK = 64;
    QS_STATIC_CONSTEXPR int kKStageRows = 32;
    QS_STATIC_CONSTEXPR int kVStageRows = 64;
    QS_STATIC_CONSTEXPR int kTSG = 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* k_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* paths_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_paths);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* depths_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_depths);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* poa_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_poa);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pma_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pma);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pla_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pla);
    }
#endif
};

struct AttnLanePartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* po_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_po);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pm);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pl_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pl);
    }
#endif
};

struct AttnLaneMergeD256Loader {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_poa[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* poa_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_poa);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pma_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pma);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pla_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pla);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pob_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pob);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pmb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pmb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* plb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_plb);
    }
#endif
};

struct AttnLaneMergeBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Lane BF16 prefix partial core (`0 B` SMEM, `.minimal_u16` profile).
/// Grid: `(hkv, ca, ceilDiv(sga, sg))`, TG: `(sg * 32, 1, 1)`.
struct AttnLanePartialBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_U16_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int CK = Loader::kCK;
        constexpr int TK = Loader::kTK;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort sg = ushort(QS_HW_WARP_ID());
        const uint3 tgid = qs_tgid3;

        const int tile = int(tgid.z) * p.qs__op_sg + int(sg);
        if (tile >= p.qs__op_sga) return;
        const uint hk = tgid.x;
        const uint c = tgid.y;
        const int rp = 16 * p.qs__op_sga;

        const int64_t k_sh = TileOps::unpack_i64(p.qs__op_k_sh_lo, p.qs__op_k_sh_hi);
        const int64_t k_ss = TileOps::unpack_i64(p.qs__op_k_ss_lo, p.qs__op_k_ss_hi);
        const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);
        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = tile * 16 + fm;
        const int r1 = r0 + 8;
        const int n0 = (r0 < p.qs__op_gqa * p.qs__op_nq) ? p.qs__op_L : 0;
        const int n1 = (r1 < p.qs__op_gqa * p.qs__op_nq) ? p.qs__op_L : 0;

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            const_cast<device bfloat*>(Loader::q_ptr(b)) + int64_t(hk) * p.qs__op_gqa * p.qs__op_nq * D,
            dextents<int32_t, 2>(D, p.qs__op_gqa * p.qs__op_nq));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            const_cast<device bfloat*>(Loader::k_ptr(b)) + int64_t(hk) * k_sh,
            dextents<int32_t, 2>(D, p.qs__op_L),
            array<int32_t, 2>({1, int32_t(k_ss)}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            const_cast<device bfloat*>(Loader::v_ptr(b)) + int64_t(hk) * v_sh,
            dextents<int32_t, 2>(D, p.qs__op_L),
            array<int32_t, 2>({1, int32_t(v_ss)}));

        using p_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
        constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;

        auto aQ = tQ.slice(0, tile * 16);
        auto bK0 = tK.slice(0, 0);
        auto bV0 = tV.slice(0, 0);
        auto S = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK0), float>();
        auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>();
        auto Olo = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 64; ++i) {
            Olo[i] = 0.0f;
            Ohi[i] = 0.0f;
        }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int kbeg = int(c) * CK;
        const int kend = min(kbeg + CK, p.qs__op_L);
        for (int kt = kbeg; kt < kend; kt += TK) {
            auto bK = tK.slice(0, kt);
            opS.run(aQ, bK, S);

            float x0 = -INFINITY, x1 = -INFINITY;
            #pragma clang loop unroll(full)
            for (int i = 0; i < TK / 2; ++i) {
                const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                const float si = (key < ((i & 4) ? n1 : n0)) ? (S[i] * p.qs__op_scale) : -INFINITY;
                if (i & 4) x1 = max(x1, si);
                else x0 = max(x0, si);
            }
            x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
            x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

            const float nm0 = max(m0, x0), nm1 = max(m1, x1);
            const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
            const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

            float y0 = 0.0f, y1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int blk = 0; blk < TK / 16; ++blk) {
                const int base_i = blk * 8;
                const int base_key = kt + blk * 16 + fn;
                const float s0 = (base_key + 0 < n0) ? (S[base_i + 0] * p.qs__op_scale) : -INFINITY;
                const float s1 = (base_key + 1 < n0) ? (S[base_i + 1] * p.qs__op_scale) : -INFINITY;
                const float s2 = (base_key + 2 < n0) ? (S[base_i + 2] * p.qs__op_scale) : -INFINITY;
                const float s3 = (base_key + 3 < n0) ? (S[base_i + 3] * p.qs__op_scale) : -INFINITY;
                const float s4 = (base_key + 0 < n1) ? (S[base_i + 4] * p.qs__op_scale) : -INFINITY;
                const float s5 = (base_key + 1 < n1) ? (S[base_i + 5] * p.qs__op_scale) : -INFINITY;
                const float s6 = (base_key + 2 < n1) ? (S[base_i + 6] * p.qs__op_scale) : -INFINITY;
                const float s7 = (base_key + 3 < n1) ? (S[base_i + 7] * p.qs__op_scale) : -INFINITY;

                const float p0 = (s0 == -INFINITY) ? 0.0f : fast::exp(s0 - nm0);
                const float p1 = (s1 == -INFINITY) ? 0.0f : fast::exp(s1 - nm0);
                const float p2 = (s2 == -INFINITY) ? 0.0f : fast::exp(s2 - nm0);
                const float p3 = (s3 == -INFINITY) ? 0.0f : fast::exp(s3 - nm0);
                const float p4 = (s4 == -INFINITY) ? 0.0f : fast::exp(s4 - nm1);
                const float p5 = (s5 == -INFINITY) ? 0.0f : fast::exp(s5 - nm1);
                const float p6 = (s6 == -INFINITY) ? 0.0f : fast::exp(s6 - nm1);
                const float p7 = (s7 == -INFINITY) ? 0.0f : fast::exp(s7 - nm1);

                y0 += (p0 + p1) + (p2 + p3);
                y1 += (p4 + p5) + (p6 + p7);
                Pin[base_i + 0] = half(p0);
                Pin[base_i + 1] = half(p1);
                Pin[base_i + 2] = half(p2);
                Pin[base_i + 3] = half(p3);
                Pin[base_i + 4] = half(p4);
                Pin[base_i + 5] = half(p5);
                Pin[base_i + 6] = half(p6);
                Pin[base_i + 7] = half(p7);
            }
            y0 += simd_shuffle_xor(y0, ushort(1));
            y0 += simd_shuffle_xor(y0, ushort(8));
            y1 += simd_shuffle_xor(y1, ushort(1));
            y1 += simd_shuffle_xor(y1, ushort(8));

            l0 = l0 * f0 + y0;
            m0 = nm0;
            l1 = l1 * f1 + y1;
            m1 = nm1;

            #pragma clang loop unroll(full)
            for (int i = 0; i < 64; ++i) {
                const float f = (i & 4) ? f1 : f0;
                Olo[i] *= f;
                Ohi[i] *= f;
            }

            auto bVlo = tV.slice(0, kt);
            auto bVhi = tV.slice(128, kt);
            opO.run(Pin, bVlo, Olo);
            opO.run(Pin, bVhi, Ohi);
        }

        device float* PO = Store::po_ptr(b);
        device float* PM = Store::pm_ptr(b);
        device float* PL = Store::pl_ptr(b);

        const int64_t base = (int64_t(hk) * p.qs__op_nch + int64_t(c)) * rp;
        #pragma clang loop unroll(full)
        for (int q = 0; q < 16; ++q) {
            device float* dst = PO + (base + tile * 16 + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            const device bfloat* q_hk = Loader::q_ptr(b) + int64_t(hk) * p.qs__op_gqa * p.qs__op_nq * D;
            const bool vis0 = (kbeg < kend) && (kbeg < n0);
            const bool vis1 = (kbeg < kend) && (kbeg < n1);
            const ::qs_hooks::QsSplitAttnRule::MlPair ml0 = ::qs_hooks::QsSplitAttnRule::canonical_ml_qrow(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(m0, l0), vis0, vis0 ? (q_hk + int64_t(r0) * D) : q_hk, D);
            const ::qs_hooks::QsSplitAttnRule::MlPair ml1 = ::qs_hooks::QsSplitAttnRule::canonical_ml_qrow(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(m1, l1), vis1, vis1 ? (q_hk + int64_t(r1) * D) : q_hk, D);
            PM[base + r0] = ml0.m;
            PL[base + r0] = ml0.l;
            PM[base + r1] = ml1.m;
            PL[base + r1] = ml1.l;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Lane BF16 verify-tree tail core (`18,432 B` SMEM matching v1 32-row K / 64-row V staging).
/// `Binding::in_t` = `QsChain<AttnNaxTilePrologue, AttnLaneTailLoaderD256, AttnTreePathResolverHook>`.
/// Grid: `(hkv, ncb, w)`, TG: `(128, 1, 1)`.
struct AttnLaneTailBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::in_t::epilogue_t PathResolver;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int CK = Loader::kCK;
        constexpr int TK = Loader::kTK;
        constexpr int K_STAGE_ROWS = Loader::kKStageRows;
        constexpr int V_STAGE_ROWS = Loader::kVStageRows;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort tsg = ushort(QS_HW_WARP_ID());
        const uint tid = qs_tflat;
        const uint3 tgid = qs_tgid3;

        const uint hk = tgid.x;
        const uint cb = tgid.y;
        const uint node = tgid.z;

        const int gqa_val = tnx_fc_lane_gqa;
        const int maxd_val = tnx_fc_lane_maxd;
        constexpr int tsg_val = Loader::kTSG;
        static_assert(tsg_val == 4, "AttnLaneTailBf16Core staging loops assume 4 simdgroups (128 threads)");

        const device int* paths = Loader::paths_ptr(b);
        const device int* depths = Loader::depths_ptr(b);
        const int depth = clamp(depths[node], 0, maxd_val - 1);
        const int nmax = p.qs__op_P + depth + 1;

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = fm;
        const int r1 = fm + 8;
        const int n0 = (r0 < gqa_val) ? nmax : 0;
        const int n1 = (r1 < gqa_val) ? nmax : 0;

        threadgroup half* myP = reinterpret_cast<threadgroup half*>(smem_raw);
        threadgroup bfloat* KV = reinterpret_cast<threadgroup bfloat*>(smem_raw + 2048u);

        const int64_t k_sh = TileOps::unpack_i64(p.qs__op_k_sh_lo, p.qs__op_k_sh_hi);
        const int64_t k_ss = TileOps::unpack_i64(p.qs__op_k_ss_lo, p.qs__op_k_ss_hi);
        const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);
        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);

        const device bfloat* kbase = Loader::k_ptr(b) + int64_t(hk) * k_sh;
        const device bfloat* vbase = Loader::v_ptr(b) + int64_t(hk) * v_sh;

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            const_cast<device bfloat*>(Loader::q_ptr(b)) + (int64_t(hk) * gqa_val * p.qs__op_W + int64_t(node)) * D,
            dextents<int32_t, 2>(D, gqa_val),
            array<int32_t, 2>({1, int32_t(p.qs__op_W * D)}));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK32(
            KV, dextents<int32_t, 2>(D, K_STAGE_ROWS));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVh(
            KV, dextents<int32_t, 2>(128, V_STAGE_ROWS));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(
            myP, dextents<int32_t, 2>(TK, 16));

        constexpr auto dS = matmul2d_descriptor(16, K_STAGE_ROWS, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, V_STAGE_ROWS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;

        auto Olo = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
        for (int i = 0; i < 64; ++i) {
            Olo[i] = 0.0f;
            Ohi[i] = 0.0f;
        }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int c0 = p.qs__op_PT / CK;
        const int c = c0 + int(cb);
        const int kbeg = max(c * CK, p.qs__op_PT);
        const int kend = min((c + 1) * CK, nmax);

        if (tsg == 0 && cb == 0 && p.qs__op_PT > c0 * CK) {
            const device float* POA = Loader::poa_ptr(b);
            const device float* PMA = Loader::pma_ptr(b);
            const device float* PLA = Loader::pla_ptr(b);
            const int64_t baseA = (int64_t(hk) * p.qs__op_ca + c0) * p.qs__op_rpa + int64_t(node);
            for (int q = 0; q < 16; ++q) {
                const int row = fm + (q & 1) * 8;
                if (row >= gqa_val) continue;
                const device float* src = POA + (baseA + row * p.qs__op_W) * D + (q >> 1) * 16 + fn;
                for (int j = 0; j < 4; ++j) {
                    Olo[4 * q + j] = src[j];
                    Ohi[4 * q + j] = src[128 + j];
                }
            }
            if (r0 < gqa_val) { m0 = PMA[baseA + r0 * p.qs__op_W]; l0 = PLA[baseA + r0 * p.qs__op_W]; }
            if (r1 < gqa_val) { m1 = PMA[baseA + r1 * p.qs__op_W]; l1 = PLA[baseA + r1 * p.qs__op_W]; }
        }

        const uint stride_threads = uint(32 * tsg_val);
        for (int kt = kbeg; kt < kend; kt += TK) {
            static_assert(TK / K_STAGE_ROWS == 2, "AttnLaneTailBf16Core assumes TK=64, K_STAGE_ROWS=32");
            static_assert(V_STAGE_ROWS == TK, "AttnLaneTailBf16Core assumes V_STAGE_ROWS=TK=64");
            float4 sr0a = float4(0.0f), sr0b = float4(0.0f);
            float4 sr1a = float4(0.0f), sr1b = float4(0.0f);
            float4 sr2a = float4(0.0f), sr2b = float4(0.0f);
            float4 sr3a = float4(0.0f), sr3b = float4(0.0f);
            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < uint(K_STAGE_ROWS * (D / 8)); e += stride_threads) {
                    const int row = int(e) / (D / 8);
                    const int col = (int(e) % (D / 8)) * 8;
                    const int logical_k = kt + h * K_STAGE_ROWS + row;
                    const int phys = PathResolver::resolve(logical_k, p.qs__op_P, nmax, node, maxd_val, paths);
                    ((threadgroup vec<bfloat, 8>*)KV)[e] =
                        (phys >= 0) ? *(const device vec<bfloat, 8>*)(kbase + int64_t(phys) * k_ss + col) : vec<bfloat, 8>(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tsg == 0) {
                    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK32), float>();
                    opS.run(tQ, tK32, S);
                    const float4 va0 = float4(S[0], S[1], S[2], S[3]);
                    const float4 vb0 = float4(S[4], S[5], S[6], S[7]);
                    const float4 va1 = float4(S[8], S[9], S[10], S[11]);
                    const float4 vb1 = float4(S[12], S[13], S[14], S[15]);
                    if (h == 0) { sr0a = va0; sr0b = vb0; sr1a = va1; sr1b = vb1; }
                    else { sr2a = va0; sr2b = vb0; sr3a = va1; sr3b = vb1; }
                }
            }

            if (tsg == 0) {
                auto mask4 = [&](int base_key, int lim, float4 v) __attribute__((always_inline)) -> float4 {
                    return float4(
                        (base_key + 0 < lim) ? (v.x * p.qs__op_scale) : -INFINITY,
                        (base_key + 1 < lim) ? (v.y * p.qs__op_scale) : -INFINITY,
                        (base_key + 2 < lim) ? (v.z * p.qs__op_scale) : -INFINITY,
                        (base_key + 3 < lim) ? (v.w * p.qs__op_scale) : -INFINITY);
                };
                const float4 s0a = mask4(kt +  0 + fn, n0, sr0a), s0b = mask4(kt +  0 + fn, n1, sr0b);
                const float4 s1a = mask4(kt + 16 + fn, n0, sr1a), s1b = mask4(kt + 16 + fn, n1, sr1b);
                const float4 s2a = mask4(kt + 32 + fn, n0, sr2a), s2b = mask4(kt + 32 + fn, n1, sr2b);
                const float4 s3a = mask4(kt + 48 + fn, n0, sr3a), s3b = mask4(kt + 48 + fn, n1, sr3b);

                auto max4 = [](float acc, float4 v) __attribute__((always_inline)) -> float {
                    acc = max(acc, v.x);
                    acc = max(acc, v.y);
                    acc = max(acc, v.z);
                    acc = max(acc, v.w);
                    return acc;
                };
                float x0 = max4(max4(max4(max4(-INFINITY, s0a), s1a), s2a), s3a);
                float x1 = max4(max4(max4(max4(-INFINITY, s0b), s1b), s2b), s3b);
                x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
                x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

                const float nm0 = max(m0, x0), nm1 = max(m1, x1);
                const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
                const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

                auto exp4 = [](float4 sv, float nm) __attribute__((always_inline)) -> float4 {
                    return float4(
                        (sv.x == -INFINITY) ? 0.0f : fast::exp(sv.x - nm),
                        (sv.y == -INFINITY) ? 0.0f : fast::exp(sv.y - nm),
                        (sv.z == -INFINITY) ? 0.0f : fast::exp(sv.z - nm),
                        (sv.w == -INFINITY) ? 0.0f : fast::exp(sv.w - nm));
                };

                float y0 = 0.0f, y1 = 0.0f;
                #pragma clang loop unroll(disable)
                for (int f = 0; f < 4; ++f) {
                    const float4 sa = (f == 0) ? s0a : ((f == 1) ? s1a : ((f == 2) ? s2a : s3a));
                    const float4 sb = (f == 0) ? s0b : ((f == 1) ? s1b : ((f == 2) ? s2b : s3b));
                    const float4 pa = exp4(sa, nm0);
                    const float4 pb = exp4(sb, nm1);
                    y0 += (pa.x + pa.y) + (pa.z + pa.w);
                    y1 += (pb.x + pb.y) + (pb.z + pb.w);
                    *(threadgroup vec<half, 4>*)(myP + fm * TK + f * 16 + fn) = vec<half, 4>(half(pa.x), half(pa.y), half(pa.z), half(pa.w));
                    *(threadgroup vec<half, 4>*)(myP + (fm + 8) * TK + f * 16 + fn) = vec<half, 4>(half(pb.x), half(pb.y), half(pb.z), half(pb.w));
                }
                y0 += simd_shuffle_xor(y0, ushort(1));
                y0 += simd_shuffle_xor(y0, ushort(8));
                y1 += simd_shuffle_xor(y1, ushort(1));
                y1 += simd_shuffle_xor(y1, ushort(8));

                l0 = l0 * f0 + y0;
                m0 = nm0;
                l1 = l1 * f1 + y1;
                m1 = nm1;

                for (int i = 0; i < 64; ++i) {
                    const float f = (i & 4) ? f1 : f0;
                    Olo[i] *= f;
                    Ohi[i] *= f;
                }
            }

            #pragma clang loop unroll(disable)
            for (int hv = 0; hv < 2; ++hv) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < uint(V_STAGE_ROWS * 16); e += stride_threads) {
                    const int row = int(e) / 16;
                    const int col = hv * 128 + (int(e) % 16) * 8;
                    const int logical_k = kt + row;
                    const int phys = PathResolver::resolve(logical_k, p.qs__op_P, nmax, node, maxd_val, paths);
                    ((threadgroup vec<bfloat, 8>*)KV)[e] =
                        (phys >= 0) ? *(const device vec<bfloat, 8>*)(vbase + int64_t(phys) * v_ss + col) : vec<bfloat, 8>(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tsg == 0) {
                    if (hv == 0) opO.run(tP, tVh, Olo);
                    else opO.run(tP, tVh, Ohi);
                }
            }
        }

        if (tsg != 0) return;
        device float* PO = Store::po_ptr(b);
        device float* PM = Store::pm_ptr(b);
        device float* PL = Store::pl_ptr(b);

        const int64_t base = ((int64_t(hk) * p.qs__op_ncb + int64_t(cb)) * p.qs__op_W + int64_t(node)) * 16;
        for (int q = 0; q < 16; ++q) {
            device float* dst = PO + (base + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            const device bfloat* q_node = Loader::q_ptr(b) + (int64_t(hk) * gqa_val * p.qs__op_W + int64_t(node)) * D;
            const int64_t q_row_stride = int64_t(p.qs__op_W) * D;
            const bool vis0 = (kbeg < kend) && (kbeg < n0);
            const bool vis1 = (kbeg < kend) && (kbeg < n1);
            const ::qs_hooks::QsSplitAttnRule::MlPair ml0 = ::qs_hooks::QsSplitAttnRule::canonical_ml_qrow(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(m0, l0), vis0, vis0 ? (q_node + int64_t(r0) * q_row_stride) : q_node, D);
            const ::qs_hooks::QsSplitAttnRule::MlPair ml1 = ::qs_hooks::QsSplitAttnRule::canonical_ml_qrow(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(m1, l1), vis1, vis1 ? (q_node + int64_t(r1) * q_row_stride) : q_node, D);
            PM[base + r0] = ml0.m;
            PL[base + r0] = ml0.l;
            PM[base + r1] = ml1.m;
            PL[base + r1] = ml1.l;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

/// Two-tier online-softmax merge for `AttnLanePartial` + `AttnLaneTail` (`0 B` SMEM).
/// Matches `src/attention/lane_attn_merge.metal` bit-for-bit on finite active rows; finalizes via
/// `QsSplitAttnRule::finish` (`0.0f` when all chunks are empty vs v1's `0/0 = NaN`, `NaN` when poisoned).
/// Grid: `(hkv, gqa * w, 1)`, TG: `(32, 1, 1)`.
struct AttnLaneMergeBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr int D = Loader::kD;
        constexpr int DP = D / 32;

        const uint lane = QS_HW_LANE_ID();
        const uint hk = QS_BLOCK_IDX_X();
        const uint r = QS_BLOCK_IDX_Y();
        const uint gqa_val = uint(tnx_fc_lane_gqa);
        const uint ct = uint(p.qs__op_pt) >> 9u;
        const uint w = uint(p.qs__op_w);
        const uint ncb = uint(p.qs__op_ncb);
        const uint ca = uint(p.qs__op_ca);
        const uint rpa = uint(p.qs__op_rpa);
        const uint node = r / gqa_val;
        const uint g = r % gqa_val;

        const device float* poa = Loader::poa_ptr(b) + lane * uint(DP);
        const device float* pma = Loader::pma_ptr(b);
        const device float* pla = Loader::pla_ptr(b);
        const device float* pob = Loader::pob_ptr(b) + lane * uint(DP);
        const device float* pmb = Loader::pmb_ptr(b);
        const device float* plb = Loader::plb_ptr(b);
        device bfloat* out = Store::out_ptr(b);

        static_assert(DP == 8 && Loader::kCK == 512, "AttnLaneMergeBf16Core assumes D=256 (DP=8), CK=512");
        float m = -INFINITY;
        float l = 0.0f;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        // 32-bit element indices are guaranteed strictly < 2^32 by op_contract Step 4 (ElementLimitExceeded).
        bool all_ok = true;
        uint row_a = (hk * ca) * rpa + g * w + node;
        for (uint c = 0; c < ct; ++c, row_a += rpa) {
            const float mc = pma[row_a];
            const float lc = pla[row_a];
            all_ok &= ::qs_hooks::QsSplitAttnRule::ml_ok(mc, lc);
            if (lc == 0.0f) continue;
            const float nm = (lc > 0.0f) ? metal::max(m, mc) : m;
            const float e1 = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - nm);
            const float e2 = (lc > 0.0f) ? metal::fast::exp(mc - nm) : 0.0f;
            l = l * e1 + lc * e2;
            const device float* src = poa + row_a * uint(D);
            o0 = o0 * e1 + *(const device float4*)(src + 0) * e2;
            o1 = o1 * e1 + *(const device float4*)(src + 4) * e2;
            m = nm;
        }

        uint row_b = ((hk * ncb) * w + node) * 16u + g;
        const uint step_b = w * 16u;
        for (uint c = 0; c < ncb; ++c, row_b += step_b) {
            const float mc = pmb[row_b];
            const float lc = plb[row_b];
            all_ok &= ::qs_hooks::QsSplitAttnRule::ml_ok(mc, lc);
            if (lc == 0.0f) continue;
            const float nm = (lc > 0.0f) ? metal::max(m, mc) : m;
            const float e1 = (m == -INFINITY) ? 0.0f : metal::fast::exp(m - nm);
            const float e2 = (lc > 0.0f) ? metal::fast::exp(mc - nm) : 0.0f;
            l = l * e1 + lc * e2;
            const device float* src = pob + row_b * uint(D);
            o0 = o0 * e1 + *(const device float4*)(src + 0) * e2;
            o1 = o1 * e1 + *(const device float4*)(src + 4) * e2;
            m = nm;
        }

        const float denom = ::qs_hooks::QsSplitAttnRule::merge_denom(l, all_ok);
        const uint h = hk * gqa_val + g;
        device bfloat* dst = out + (h * w + node) * uint(D) + lane * uint(DP);
        const vec<bfloat, 4> b0(
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o0.x, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o0.y, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o0.z, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o0.w, denom)));
        const vec<bfloat, 4> b1(
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o1.x, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o1.y, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o1.z, denom)),
            static_cast<bfloat>(::qs_hooks::QsSplitAttnRule::finish(o1.w, denom)));
        *(device ulong2*)dst = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_LANE_BF16_CORE_QKH_HPP
