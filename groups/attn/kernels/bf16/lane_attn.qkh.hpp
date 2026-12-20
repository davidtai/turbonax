// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 NAX composable decode lane-attention cores (`LaneAttnPartialCore`,
// `LaneAttnTailCore`, `LaneAttnMergeCore`).
// Walks keys in 512-key chunks of 64-key tiles counted from position 0, one online-softmax
// update per tile, merging chunks in deterministic order. Every row in a multi-row decode
// window (chain or tree) computes the exact bits of a one-row step at its position.

#ifndef QS_ATTN_LANE_BF16_QKH_HPP
#define QS_ATTN_LANE_BF16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct LaneAttnBf16Loader {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;
    QS_STATIC_CONSTEXPR int kTK = 64;
    QS_STATIC_CONSTEXPR int kTSG = 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct LaneAttnPartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_po[ctx.col_idx] = v;
        return v;
    }
};

struct LaneAttnMergeLoader {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_poa[ctx.col_idx];
    }
};

struct LaneAttnMergeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Stage 1: Committed prefix whole tiles [0, L), shared across all window rows.
// Grid: (HKV, CA, ceil(SGA / SG)), TG: (32 * SG, 1, 1).
struct LaneAttnPartialCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t Cfg;
        constexpr int D = Cfg::kD;
        constexpr int CK = Cfg::kCK;
        constexpr int TK = Cfg::kTK;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort sg = ushort(QS_HW_WARP_ID());
        const int G = int(p.qs__op_gqa);
        const int SG = int(p.qs__op_sg);
        const int L = int(p.qs__op_prefix_tiles);
        const int NCH = int(p.qs__op_n_chunks);
        const int NQ = int(p.qs__op_window_rows);
        const int SGA = int(p.qs__op_sga);
        const int RP = 16 * SGA;
        const float scale_val = p.qs__op_scale;
        const int64_t k_s1 = int64_t(p.qs__op_k_s1);
        const int64_t k_s2 = int64_t(p.qs__op_k_s2);
        const int64_t v_s1 = int64_t(p.qs__op_v_s1);
        const int64_t v_s2 = int64_t(p.qs__op_v_s2);

        const int tile = int(qs_tgid3.z) * SG + int(sg);
        const uint hk = qs_tgid3.x;
        const uint c = qs_tgid3.y;
        if (tile >= SGA) return;

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = tile * 16 + fm;
        const int r1 = r0 + 8;
        const int n0 = (r0 < G * NQ) ? L : 0;
        const int n1 = (r1 < G * NQ) ? L : 0;

        device bfloat* Qp = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_q));
        device bfloat* K = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_k));
        device bfloat* V = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_v));
        device float* PO = reinterpret_cast<device float*>(b.qs__op_po);
        device float* PM = reinterpret_cast<device float*>(b.qs__op_pm);
        device float* PL = reinterpret_cast<device float*>(b.qs__op_pl);

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            Qp + int64_t(hk) * G * NQ * D, dextents<int32_t, 2>(D, G * NQ));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            K + int64_t(hk) * k_s1, dextents<int32_t, 2>(D, L), array<int32_t, 2>({1, int32_t(k_s2)}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            V + int64_t(hk) * v_s1, dextents<int32_t, 2>(D, L), array<int32_t, 2>({1, int32_t(v_s2)}));

        using p_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
        constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;

        auto aQ = tQ.slice(0, tile * 16);
        auto bV0 = tV.slice(0, 0);
        auto Olo = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        for (int i = 0; i < 64; i++) { Olo[i] = 0.0f; Ohi[i] = 0.0f; }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int kbeg = int(c) * CK;
        const int kend = min(kbeg + CK, L);
        for (int kt = kbeg; kt < kend; kt += TK) {
            auto bK = tK.slice(0, kt);
            auto S = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), float>();
            opS.run(aQ, bK, S);

            float s[TK / 2];
            for (int i = 0; i < TK / 2; i++) {
                const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                s[i] = (key < ((i & 4) ? n1 : n0)) ? (S[i] * scale_val) : -INFINITY;
            }
            float x0 = -INFINITY, x1 = -INFINITY;
            for (int i = 0; i < TK / 2; i++) {
                if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]);
            }
            x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
            x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));
            const float nm0 = max(m0, x0), nm1 = max(m1, x1);
            const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
            const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

            float p_w[TK / 2];
            for (int i = 0; i < TK / 2; i++) {
                p_w[i] = (s[i] == -INFINITY) ? 0.0f : fast::exp(s[i] - ((i & 4) ? nm1 : nm0));
            }
            float y0 = 0.0f, y1 = 0.0f;
            for (int blk = 0; blk < TK / 16; blk++) {
                y0 += (p_w[blk * 8] + p_w[blk * 8 + 1]) + (p_w[blk * 8 + 2] + p_w[blk * 8 + 3]);
                y1 += (p_w[blk * 8 + 4] + p_w[blk * 8 + 5]) + (p_w[blk * 8 + 6] + p_w[blk * 8 + 7]);
            }
            y0 += simd_shuffle_xor(y0, ushort(1)); y0 += simd_shuffle_xor(y0, ushort(8));
            y1 += simd_shuffle_xor(y1, ushort(1)); y1 += simd_shuffle_xor(y1, ushort(8));
            if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = nm0; }
            if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = nm1; }

            auto Pc = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), half>();
            for (int i = 0; i < TK / 2; i++) Pc[i] = half(p_w[i]);
            auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>(Pc);
            for (int i = 0; i < 64; i++) {
                const float f = (i & 4) ? f1 : f0;
                Olo[i] *= f;
                Ohi[i] *= f;
            }
            auto bVlo = tV.slice(0, kt);
            auto bVhi = tV.slice(128, kt);
            opO.run(Pin, bVlo, Olo);
            opO.run(Pin, bVhi, Ohi);
        }

        const int64_t base = (int64_t(hk) * NCH + int64_t(c)) * RP;
        for (int q = 0; q < 16; q++) {
            device float* dst = PO + (base + tile * 16 + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            PM[base + r0] = m0; PL[base + r0] = l0;
            PM[base + r1] = m1; PL[base + r1] = l1;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Stage 2: Tail chunks per decode window node (chain or tree path), resuming chunk c0 from PARTIAL.
// Grid: (HKV, NCB, W), TG: (32 * TSG, 1, 1) where TSG = 4.
struct LaneAttnTailCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t Cfg;
        constexpr int D = Cfg::kD;
        constexpr int CK = Cfg::kCK;
        constexpr int TK = Cfg::kTK;
        constexpr int TSG = Cfg::kTSG;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort tsg = ushort(QS_HW_WARP_ID());
        const uint tid = uint(tsg) * 32u + uint(lane);
        const uint hk = qs_tgid3.x;
        const uint cb = qs_tgid3.y;
        const uint node = qs_tgid3.z;

        const int G = int(p.qs__op_gqa);
        const int P = int(p.qs__op_prefix_len);
        const int PT = int(p.qs__op_prefix_tiles);
        const int W = int(p.qs__op_window_rows);
        const int NCB = int(p.qs__op_ncb);
        const int CA = int(p.qs__op_ca);
        const int RPA = int(p.qs__op_rpa);
        const int MAXD = int(p.qs__op_maxd);
        const float scale_val = p.qs__op_scale;
        const int64_t k_s1 = int64_t(p.qs__op_k_s1);
        const int64_t k_s2 = int64_t(p.qs__op_k_s2);
        const int64_t v_s1 = int64_t(p.qs__op_v_s1);
        const int64_t v_s2 = int64_t(p.qs__op_v_s2);

        const device int* paths = reinterpret_cast<const device int*>(b.qs__op_paths);
        const device int* depths = reinterpret_cast<const device int*>(b.qs__op_depths);
        const device float* POA = reinterpret_cast<const device float*>(b.qs__op_poa);
        const device float* PMA = reinterpret_cast<const device float*>(b.qs__op_pma);
        const device float* PLA = reinterpret_cast<const device float*>(b.qs__op_pla);
        device float* PO = reinterpret_cast<device float*>(b.qs__op_po);
        device float* PM = reinterpret_cast<device float*>(b.qs__op_pm);
        device float* PL = reinterpret_cast<device float*>(b.qs__op_pl);

        const int depth = depths[node];
        const int nmax = P + depth + 1;
        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = fm;
        const int r1 = fm + 8;
        const int n0 = (r0 < G) ? nmax : 0;
        const int n1 = (r1 < G) ? nmax : 0;

        threadgroup half* myP = reinterpret_cast<threadgroup half*>(smem);
        threadgroup bfloat* KV = reinterpret_cast<threadgroup bfloat*>(smem + size_t(16 * TK) * sizeof(half));
        const device bfloat* kbase = reinterpret_cast<const device bfloat*>(b.qs__op_k) + int64_t(hk) * k_s1;
        const device bfloat* vbase = reinterpret_cast<const device bfloat*>(b.qs__op_v) + int64_t(hk) * v_s1;
        device bfloat* QB = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_q));

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            QB + (int64_t(hk) * G * W + int64_t(node)) * D,
            dextents<int32_t, 2>(D, G),
            array<int32_t, 2>({1, int32_t(W * D)}));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK32(KV, dextents<int32_t, 2>(D, 32));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVh(KV, dextents<int32_t, 2>(128, TK));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(myP, dextents<int32_t, 2>(TK, 16));

        constexpr auto dS = matmul2d_descriptor(16, 32, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;
        auto Olo = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tVh), float>();
        for (int i = 0; i < 64; i++) { Olo[i] = 0.0f; Ohi[i] = 0.0f; }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int c0 = PT / CK;
        const int c = c0 + int(cb);
        const int kbeg = max(c * CK, PT);
        const int kend = min((c + 1) * CK, nmax);

        if (tsg == 0 && cb == 0 && PT > c0 * CK) {
            const int64_t baseA = (int64_t(hk) * CA + c0) * RPA + int64_t(node);
            for (int q = 0; q < 16; q++) {
                const int row = fm + (q & 1) * 8;
                if (row >= G) continue;
                const device float* src = POA + (baseA + int64_t(row) * W) * D + (q >> 1) * 16 + fn;
                for (int j = 0; j < 4; j++) {
                    Olo[4 * q + j] = src[j];
                    Ohi[4 * q + j] = src[128 + j];
                }
            }
            if (r0 < G) { m0 = PMA[baseA + int64_t(r0) * W]; l0 = PLA[baseA + int64_t(r0) * W]; }
            if (r1 < G) { m1 = PMA[baseA + int64_t(r1) * W]; l1 = PLA[baseA + int64_t(r1) * W]; }
        }

        for (int kt = kbeg; kt < kend; kt += TK) {
            float sraw[TK / 2];
            for (int h = 0; h < TK / 32; h++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < 32u * D / 8u; e += 32u * TSG) {
                    const int row = int(e) / (D / 8);
                    const int col = (int(e) % (D / 8)) * 8;
                    const int q = kt + h * 32 + row;
                    int phys = -1;
                    if (q < P) phys = q;
                    else if (q < nmax) phys = P + paths[int(node) * MAXD + (q - P)];
                    ((threadgroup vec<bfloat, 8>*)KV)[e] = (phys >= 0)
                        ? *(const device vec<bfloat, 8>*)(kbase + int64_t(phys) * k_s2 + col)
                        : vec<bfloat, 8>(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tsg == 0) {
                    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK32), float>();
                    opS.run(tQ, tK32, S);
                    for (int i = 0; i < 16; i++) sraw[h * 16 + i] = S[i];
                }
            }
            if (tsg == 0) {
                float s[TK / 2];
                for (int i = 0; i < TK / 2; i++) {
                    const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                    s[i] = (key < ((i & 4) ? n1 : n0)) ? (sraw[i] * scale_val) : -INFINITY;
                }
                float x0 = -INFINITY, x1 = -INFINITY;
                for (int i = 0; i < TK / 2; i++) {
                    if (i & 4) x1 = max(x1, s[i]); else x0 = max(x0, s[i]);
                }
                x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
                x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));
                const float nm0 = max(m0, x0), nm1 = max(m1, x1);
                const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
                const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

                float p_w[TK / 2];
                for (int i = 0; i < TK / 2; i++) {
                    p_w[i] = (s[i] == -INFINITY) ? 0.0f : fast::exp(s[i] - ((i & 4) ? nm1 : nm0));
                }
                float y0 = 0.0f, y1 = 0.0f;
                for (int blk = 0; blk < TK / 16; blk++) {
                    y0 += (p_w[blk * 8] + p_w[blk * 8 + 1]) + (p_w[blk * 8 + 2] + p_w[blk * 8 + 3]);
                    y1 += (p_w[blk * 8 + 4] + p_w[blk * 8 + 5]) + (p_w[blk * 8 + 6] + p_w[blk * 8 + 7]);
                }
                y0 += simd_shuffle_xor(y0, ushort(1)); y0 += simd_shuffle_xor(y0, ushort(8));
                y1 += simd_shuffle_xor(y1, ushort(1)); y1 += simd_shuffle_xor(y1, ushort(8));
                if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = nm0; }
                if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = nm1; }

                for (int f = 0; f < TK / 16; f++) {
                    for (int i = 0; i < 4; i++) {
                        myP[fm * TK + f * 16 + fn + i] = half(p_w[f * 8 + i]);
                        myP[(fm + 8) * TK + f * 16 + fn + i] = half(p_w[f * 8 + 4 + i]);
                    }
                }
                for (int i = 0; i < 64; i++) {
                    const float f = (i & 4) ? f1 : f0;
                    Olo[i] *= f;
                    Ohi[i] *= f;
                }
            }
            for (int hv = 0; hv < 2; hv++) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < uint(TK * 128 / 8); e += 32u * TSG) {
                    const int row = int(e) / 16;
                    const int col = hv * 128 + (int(e) % 16) * 8;
                    const int q = kt + row;
                    int phys = -1;
                    if (q < P) phys = q;
                    else if (q < nmax) phys = P + paths[int(node) * MAXD + (q - P)];
                    ((threadgroup vec<bfloat, 8>*)KV)[e] = (phys >= 0)
                        ? *(const device vec<bfloat, 8>*)(vbase + int64_t(phys) * v_s2 + col)
                        : vec<bfloat, 8>(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tsg == 0) {
                    if (hv == 0) opO.run(tP, tVh, Olo);
                    else opO.run(tP, tVh, Ohi);
                }
            }
        }

        if (tsg != 0) return;
        const int64_t base = ((int64_t(hk) * NCB + int64_t(cb)) * W + int64_t(node)) * 16;
        for (int q = 0; q < 16; q++) {
            device float* dst = PO + (base + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            PM[base + r0] = m0; PL[base + r0] = l0;
            PM[base + r1] = m1; PL[base + r1] = l1;
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// Stage 3: Ordered chunk merge across finished prefix chunks and tail chunks -> BF16 [1, H, W, 256].
// Grid: (HKV, W * G, 1), TG: (32, 1, 1).
struct LaneAttnMergeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        using namespace metal;
        typedef typename Binding::in_t Cfg;
        constexpr int D = Cfg::kD;
        constexpr int CK = Cfg::kCK;
        constexpr int DP = D / 32;

        const uint lane = QS_HW_LANE_ID();
        const uint hk = qs_tgid3.x;
        const uint r = qs_tgid3.y;

        const int G = int(p.qs__op_gqa);
        const int PT = int(p.qs__op_prefix_tiles);
        const int W = int(p.qs__op_window_rows);
        const int NCB = int(p.qs__op_ncb);
        const int CA = int(p.qs__op_ca);
        const int RPA = int(p.qs__op_rpa);
        const int CT = PT / CK;
        const int node = int(r) / G;
        const int g = int(r) % G;

        const device float* POA = reinterpret_cast<const device float*>(b.qs__op_poa);
        const device float* PMA = reinterpret_cast<const device float*>(b.qs__op_pma);
        const device float* PLA = reinterpret_cast<const device float*>(b.qs__op_pla);
        const device float* POB = reinterpret_cast<const device float*>(b.qs__op_pob);
        const device float* PMB = reinterpret_cast<const device float*>(b.qs__op_pmb);
        const device float* PLB = reinterpret_cast<const device float*>(b.qs__op_plb);
        device bfloat* OUT = reinterpret_cast<device bfloat*>(b.qs__op_out);

        float m = -INFINITY;
        float l = 0.0f;
        float o[DP];
        for (int i = 0; i < DP; i++) o[i] = 0.0f;

        for (int c = 0; c < CT; c++) {
            const int64_t row = (int64_t(hk) * CA + c) * RPA + int64_t(g) * W + node;
            const float mc = PMA[row];
            if (mc == -INFINITY) continue;
            const float lc = PLA[row];
            const float nm = max(m, mc);
            const float e1 = fast::exp(m - nm);
            const float e2 = fast::exp(mc - nm);
            l = l * e1 + lc * e2;
            for (int i = 0; i < DP; i++) o[i] = o[i] * e1 + POA[row * D + lane * DP + i] * e2;
            m = nm;
        }
        for (int c = 0; c < NCB; c++) {
            const int64_t row = ((int64_t(hk) * NCB + c) * W + node) * 16 + g;
            const float mc = PMB[row];
            if (mc == -INFINITY) continue;
            const float lc = PLB[row];
            const float nm = max(m, mc);
            const float e1 = fast::exp(m - nm);
            const float e2 = fast::exp(mc - nm);
            l = l * e1 + lc * e2;
            for (int i = 0; i < DP; i++) o[i] = o[i] * e1 + POB[row * D + lane * DP + i] * e2;
            m = nm;
        }
        const int h = int(hk) * G + g;
        for (int i = 0; i < DP; i++) {
            OUT[(int64_t(h) * W + node) * D + lane * DP + i] = static_cast<bfloat>(o[i] / l);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_LANE_BF16_QKH_HPP
