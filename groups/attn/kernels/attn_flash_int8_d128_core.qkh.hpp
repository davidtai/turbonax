// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX General Flash-INT8 Attention KGDAG core (`D=128`, `0 B` SMEM).
// Ported from `src/dit/int8_attn.metal` (SageAttention recipe; mlx-serve MIT, see NOTICE):
//   - Full INT8 Q (per-row scale), smoothed INT8 K (per-32-key-block scale), INT8 P (per-block row max),
//     and per-channel INT8 V (`vm`). Both Q@K^T (`16x32x128`) and P@V (`16x128x32`) run on the NAX INT8 tensor unit.
//   - Zero threadgroup memory (`0 B`), zero mixed device/threadgroup `matmul2d` operands
//     (`qT` and `pT` are register cooperative tensors, `ksl`/`vsl` are device tensors).
//   - Swappable store hooks emit token-major `[LQ, H, 128]` in BF16 (`AttnFlashInt8Bf16Store`) or FP16 (`AttnFlashInt8F16Store`).
// Assembled after `qs_kernel.h` and `attn_tiles.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_FLASH_INT8_D128_CORE_QKH_HPP
#define TNX_ATTN_FLASH_INT8_D128_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct AttnFlashInt8D128QkvLoader {
    QS_STATIC_CONSTEXPR int kD = 128;
    QS_STATIC_CONSTEXPR int kBK = 32;
    QS_STATIC_CONSTEXPR int kSM = 16;
    QS_STATIC_CONSTEXPR int kNSG = 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_qi[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* qi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_qi);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* ki_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_ki);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* vi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_vi);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* qs_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_qs);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ks_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_ks);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* vm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_vm);
    }
#endif
};

struct AttnFlashInt8Bf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store4(
        QS_CONST_REF(Bindings) b,
        size_t elem_off,
        float4 vals
    ) {
        device bfloat* o = reinterpret_cast<device bfloat*>(b.qs__op_out);
        *(device metal::vec<bfloat, 4>*)(o + elem_off) =
            metal::vec<bfloat, 4>(bfloat(vals.x), bfloat(vals.y), bfloat(vals.z), bfloat(vals.w));
    }
#endif
};

struct AttnFlashInt8F16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
        out.bits = (qs_u16)(v != 0.0f);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store4(
        QS_CONST_REF(Bindings) b,
        size_t elem_off,
        float4 vals
    ) {
        device half* o = reinterpret_cast<device half*>(b.qs__op_out);
        *(device metal::vec<half, 4>*)(o + elem_off) =
            metal::vec<half, 4>(half(vals.x), half(vals.y), half(vals.z), half(vals.w));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// General Flash-INT8 NAX SDPA core (`D=128`, `SM=16`, `BK=32`, `NSG=4`, `0 B` SMEM).
/// `Binding::in_t` = `QsChain<AttnNaxTileI8Prologue, AttnFlashInt8D128QkvLoader, QsIdentityEpilogue>`.
/// Grid: `(ceilDiv(LQ, 64), H, 1)`, TG: `(128, 1, 1)`.
struct AttnFlashInt8D128Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int BK = Loader::kBK;
        constexpr int SM = Loader::kSM;
        constexpr int NSG = Loader::kNSG;
        constexpr int NS = SM / 8;
        constexpr int SC = SM * BK / 32;
        constexpr int OC = SM * D / 32;

        const int H = p.qs__op_H;
        const int LQ = p.qs__op_LQ;
        const int L = p.qs__op_L;
        const int KVH = p.qs__op_KVH;
        const int NB = (L + BK - 1) / BK;
        const float scale_log2e = p.qs__op_scale_log2e;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const int head = int(QS_BLOCK_IDX_Y());
        const int kvh = head / (H / KVH);
        const int q0 = int(QS_BLOCK_IDX_X()) * (SM * NSG) + int(sg) * SM;

        tensor<device int8_t, dextents<int, 2>, tensor_inline> Qt(
            const_cast<device int8_t*>(Loader::qi_ptr(b)) + (size_t)head * (size_t)LQ * (size_t)D,
            dextents<int, 2>(D, LQ));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> Kt(
            const_cast<device int8_t*>(Loader::ki_ptr(b)) + (size_t)kvh * (size_t)L * (size_t)D,
            dextents<int, 2>(D, L));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> Vt(
            const_cast<device int8_t*>(Loader::vi_ptr(b)) + (size_t)kvh * (size_t)L * (size_t)D,
            dextents<int, 2>(D, L));

        constexpr auto dS = matmul2d_descriptor(SM, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<dS, execution_simdgroup> opS;
        constexpr auto dO = matmul2d_descriptor(SM, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<dO, execution_simdgroup> opO;

        auto qsl = Qt.template slice<D, SM>(0, q0);
        auto ks0 = Kt.template slice<D, BK>(0, 0);
        auto vs0 = Vt.template slice<D, BK>(0, 0);
        auto qT = opS.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        qT.load(qsl);
        auto sT = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qT)>, decltype(ks0), int32_t>();
        auto pT = opO.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto oT = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, decltype(vs0), int32_t>();

        const int rb = int((lane >> 1) & 3u) + 4 * int((lane >> 4) & 1u);
        const int cb = 4 * int(lane & 1u) + 8 * int((lane >> 3) & 1u);

        static_assert(NS == 2 && SC == 16 && OC == 64, "AttnFlashInt8D128Core assumes D=128, SM=16, BK=32");
        float4 of00 = float4(0.0f), of01 = float4(0.0f), of02 = float4(0.0f), of03 = float4(0.0f);
        float4 of04 = float4(0.0f), of05 = float4(0.0f), of06 = float4(0.0f), of07 = float4(0.0f);
        float4 of08 = float4(0.0f), of09 = float4(0.0f), of10 = float4(0.0f), of11 = float4(0.0f);
        float4 of12 = float4(0.0f), of13 = float4(0.0f), of14 = float4(0.0f), of15 = float4(0.0f);

        const device float* qs = Loader::qs_ptr(b);
        const device float* ks = Loader::ks_ptr(b);
        const device float* vm = Loader::vm_ptr(b);

        const int row0 = q0 + rb;
        const int row1 = q0 + rb + 8;
        const float qsc0 = (row0 < LQ) ? (qs[(size_t)head * (size_t)LQ + (size_t)row0] * scale_log2e) : 0.0f;
        const float qsc1 = (row1 < LQ) ? (qs[(size_t)head * (size_t)LQ + (size_t)row1] * scale_log2e) : 0.0f;
        float m0 = -INFINITY, m1 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f;

        const device float* kbs = ks + (size_t)kvh * (size_t)NB;
        const float LOG127 = 6.98868468677f;

        for (int kb = 0; kb < NB; ++kb) {
            const int k0 = kb * BK;
            auto ksl = Kt.template slice<D, BK>(0, k0);
            opS.run(qT, ksl, sT);
            if (k0 + BK > L) {
                #pragma clang loop unroll(full)
                for (int g = 0; g < SC; g += 4) {
                    const int col = k0 + cb + 16 * ((g >> 3) & 1);
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < 4; ++e) {
                        if (col + e >= L) sT[g + e] = INT_MIN;
                    }
                }
            }

            int imx0 = INT_MIN, imx1 = INT_MIN;
            #pragma clang loop unroll(full)
            for (int g = 0; g < SC; ++g) {
                if ((g >> 2) & 1) imx1 = max(imx1, sT[g]);
                else imx0 = max(imx0, sT[g]);
            }

            const float kscale = kbs[kb];
            int t0 = max(imx0, simd_shuffle_xor(imx0, ushort(1)));
            t0 = max(t0, simd_shuffle_xor(t0, ushort(8)));
            const float c0 = qsc0 * kscale;
            const float mb0 = float(t0) * c0;
            const float mn0 = max(m0, mb0);
            const float fac0 = metal::exp2(m0 - mn0);
            const float bs0 = metal::exp2(mb0 - mn0);
            m0 = mn0;
            const float off0 = LOG127 - mb0;

            int t1 = max(imx1, simd_shuffle_xor(imx1, ushort(1)));
            t1 = max(t1, simd_shuffle_xor(t1, ushort(8)));
            const float c1 = qsc1 * kscale;
            const float mb1 = float(t1) * c1;
            const float mn1 = max(m1, mb1);
            const float fac1 = metal::exp2(m1 - mn1);
            const float bs1 = metal::exp2(mb1 - mn1);
            m1 = mn1;
            const float off1 = LOG127 - mb1;

            int rs0 = 0, rs1 = 0;
            #pragma clang loop unroll(full)
            for (int g = 0; g < SC; ++g) {
                const bool is1 = ((g >> 2) & 1) != 0;
                const float cg = is1 ? c1 : c0;
                const float offg = is1 ? off1 : off0;
                const int pv = (sT[g] == INT_MIN) ? 0 : int(rint(metal::exp2(fma(float(sT[g]), cg, offg))));
                if (is1) rs1 += pv;
                else rs0 += pv;
                pT[g] = int8_t(pv);
            }

            rs0 += simd_shuffle_xor(rs0, ushort(1));
            rs0 += simd_shuffle_xor(rs0, ushort(8));
            l0 = fma(l0, fac0, float(rs0) * bs0);

            rs1 += simd_shuffle_xor(rs1, ushort(1));
            rs1 += simd_shuffle_xor(rs1, ushort(8));
            l1 = fma(l1, fac1, float(rs1) * bs1);

            auto vsl = Vt.template slice<D, BK>(0, k0);
            opO.run(pT, vsl, oT);

            auto acc4 = [&](float4 cur, int g, float facv, float bsv) __attribute__((always_inline)) -> float4 {
                return float4(
                    fma(cur.x, facv, float(oT[g + 0]) * bsv),
                    fma(cur.y, facv, float(oT[g + 1]) * bsv),
                    fma(cur.z, facv, float(oT[g + 2]) * bsv),
                    fma(cur.w, facv, float(oT[g + 3]) * bsv));
            };
            of00 = acc4(of00,  0, fac0, bs0); of01 = acc4(of01,  4, fac1, bs1);
            of02 = acc4(of02,  8, fac0, bs0); of03 = acc4(of03, 12, fac1, bs1);
            of04 = acc4(of04, 16, fac0, bs0); of05 = acc4(of05, 20, fac1, bs1);
            of06 = acc4(of06, 24, fac0, bs0); of07 = acc4(of07, 28, fac1, bs1);
            of08 = acc4(of08, 32, fac0, bs0); of09 = acc4(of09, 36, fac1, bs1);
            of10 = acc4(of10, 40, fac0, bs0); of11 = acc4(of11, 44, fac1, bs1);
            of12 = acc4(of12, 48, fac0, bs0); of13 = acc4(of13, 52, fac1, bs1);
            of14 = acc4(of14, 56, fac0, bs0); of15 = acc4(of15, 60, fac1, bs1);
        }

        const float inv_l0 = 1.0f / (127.0f * l0);
        const float inv_l1 = 1.0f / (127.0f * l1);
        auto emit4 = [&](float4 ofv, int g, int row, float inv_l) __attribute__((always_inline)) {
            if (row < LQ) {
                const int col = cb + 16 * ((g >> 3) & 7);
                const float4 vm4 = *(const device float4*)(vm + (size_t)kvh * (size_t)D + (size_t)col);
                const float4 vc = float4(
                    qs_floor_nonfinite_f32(vm4.x, 1e-20f), qs_floor_nonfinite_f32(vm4.y, 1e-20f),
                    qs_floor_nonfinite_f32(vm4.z, 1e-20f), qs_floor_nonfinite_f32(vm4.w, 1e-20f)) * inv_l;
                const size_t out_off = ((size_t)row * (size_t)H + (size_t)head) * (size_t)D + (size_t)col;
                Store::store4(b, out_off, ofv * vc);
            }
        };
        emit4(of00,  0, row0, inv_l0); emit4(of01,  4, row1, inv_l1);
        emit4(of02,  8, row0, inv_l0); emit4(of03, 12, row1, inv_l1);
        emit4(of04, 16, row0, inv_l0); emit4(of05, 20, row1, inv_l1);
        emit4(of06, 24, row0, inv_l0); emit4(of07, 28, row1, inv_l1);
        emit4(of08, 32, row0, inv_l0); emit4(of09, 36, row1, inv_l1);
        emit4(of10, 40, row0, inv_l0); emit4(of11, 44, row1, inv_l1);
        emit4(of12, 48, row0, inv_l0); emit4(of13, 52, row1, inv_l1);
        emit4(of14, 56, row0, inv_l0); emit4(of15, 60, row1, inv_l1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_FLASH_INT8_D128_CORE_QKH_HPP
