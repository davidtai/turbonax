// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 3.2+ per-channel V INT8 quantization KGDAG core (`D=128`, `0 B` SMEM).
// Ported from `src/dit/int8_attn_vprep.metal` (SageAttention recipe; mlx-serve MIT, see NOTICE):
//   One simdgroup per `(kvh, row)` of contiguous `v [1, KVH, L, 128]` (BF16 or FP16) over
//   per-channel absmax `vm [KVH, 128]` f32 -> `vi [1, KVH, L, 128]` int8.
// Assembled after `qs_kernel.h` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_INT8_VPREP_CORE_QKH_HPP
#define TNX_ATTN_INT8_VPREP_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct AttnInt8VprepD128Bf16Loader {
    QS_STATIC_CONSTEXPR int kD = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_v[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__)
    using ElemT = bfloat;
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* vm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_vm);
    }
#endif
};

struct AttnInt8VprepD128F16Loader {
    QS_STATIC_CONSTEXPR int kD = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return (float)(ctx.qs__op_v[(size_t)ctx.col_idx].bits);
    }

#if defined(__METAL_VERSION__)
    using ElemT = half;
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device half* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device half*>(b.qs__op_v);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* vm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_vm);
    }
#endif
};

struct AttnInt8VprepStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 out = (qs_i8)v;
        ctx.qs__op_vi[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* vi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int8_t*>(b.qs__op_vi);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Per-channel V INT8 quantizer (`D=128`, `0 B` SMEM, BF16 and FP16 via swappable loader).
/// Grid: `(ceilDiv(kvh * seq_len, 8), 1, 1)`, TG: `(256, 1, 1)` (8 simdgroups per TG).
struct AttnInt8VprepCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        using namespace metal;

        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        typedef typename Loader::ElemT ElemT;
        constexpr int D = Loader::kD;

        const uint kvh = p.qs__op_kvh;
        const uint L = p.qs__op_L;
        const uint r = QS_BLOCK_IDX_X() * 8u + QS_HW_WARP_ID();
        if (r >= kvh * L) return;

        const uint lane = QS_HW_LANE_ID();
        const device float* vm = Loader::vm_ptr(b);
        const device ElemT* v = Loader::v_ptr(b);
        device int8_t* vi = Store::vi_ptr(b);

        const float4 vm4 = *(const device float4*)(vm + (size_t)(r / L) * (size_t)D + (size_t)lane * 4ul);
        const float4 sc = float4(
            qs_floor_nonfinite_f32(vm4.x, 1e-20f), qs_floor_nonfinite_f32(vm4.y, 1e-20f),
            qs_floor_nonfinite_f32(vm4.z, 1e-20f), qs_floor_nonfinite_f32(vm4.w, 1e-20f)) / 127.0f;
        const float4 x = float4(*(const device vec<ElemT, 4>*)(v + (size_t)r * (size_t)D + (size_t)lane * 4ul));
        *(device char4*)(vi + (size_t)r * (size_t)D + (size_t)lane * 4ul) = char4(rint(x / sc));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_INT8_VPREP_CORE_QKH_HPP
