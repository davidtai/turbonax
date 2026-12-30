// SPDX-License-Identifier: Apache-2.0
// Fused MoE prologue on the router matrix as the checkpoint stores it (`w_r [E, K]`): H256 rotation of `x_in`,
// shared-expert gate dot and router logits in one launch.
//
// Writes the bits of `MoeRotRouterGateCore`, which reads the transposed `[K, E]` matrix:
//   - `tg_x <  K / 256`:     rotates one 256-element block of `x_in` into `x_rot`
//   - `tg_x == K / 256`:     shared gate: one `simd_sum` per 256-element block, added in ascending block order
//   - `tg_x >  K / 256`:     one router logit: lane `g` sums `k` in `[g * K / 32, (g + 1) * K / 32)`, and the 32
//                            partial sums are added in ascending lane order
//
// Grid `(K / 256 + 1 + E, M, 1)`, threadgroup `(32, 1, 1)`: one simdgroup reads one whole matrix row, without
// threadgroup memory or a barrier. The loader, the rotation and the stores belong to `moe_rot_router_gate_core`.
//
// The outer loops stay rolled: a layer alternates between many pipelines, and that costs more with more machine code.

#ifndef QS_MOE_ROT_ROUTER_GATE_EK_CORE_QKH_HPP
#define QS_MOE_ROT_ROUTER_GATE_EK_CORE_QKH_HPP

#include "nax_int8/moe_rot_router_gate_core.qkh.hpp"

namespace qs_hooks {

struct RotRouterGateEkInputLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kK = RotRouterGateInputLoader::kK;
    QS_STATIC_CONSTEXPR qs_u32 kE = RotRouterGateInputLoader::kE;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return RotRouterGateInputLoader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// 8 consecutive elements of `x_in[x_row + k..]` and `w_sg[k..]`.
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x_and_wsg_8(
        QS_CONST_REF(Bindings) b,
        size_t x_row,
        size_t k,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1,
        thread metal::vec<bfloat, 4>& w0,
        thread metal::vec<bfloat, 4>& w1
    ) {
        RotRouterGateInputLoader::load_x_and_wsg_8(b, x_row, k, x0, x1, w0, w1);
    }

    /// 8 consecutive elements of `x_in[m, k..]` and `w_r[e, k..]`.
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x_and_wr_8(
        QS_CONST_REF(Bindings) b,
        uint m,
        uint e,
        uint k,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1,
        thread metal::vec<bfloat, 4>& w0,
        thread metal::vec<bfloat, 4>& w1
    ) {
        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* w_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_w_r);
        const uint4 xr = *reinterpret_cast<const device uint4*>(x_ptr + m * kK + k);
        const uint4 wr = *reinterpret_cast<const device uint4*>(w_ptr + e * kK + k);
        x0 = as_type<metal::vec<bfloat, 4>>(xr.xy);
        x1 = as_type<metal::vec<bfloat, 4>>(xr.zw);
        w0 = as_type<metal::vec<bfloat, 4>>(wr.xy);
        w1 = as_type<metal::vec<bfloat, 4>>(wr.zw);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeRotRouterGateEkCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_rrg_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_rrg_unwrap_in<typename Binding::in_t>::fwht_t FwhtHook;
        typedef typename qs_rrg_unwrap_store<typename Binding::store_t>::logits_t LogitsHook;
        typedef typename qs_rrg_unwrap_store<typename Binding::store_t>::xrot_t XRotStore;
        typedef metal::vec<bfloat, 4> bf4;

        constexpr uint K = Loader::kK;
        constexpr uint E = Loader::kE;
        constexpr uint BLOCKS = K / 256u;
        constexpr uint K_CHUNK = K / 32u;
        static_assert(K_CHUNK % 8u == 0u, "MoeRotRouterGateEkCore loads 8 elements at a time");

        const uint lane = QS_HW_LANE_ID();
        const uint tg_x = QS_BLOCK_IDX_X();
        const uint m = QS_BLOCK_IDX_Y();
        bf4 x0, x1, w0, w1;

        if (tg_x < BLOCKS) {
            const uint k_local = tg_x * 256u + lane * 8u;
            Loader::load_x_and_wsg_8(b, m * K, k_local, x0, x1, w0, w1);
            float v0 = float(x0[0]), v1 = float(x0[1]), v2 = float(x0[2]), v3 = float(x0[3]);
            float v4 = float(x1[0]), v5 = float(x1[1]), v6 = float(x1[2]), v7 = float(x1[3]);
            FwhtHook::template apply_sign_mask8<(int)K>((int)k_local, v0, v1, v2, v3, v4, v5, v6, v7);
            FwhtHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            XRotStore::store_xrot_8(b, m * K, k_local, v0, v1, v2, v3, v4, v5, v6, v7);
            return;
        }

        if (tg_x == BLOCKS) {
            float tot = 0.0f;
#pragma clang loop unroll(disable)
            for (uint blk = 0; blk < BLOCKS; ++blk) {
                Loader::load_x_and_wsg_8(b, m * K, blk * 256u + lane * 8u, x0, x1, w0, w1);
                float acc = 0.0f;
#pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) {
                    acc = metal::fma(float(x0[i]), float(w0[i]), acc);
                    acc = metal::fma(float(x1[i]), float(w1[i]), acc);
                }
                tot += metal::simd_sum(acc);
            }
            if (lane == 0u) LogitsHook::store_sg(b, (int)m, tot);
            return;
        }

        const uint e = tg_x - BLOCKS - 1u;
        float acc = 0.0f;
#pragma clang loop unroll(disable)
        for (uint k = lane * K_CHUNK; k < (lane + 1u) * K_CHUNK; k += 8u) {
            Loader::load_x_and_wr_8(b, m, e, k, x0, x1, w0, w1);
            acc = metal::fma(float(x0[0]), float(w0[0]), acc);
            acc = metal::fma(float(x0[1]), float(w0[1]), acc);
            acc = metal::fma(float(x0[2]), float(w0[2]), acc);
            acc = metal::fma(float(x0[3]), float(w0[3]), acc);
            acc = metal::fma(float(x1[0]), float(w1[0]), acc);
            acc = metal::fma(float(x1[1]), float(w1[1]), acc);
            acc = metal::fma(float(x1[2]), float(w1[2]), acc);
            acc = metal::fma(float(x1[3]), float(w1[3]), acc);
        }
        float sum = 0.0f;
#pragma clang loop unroll(disable)
        for (ushort g = 0; g < 32; ++g) sum += metal::simd_broadcast(acc, g);
        if (lane == 0u) LogitsHook::store_rlogit(b, (int)m, (int)E, (int)e, sum);
#else
        (void)b;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ROT_ROUTER_GATE_EK_CORE_QKH_HPP
