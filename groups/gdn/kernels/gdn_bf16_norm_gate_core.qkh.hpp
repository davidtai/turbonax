// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 BF16 GDN Per-Head RMSNorm + Sigmoid Gate Core (`GdnBf16NormGateCore`).
//
// Arithmetic contract (`.mlx_safe`, 0-ULP bit-exact against Stock MLX 0.33.0 on Metal GPU for
// `rms_norm(y, norm_w) * sigmoid(z)` across all 65,536 BF16 bit patterns):
//   1. `inv_rms[m, h] = metal::precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)`
//   2. `y_scaled_bf = bfloat(float(y_in[m, h, d]) * inv_rms)` (matches MLX `rms_norm`: `w * T(x * inv)`)
//   3. `y_norm_bf = bfloat(float(norm_w[d]) * float(y_scaled_bf))` (F1 intermediate BF16 round)
//   4. `sig_bf = Sigmoid<bfloat>(z_in[m, h, d])` (F8 exact step-by-step MLX BF16 sigmoid, 0-ULP vs
//      Stock MLX 0.33.0 on Metal GPU on all 65,536 BF16 patterns including GPU hardware DAZ/FTZ on
//      `0xC2AF..0xC2B1` -> `0.0`, O5 `|z| > 90` saturation to `1.0` / `0.0`, O3/F12 NaN -> `0x7FC0`)
//   5. `y_out[m, h, d] = bfloat(float(y_norm_bf) * float(sig_bf))`
//
// Fast path (`head_dim == 128`, 8-byte aligned buffers enforced by `BF16_GDN_NORM_GATE_CONTRACT`):
//   - Single-pass DRAM read: each of the 32 lanes caches its 4 contiguous elements (`lane * 4 + 0..3`,
//     exact MLX `rms_single_row` reduction order) in `float4` registers via one coalesced
//     `vec<bfloat, 4>` load (`-4.03 GB` DRAM traffic at 16K prefill vs 2-pass reload).
//   - All loads (`y_in`, `z_in`, `norm_w`) are issued before `simd_sum` / `rsqrt` (`S9`), and
//     outputs are written with a single coalesced `vec<bfloat, 4>` store (`S4`).
// Generic fallback (`head_dim != 128`): exact same BF16 rounding steps and `Sigmoid<bfloat>`.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
// Grid: `(hv, m_rows, 1)` threadgroups, Threadgroup: `(32, 1, 1)` — 1 simdgroup per `(token, head)`.

#ifndef QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
#define QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GdnBf16NormGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadY(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadZ(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_z_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadNormW(QS_CONST_REF(Bindings) b, uint d) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[d];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadY4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_y_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadZ4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_z_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadNormW4(QS_CONST_REF(Bindings) b, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + size_t(d));
    }
#endif
};

struct GdnBf16NormGateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY4(QS_CONST_REF(Bindings) b, size_t off, metal::vec<bfloat, 4> v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_y_out) + off) = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnBf16NormGateCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Exact Stock MLX 0.33.0 `Sigmoid<bfloat>` step-by-step rounding under `.mlx_safe`:
    // matches Stock MLX 0.33.0 on Metal GPU 0-ULP across all 65,536 BF16 bit patterns (including
    // Apple GPU hardware DAZ/FTZ flushing `0xC2AF..0xC2B1` subnormal outputs to `0.0`),
    // saturates `|z| > 90` cleanly to `1.0` / `0.0` (O5), and preserves NaN as `0x7FC0` (O3/F12).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16_exact(bfloat z_bf) {
        const ushort bits = as_type<ushort>(z_bf);
        const ushort abs_bits = bits & 0x7FFFu;
        const bool is_nan = abs_bits > 0x7F80u;
        const float g = float(z_bf);
        const float ax = float(as_type<bfloat>(abs_bits));
        const bfloat ex = bfloat(metal::precise::exp(ax));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat sy = bfloat(metal::precise::divide(1.0f, float(den)));
        const bfloat res = (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
        return is_nan ? as_type<bfloat>(ushort(0x7FC0u)) : res;
    }

    // Exact stock MLX `rms_norm(y, norm_w) * sigmoid(z)` BF16 rounding chain:
    //   y_scaled_bf = bfloat(yv * inv_rms)
    //   y_norm_bf   = bfloat(float(nw_bf) * float(y_scaled_bf))
    //   sig_bf      = Sigmoid<bfloat>(zv_bf)
    //   out         = bfloat(float(y_norm_bf) * float(sig_bf))
    static QS_DEVICE QS_FORCEINLINE bfloat norm_gate_bf16(float yv, float inv_rms, bfloat nw_bf, bfloat zv_bf) {
        const bfloat y_scaled_bf = bfloat(yv * inv_rms);
        const bfloat y_norm_bf = bfloat(float(nw_bf) * float(y_scaled_bf));
        const bfloat sig_bf = sigmoid_bf16_exact(zv_bf);
        return bfloat(float(y_norm_bf) * float(sig_bf));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint h = QS_BLOCK_IDX_X();
        const uint m = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();

        const uint m_rows = p.qs__op_m_rows;
        const uint hv = p.qs__op_hv;
        const uint head_dim = p.qs__op_head_dim;
        const float eps = p.qs__op_eps;
        if (m >= m_rows || h >= hv || head_dim == 0u) return;

        const size_t head_idx = size_t(m) * size_t(hv) + size_t(h);

        if (head_dim == 128u) {
            const uint d_base = lane << 2;
            const size_t off = (head_idx << 7) + size_t(d_base);

            // Issue all 3 loads before `simd_sum` / `rsqrt` (`S9`), caching `y_in` in `float4`
            // registers so `[M, HV, 128]` is read once from DRAM.
            const metal::vec<bfloat, 4> y4 = Loader::loadY4(b, off);
            const metal::vec<bfloat, 4> z4 = Loader::loadZ4(b, off);
            const metal::vec<bfloat, 4> nw4 = Loader::loadNormW4(b, d_base);

            const float4 yv = float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));

            float sum_sq = 0.0f;
            sum_sq = metal::fma(yv.x, yv.x, sum_sq);
            sum_sq = metal::fma(yv.y, yv.y, sum_sq);
            sum_sq = metal::fma(yv.z, yv.z, sum_sq);
            sum_sq = metal::fma(yv.w, yv.w, sum_sq);
            sum_sq = metal::simd_sum(sum_sq);
            const float inv_rms = metal::precise::rsqrt(sum_sq / 128.0f + eps);

            const metal::vec<bfloat, 4> out4(
                norm_gate_bf16(yv.x, inv_rms, nw4[0], z4[0]),
                norm_gate_bf16(yv.y, inv_rms, nw4[1], z4[1]),
                norm_gate_bf16(yv.z, inv_rms, nw4[2], z4[2]),
                norm_gate_bf16(yv.w, inv_rms, nw4[3], z4[3])
            );
            Store::storeY4(b, off, out4);
        } else {
            // Match Stock MLX `rms_single_row<bfloat16_t>` (N_READS=4, 2-level simd_sum over 128-elem
            // simdgroup blocks) for 0-ULP bit-exact reduction order on all `head_dim <= 4096`.
            const size_t off = head_idx * size_t(head_dim);
            float sg_slot = 0.0f;
            uint g = 0u;
            for (uint base = 0u; base < head_dim; base += 128u, ++g) {
                const uint d0 = base + (lane << 2);
                float lane_acc = 0.0f;
#pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = d0 + i;
                    const float yv = (d < head_dim) ? Loader::loadY(b, off + size_t(d)) : 0.0f;
                    lane_acc = metal::fma(yv, yv, lane_acc);
                }
                const float sg_sum = metal::simd_sum(lane_acc);
                if (g < 32u) {
                    if (lane == g) sg_slot = sg_sum;
                } else if (lane == 0u) {
                    sg_slot += sg_sum;
                }
            }
            const float sum_sq = metal::simd_sum(sg_slot);
            const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

            for (uint d = lane; d < head_dim; d += 32u) {
                const float yv = Loader::loadY(b, off + size_t(d));
                const bfloat zv = Loader::loadZ(b, off + size_t(d));
                const bfloat nw = Loader::loadNormW(b, d);
                Store::storeY(b, off + size_t(d), norm_gate_bf16(yv, inv_rms, nw, zv));
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
