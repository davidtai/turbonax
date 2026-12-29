// SPDX-License-Identifier: Apache-2.0
// PLE gate and norms with the rounding of Qwen4's stock model (`PleGateNormStockCore`), any row count.
//
// The part of `Qwen4ExpPLELayer.__call__` before the convolution (oMLX `qwen4_exp/language.py`, MLX 0.33.0):
//   k   = norm(key, norm_key), q = norm(stream_in, norm_query)   per stream, scale in F32
//   g   = bf16(sum(bf16(k * q)) / bf16(sqrt(H)))                 the sum in BF16
//   sig = sigmoid(bf16(sign(g) * bf16(sqrt(max(|g|, 1e-6)))))    in BF16 steps
//   gv  = bf16(sig * value), gvn = norm(gv, norm_conv)
//
// Both sums run in stock's order: 4 values per thread, `simd_sum`, then `simd_sum` over the 16 simdgroups.
// A BF16 sum depends on that order.
//
// Slots: `Binding::in_t` loads key, value and stream; `Binding::store_t` writes `gv` and `gvn`.
// Grid: `(4, M, 1)`, one threadgroup per stream and row. Threadgroup: `(512, 1, 1)`.

#ifndef TURBONAX_HC_PLE_GATE_NORM_STOCK_CORE_QKH_HPP
#define TURBONAX_HC_PLE_GATE_NORM_STOCK_CORE_QKH_HPP

#include "common/stock_rounding.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN)
#error "TNX_HC_{COUNT,HIDDEN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "PleGateNormStockCore serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "PleGateNormStockCore serves HIDDEN == 2048");

namespace qs_hooks {

/// Key `[M, 4 * H]` and value `[M, H]` in two buffers.
struct PleGateNormStockSplitLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_key[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadKey4(QS_CONST_REF(Bindings) b, uint row, uint s, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            b.qs__op_key + (size_t(row) * 4u + size_t(s)) * size_t(TNX_HC_HIDDEN) + size_t(d));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadValue4(QS_CONST_REF(Bindings) b, uint row, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            b.qs__op_value + size_t(row) * size_t(TNX_HC_HIDDEN) + size_t(d));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadStream4(QS_CONST_REF(Bindings) b, uint row, uint s, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            b.qs__op_stream_in + (size_t(row) * 4u + size_t(s)) * size_t(TNX_HC_HIDDEN) + size_t(d));
    }
#endif
};

struct PleGateNormStockStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_gvn[(size_t)ctx.col_idx] = qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeGv4(QS_CONST_REF(Bindings) b, uint row, uint s, uint d, metal::vec<bfloat, 4> v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            b.qs__op_gv + (size_t(row) * 4u + size_t(s)) * size_t(TNX_HC_HIDDEN) + size_t(d)) = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeGvn4(QS_CONST_REF(Bindings) b, uint row, uint s, uint d, metal::vec<bfloat, 4> v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            b.qs__op_gvn + (size_t(row) * 4u + size_t(s)) * size_t(TNX_HC_HIDDEN) + size_t(d)) = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_ple_stock_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_ple_stock_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct PleGateNormStockCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef ::qs_hooks::QsStockRounding Round;

    static QS_DEVICE QS_FORCEINLINE float sum_sq4(metal::vec<bfloat, 4> x) {
        float acc = 0.0f;
        acc += float(x[0]) * float(x[0]);
        acc += float(x[1]) * float(x[1]);
        acc += float(x[2]) * float(x[2]);
        acc += float(x[3]) * float(x[3]);
        return metal::simd_sum(acc);
    }

    static QS_DEVICE QS_FORCEINLINE float inv_rms(float total, float eps) {
        return metal::precise::rsqrt(total / float(TNX_HC_HIDDEN) + eps);
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> norm4(
        metal::vec<bfloat, 4> x, float inv, metal::vec<bfloat, 4> w, float add
    ) {
        return metal::vec<bfloat, 4>(
            Round::norm(float(x[0]), inv, w[0], add),
            Round::norm(float(x[1]), inv, w[1], add),
            Round::norm(float(x[2]), inv, w[2], add),
            Round::norm(float(x[3]), inv, w[3], add)
        );
    }

    /// `sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))` of `g = sum / sqrt(H)`. MLX gives both numbers the type of the array.
    static QS_DEVICE QS_FORCEINLINE bfloat gate(bfloat sum) {
        const bfloat root_h = bfloat(metal::precise::sqrt(float(TNX_HC_HIDDEN)));
        const float g = float(bfloat(metal::precise::divide(float(sum), float(root_h))));
        // A NaN goes through: a max would replace it by the floor.
        if ((as_type<uint>(g) & 0x7FFFFFFFu) > 0x7F800000u) return bfloat(g);
        const float g_abs = metal::fabs(g);
        const float g_floor = float(bfloat(1e-6f));
        const float mag = float(bfloat(metal::precise::sqrt((g_abs > g_floor) ? g_abs : g_floor)));
        const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        return Round::sigmoid_steps(bfloat(sgn * mag));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) red,
        QS_SHARED_PTR(qs_native_bf16) dots
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t Loader;
        typedef typename qs_ple_stock_unwrap_store<typename Binding::store_t>::type Store;
        constexpr uint NSG = 16u; // 512 / 32

        const uint s = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint d = QS_THREAD_IDX_FLAT() * 4u;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const float eps = p.qs__op_eps;
        const float add = p.qs__op_norm_add;

        // One slot per simdgroup, then one for the result.
        threadgroup float* red_k = red;
        threadgroup float* red_q = red + NSG + 1u;
        threadgroup bfloat* red_dot = reinterpret_cast<threadgroup bfloat*>(dots);

        const size_t w_off = size_t(s) * size_t(TNX_HC_HIDDEN) + size_t(d);
        const metal::vec<bfloat, 4> key = Loader::loadKey4(b, row, s, d);
        const metal::vec<bfloat, 4> stream = Loader::loadStream4(b, row, s, d);

        const float sk = sum_sq4(key);
        const float sq = sum_sq4(stream);
        if (lane == 0u) {
            red_k[sg] = sk;
            red_q[sg] = sq;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tk = metal::simd_sum((lane < NSG) ? red_k[lane] : 0.0f);
            const float tq = metal::simd_sum((lane < NSG) ? red_q[lane] : 0.0f);
            if (lane == 0u) {
                red_k[NSG] = inv_rms(tk, eps);
                red_q[NSG] = inv_rms(tq, eps);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const device metal::vec<bfloat, 4>* wk =
            reinterpret_cast<const device metal::vec<bfloat, 4>*>(b.qs__op_norm_key + w_off);
        const device metal::vec<bfloat, 4>* wq =
            reinterpret_cast<const device metal::vec<bfloat, 4>*>(b.qs__op_norm_query + w_off);
        const metal::vec<bfloat, 4> kn = norm4(key, red_k[NSG], *wk, add);
        const metal::vec<bfloat, 4> qn = norm4(stream, red_q[NSG], *wq, add);

        bfloat dot = bfloat(0.0f);
        dot = bfloat(float(bfloat(float(kn[0]) * float(qn[0]))) + float(dot));
        dot = bfloat(float(bfloat(float(kn[1]) * float(qn[1]))) + float(dot));
        dot = bfloat(float(bfloat(float(kn[2]) * float(qn[2]))) + float(dot));
        dot = bfloat(float(bfloat(float(kn[3]) * float(qn[3]))) + float(dot));
        // MLX's `simd_sum(bfloat)`: the sum in F32, then one rounding.
        dot = bfloat(metal::simd_sum(float(dot)));
        if (lane == 0u) red_dot[sg] = dot;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const bfloat total = bfloat(metal::simd_sum((lane < NSG) ? float(red_dot[lane]) : 0.0f));
            if (lane == 0u) red_dot[NSG] = gate(total);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float sig = float(red_dot[NSG]);
        const metal::vec<bfloat, 4> value = Loader::loadValue4(b, row, d);
        const metal::vec<bfloat, 4> gv(
            bfloat(sig * float(value[0])),
            bfloat(sig * float(value[1])),
            bfloat(sig * float(value[2])),
            bfloat(sig * float(value[3]))
        );
        Store::storeGv4(b, row, s, d, gv);

        const float sc = sum_sq4(gv);
        if (lane == 0u) red_k[sg] = sc;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tc = metal::simd_sum((lane < NSG) ? red_k[lane] : 0.0f);
            if (lane == 0u) red_k[NSG] = inv_rms(tc, eps);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const device metal::vec<bfloat, 4>* wc =
            reinterpret_cast<const device metal::vec<bfloat, 4>*>(b.qs__op_norm_conv + w_off);
        Store::storeGvn4(b, row, s, d, norm4(gv, red_k[NSG], *wc, add));
    }
#endif
};

} // namespace qs_cores

#endif // TURBONAX_HC_PLE_GATE_NORM_STOCK_CORE_QKH_HPP
