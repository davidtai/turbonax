// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 Fast 8-bit sparse/DSA attention hooks and quantizer core:
//   - `SparseScoreInt8Policy`: plugs directly into `qs_cores::SparseBlockScoreCore` (exact int32 dot * qs * ks).
//   - `Int8RowQuantCore`: composable symmetric per-row int8 quantizer (`[rows, 128] bf16 -> (i8, f32 scale)`)
//     composing `Binding::in_t` (`Int8RowQuantLoader`) and `Binding::store_t` (`Int8RowQuantStore`).

#ifndef QS_ATTN_INT8_ATTN_QKH_HPP
#define QS_ATTN_INT8_ATTN_QKH_HPP

namespace qs_hooks {

struct SparseScoreInt8Policy {
    QS_STATIC_CONSTEXPR bool kInt8 = true;
    QS_STATIC_CONSTEXPR int kIdxDim = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_idx[ctx.col_idx];
    }
};

struct Int8RowQuantLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load_vec4(QS_CONST_REF(Bindings) b, size_t off) {
        const device bfloat* src = reinterpret_cast<const device bfloat*>(b.qs__op_src);
        const vec<bfloat, 4> xv = *(const device vec<bfloat, 4>*)(src + off);
        return float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
    }
#endif
};

struct Int8RowQuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_vec4(QS_CONST_REF(Bindings) b, size_t off, char4 qv) {
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        *(device char4*)(q_out + off) = qv;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Symmetric per-row int8 quantizer for 128-wide index keys/queries (`[n_rows, 128] bf16 -> (i8, f32)`).
// Grid: (ceil(n_rows / 4), 1, 1), TG: (128, 1, 1) — 4 simdgroups, 1 row per simdgroup (32 lanes x 4 elems).
struct Int8RowQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t InHook;
        typedef typename Binding::store_t StoreHook;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint row = qs_tgid3.x * 4u + sg;
        const uint n_rows = p.qs__op_n_rows;
        if (row >= n_rows) return;

        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t off = size_t(row) * 128u + size_t(lane) * 4u;
        const float4 xf = InHook::load_vec4(b, off);
        float amax = metal::max(metal::max(metal::abs(xf.x), metal::abs(xf.y)),
                                metal::max(metal::abs(xf.z), metal::abs(xf.w)));
        amax = metal::simd_max(amax);
        const float scale = metal::max(amax / 127.0f, 1e-6f);
        const float inv_s = 1.0f / scale;

        if (lane == 0u) s_out[row] = scale;
        char4 qv;
        qv.x = int8_t(metal::clamp(int(metal::rint(xf.x * inv_s)), -127, 127));
        qv.y = int8_t(metal::clamp(int(metal::rint(xf.y * inv_s)), -127, 127));
        qv.z = int8_t(metal::clamp(int(metal::rint(xf.z * inv_s)), -127, 127));
        qv.w = int8_t(metal::clamp(int(metal::rint(xf.w * inv_s)), -127, 127));
        StoreHook::store_vec4(b, off, qv);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_INT8_ATTN_QKH_HPP
