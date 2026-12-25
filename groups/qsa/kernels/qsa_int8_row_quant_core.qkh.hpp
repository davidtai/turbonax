// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 Fast 8-bit sparse/DSA attention quantizer core:
//   - `Int8RowQuantCore`: composable symmetric per-row int8 quantizer (`[rows, 128] bf16 -> (i8, f32 scale)`)
//     composing `Binding::in_t` (`Int8RowQuantLoader`) and `Binding::store_t` (`Int8RowQuantStore`).

#ifndef QS_ATTN_INT8_ATTN_QKH_HPP
#define QS_ATTN_INT8_ATTN_QKH_HPP

namespace qs_hooks {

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
// Matches served TurboNAX v1 `qsa.zig` (`quantRows(x, 1, null, 1e-20, divide=true, contig=true)`, `SG=8`).
// Grid: (ceil(n_rows / 8), 1, 1), TG: (256, 1, 1) — 8 simdgroups, 1 row per simdgroup (32 lanes x 4 elems).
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
        const uint row = qs_tgid3.x * 8u + sg;
        const uint n_rows = p.qs__op_n_rows;
        if (row >= n_rows) return;

        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t off = size_t(row) * 128u + size_t(lane) * 4u;
        const float4 xf = InHook::load_vec4(b, off);
        float amax = metal::max(metal::max(metal::fabs(xf.x), metal::fabs(xf.y)),
                                metal::max(metal::fabs(xf.z), metal::fabs(xf.w)));
        amax = metal::simd_max(amax);
        const float scale = metal::max(amax, 1e-20f) / 127.0f;

        if (lane == 0u) s_out[row] = scale;
        const char4 qv = char4(metal::clamp(int4(metal::rint(xf / scale)), int4(-127), int4(127)));
        StoreHook::store_vec4(b, off, qv);
#else
        (void)b;
        (void)p;
#endif
    }
};

// Symmetric per-row int8 quantizer for 256-wide attention queries (`[n_rows, 256] bf16 -> (i8, f32)`).
// Matches served TurboNAX v1 `msv_int8_quant_rows_contig` (`SG=8, D=256, ROWS=1, DIVIDE=1, CONTIG=1`).
// Grid: (ceil(n_rows / 8), 1, 1), TG: (256, 1, 1) — 8 simdgroups, 1 row per simdgroup (32 lanes x 8 elems).
struct Int8RowQuant256Core {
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
        const uint row = qs_tgid3.x * 8u + sg;
        const uint n_rows = p.qs__op_n_rows;
        if (row >= n_rows) return;

        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t off0 = size_t(row) * 256u + size_t(lane) * 8u;
        const size_t off1 = off0 + 4u;
        const float4 xf0 = InHook::load_vec4(b, off0);
        const float4 xf1 = InHook::load_vec4(b, off1);
        float amax = metal::max(
            metal::max(metal::max(metal::fabs(xf0.x), metal::fabs(xf0.y)),
                       metal::max(metal::fabs(xf0.z), metal::fabs(xf0.w))),
            metal::max(metal::max(metal::fabs(xf1.x), metal::fabs(xf1.y)),
                       metal::max(metal::fabs(xf1.z), metal::fabs(xf1.w))));
        amax = metal::simd_max(amax);
        const float scale = metal::max(amax, 1e-20f) / 127.0f;

        if (lane == 0u) s_out[row] = scale;
        const char4 qv0 = char4(metal::clamp(int4(metal::rint(xf0 / scale)), int4(-127), int4(127)));
        const char4 qv1 = char4(metal::clamp(int4(metal::rint(xf1 / scale)), int4(-127), int4(127)));
        StoreHook::store_vec4(b, off0, qv0);
        StoreHook::store_vec4(b, off1, qv1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_INT8_ATTN_QKH_HPP
