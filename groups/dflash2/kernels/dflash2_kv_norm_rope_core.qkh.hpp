// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Context KV Norm+RoPE Core (`L24`).
//
// Exact 0-ULP MLX 0.33.0 (`rms_single_row<bfloat, 4>` + `rope_impl<bfloat>`) DFlash2 context KV
// Norm+RoPE core (`L24`, qwen4 #388):
//   `HKV=2, D=128, TRAD=0`, TG `(32, 1, 1)`, minimal Metal attributes, 5 buffers, 8 B params.
// Kept dedicated (rather than shared `HeadNormRopeMlxCore`) because its ultra-thin `grid=(1, 1..3, 4)`
// (4-12 simdgroups, 6,745 calls) regressed ~0.95 us/call (~6 ms total) on M5 Ultra from the
// generic core's 6th buffer, 32 B params, full attributes, and runtime `pos_is_array` branch.
// Zero static SMEM, zero stack allocas.

#ifndef QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP
#define QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct Dflash2KvNormRopeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_kv[(size_t)ctx.row_idx * 512u + (size_t)ctx.col_idx];
    }
};

struct Dflash2KvNormRopeStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_ring = false;
    QS_STATIC_CONSTEXPR bool is_pool = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = v;
        return v;
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* k_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int gh,
        int b_len,
        int t
    ) {
        (void)p;
        return reinterpret_cast<device bfloat*>(b.qs__op_k_out) +
            (size_t(gh) * size_t(b_len) + size_t(t)) * size_t(128);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* v_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int vh,
        int b_len,
        int t
    ) {
        (void)p;
        return reinterpret_cast<device bfloat*>(b.qs__op_v_out) +
            (size_t(vh) * size_t(b_len) + size_t(t)) * size_t(128);
    }
#endif
};

struct Dflash2KvNormRopeRingStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_ring = true;
    QS_STATIC_CONSTEXPR bool is_pool = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_ring[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = v;
        return v;
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Contract enforces `write_start < ring_cap` and `b_len <= ring_cap`, so
    // `write_start + t < 2 * ring_cap` and single-subtract wrap equals `(write_start + t) % ring_cap`.
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE uint ring_row(QS_PARAM_REF(Params) p, int t) {
        const uint ring_cap = p.qs__op_ring_cap;
        const uint raw = p.qs__op_write_start + uint(t);
        const uint dst_row = (raw >= ring_cap) ? (raw - ring_cap) : raw;
        return dst_row;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* k_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int gh,
        int b_len,
        int t
    ) {
        (void)b_len;
        const uint dst_row = ring_row(p, t);
        return reinterpret_cast<device bfloat*>(b.qs__op_k_ring) +
            (size_t(gh) * size_t(p.qs__op_ring_cap) + size_t(dst_row)) * size_t(128);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* v_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int vh,
        int b_len,
        int t
    ) {
        (void)b_len;
        const uint dst_row = ring_row(p, t);
        return reinterpret_cast<device bfloat*>(b.qs__op_v_ring) +
            (size_t(vh) * size_t(p.qs__op_ring_cap) + size_t(dst_row)) * size_t(128);
    }
#endif
};

// Pooled multi-request circular-ring store writing `[places, HKV=2, ring_cap, D=128]`
// from packed `kv [M_total, 512]` via 16B-aligned `row_meta[t] = uint4(src_row, place, dst_row, pos)`.
struct Dflash2KvNormRopeRingPoolStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_ring = true;
    QS_STATIC_CONSTEXPR bool is_pool = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_ring[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = v;
        return v;
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* pool_k_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint place,
        int gh,
        uint dst_row
    ) {
        const size_t ring_cap = size_t(p.qs__op_ring_cap);
        const size_t off = ((size_t(place) * size_t(2) + size_t(gh)) * ring_cap + size_t(dst_row)) * size_t(128);
        return reinterpret_cast<device bfloat*>(b.qs__op_k_ring) + off;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE device bfloat* pool_v_row_ptr(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint place,
        int vh,
        uint dst_row
    ) {
        const size_t ring_cap = size_t(p.qs__op_ring_cap);
        const size_t off = ((size_t(place) * size_t(2) + size_t(vh)) * ring_cap + size_t(dst_row)) * size_t(128);
        return reinterpret_cast<device bfloat*>(b.qs__op_v_ring) + off;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2KvNormRopeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int D>
    static QS_DEVICE QS_FORCEINLINE void run_v_row(
        const device bfloat* in_row,
        device bfloat* dst,
        int lane
    ) {
        for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
    }

    template <bool IsPool, int D, int HALF, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_k_row(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const device bfloat* in_row,
        device bfloat* dst,
        int lane,
        int t,
        int pool_pos
    ) {
        using namespace metal;
        const device bfloat* k_norm = reinterpret_cast<const device bfloat*>(b.qs__op_k_norm);
        float ss = 0.0f;
        for (int i = 4 * lane; i < 4 * lane + 4; ++i) {
            const float v = float(in_row[i]);
            ss += v * v;
        }
        ss = simd_sum(ss);
        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float log2_theta = as_type<float>(p.qs__op_log2_theta_bits);
        const float inv = precise::rsqrt(ss / float(D) + eps);
        int pos = 0;
        if constexpr (IsPool) {
            pos = pool_pos;
        } else {
            pos = b.qs__op_pos_arr[0] + t;
        }

        for (int i = lane; i < HALF; i += 32) {
            const float a = float(k_norm[i] * bfloat(float(in_row[i]) * inv));
            const float bv = float(k_norm[i + HALF] * bfloat(float(in_row[i + HALF]) * inv));
            const float freq = exp2(-(float(i) / float(HALF)) * log2_theta);
            const float ang = float(pos) * freq;
            const float ca = fast::cos(ang);
            const float sa = fast::sin(ang);
            dst[i] = bfloat(a * ca - bv * sa);
            dst[i + HALF] = bfloat(a * sa + bv * ca);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::store_t Store;
        constexpr int HKV = 2;
        constexpr int D = 128;
        constexpr int HALF = D / 2;
        constexpr int TOTAL_DIM = 2 * HKV * D;

        const int lane = int(QS_HW_LANE_ID());
        const int t = int(QS_BLOCK_IDX_Y());
        const int gh = int(QS_BLOCK_IDX_Z());

        if constexpr (Store::is_pool) {
            const int m_rows = int(p.qs__op_m_rows);
            if (t >= m_rows || gh >= 2 * HKV) return;
            const uint4 meta = reinterpret_cast<const device uint4*>(b.qs__op_row_meta)[t];
            const device bfloat* kv = reinterpret_cast<const device bfloat*>(b.qs__op_kv);
            const device bfloat* in_row = kv + size_t(meta.x) * size_t(TOTAL_DIM) + size_t(gh) * size_t(D);
            if (gh >= HKV) {
                run_v_row<D>(in_row, Store::pool_v_row_ptr(b, p, meta.y, gh - HKV, meta.z), lane);
                return;
            }
            run_k_row<true, D, HALF>(b, p, in_row, Store::pool_k_row_ptr(b, p, meta.y, gh, meta.z), lane, t, int(meta.w));
        } else {
            const int b_len = b.qs__op_pos_arr[1];
            if (t >= b_len || gh >= 2 * HKV) return;
            const device bfloat* kv = reinterpret_cast<const device bfloat*>(b.qs__op_kv);
            const device bfloat* in_row = kv + size_t(t) * size_t(TOTAL_DIM) + size_t(gh) * size_t(D);
            if (gh >= HKV) {
                run_v_row<D>(in_row, Store::v_row_ptr(b, p, gh - HKV, b_len, t), lane);
                return;
            }
            run_k_row<false, D, HALF>(b, p, in_row, Store::k_row_ptr(b, p, gh, b_len, t), lane, t, 0);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP
