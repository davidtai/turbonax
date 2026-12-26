// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA S=1 Split-KV Decode Cores (`hd = 256`, `GQA = 8`, `CH = 32`):
//   1. `QsaDecodePartsCore` (`QSA_KERNEL == 7`, `tnx_qsa_decode_parts`, `RATIO_DIV_CH = 1`, L262)
//   2. `QsaDecodeMergeCore` (`QSA_KERNEL == 8`, `tnx_qsa_decode_merge`, ONE core with swappable
//      `QsaDecodeMergeNs65Loader` (L271) and `QsaDecodeMergeNs64Loader` (L759), tied together on
//      the host via single-owner `QsaDecodeSplitPlan`)
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal`, zero direct buffer accesses
// in cores, zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_DECODE_CORE_QKH_HPP
#define QS_QSA_DECODE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_GQA_SERVED
#error "TNX_QSA_GQA_SERVED must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_DECODE_CH
#error "TNX_QSA_DECODE_CH must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_DECODE_NS_64
#error "TNX_QSA_DECODE_NS_64 must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_DECODE_NS_65
#error "TNX_QSA_DECODE_NS_65 must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaDecode cores require HEAD_DIM == 256");
static_assert(TNX_QSA_GQA_SERVED == 8, "QsaDecodePartsCore served graph requires GQA == 8");
static_assert(TNX_QSA_DECODE_CH == 32, "QsaDecodePartsCore served graph requires CH == 32");

namespace qs_qsa_decode_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE float bf_lo(uint w) { return as_type<float>(w << 16); }
static QS_DEVICE QS_FORCEINLINE float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }

struct F32x8 {
    float4 lo;
    float4 hi;
};

static QS_DEVICE QS_FORCEINLINE F32x8 unpack8_f32(uint4 r) {
    return F32x8{
        float4(bf_lo(r.x), bf_hi(r.x), bf_lo(r.y), bf_hi(r.y)),
        float4(bf_lo(r.z), bf_hi(r.z), bf_lo(r.w), bf_hi(r.w))
    };
}

static QS_DEVICE QS_FORCEINLINE float reduce8(float4 lo, float4 hi, ushort lane) {
    const bool b4 = (lane & 16u) != 0u;
    const bool b3 = (lane & 8u) != 0u;
    const bool b2 = (lane & 4u) != 0u;
    const float4 w = float4(
        (b4 ? hi.x : lo.x) + metal::simd_shuffle_xor(b4 ? lo.x : hi.x, ushort(16)),
        (b4 ? hi.y : lo.y) + metal::simd_shuffle_xor(b4 ? lo.y : hi.y, ushort(16)),
        (b4 ? hi.z : lo.z) + metal::simd_shuffle_xor(b4 ? lo.z : hi.z, ushort(16)),
        (b4 ? hi.w : lo.w) + metal::simd_shuffle_xor(b4 ? lo.w : hi.w, ushort(16)));
    const float2 x = float2(
        (b3 ? w.z : w.x) + metal::simd_shuffle_xor(b3 ? w.x : w.z, ushort(8)),
        (b3 ? w.w : w.y) + metal::simd_shuffle_xor(b3 ? w.y : w.w, ushort(8)));
    float y = (b2 ? x.y : x.x) + metal::simd_shuffle_xor(b2 ? x.x : x.y, ushort(4));
    y += metal::simd_shuffle_xor(y, ushort(1));
    return y + metal::simd_shuffle_xor(y, ushort(2));
}
static QS_DEVICE QS_FORCEINLINE int nth_set_bit16(uint msk, int ai) {
    if (ai < 0) return -1;
    uint m = msk & 0xffffu;
    int idx = 0;
    int c = (int)metal::popcount(m & 0x00ffu);
    if (ai >= c) { ai -= c; idx += 8; m >>= 8; }
    c = (int)metal::popcount(m & 0x000fu);
    if (ai >= c) { ai -= c; idx += 4; m >>= 4; }
    c = (int)metal::popcount(m & 0x0003u);
    if (ai >= c) { ai -= c; idx += 2; m >>= 2; }
    c = (int)(m & 1u);
    if (ai >= c) { ai -= c; idx += 1; m >>= 1; }
    return ((m & 1u) != 0u && ai == 0) ? idx : -1;
}
#endif

} // namespace qs_qsa_decode_detail

namespace qs_hooks {

// ── 1. Hooks for `QsaDecodePartsCore` ────────────────────────────────────────

struct QsaDecodeKvBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasTree = false;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;
    QS_STATIC_CONSTEXPR int kCh = TNX_QSA_DECODE_CH;
    QS_STATIC_CONSTEXPR int kRatioDivCh = 1;

    static QS_DEVICE QS_FORCEINLINE int row_idx_z(qs_u32) { return 0; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool row_oob(QS_PARAM_REF(Params), int) { return false; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE int resolve_k_len(QS_PARAM_REF(Params) p, int) { return (int)p.qs__op_k_len; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long bl_row_base(QS_PARAM_REF(Params), int) { return 0l; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long q_row_off(QS_PARAM_REF(Params), int) { return 0l; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool q_row_vec_ok(QS_PARAM_REF(Params)) { return true; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long out_row_idx(QS_PARAM_REF(Params), int, int head, int NS, int split) {
        return (long)head * (long)NS + (long)split;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_block(QS_CONST_REF(Bindings) b, long idx) {
        return reinterpret_cast<const device int*>(b.qs__op_blocks)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_qsa_decode_detail::F32x8 load_q_vec8(
        QS_CONST_REF(Bindings) b,
        long q_base,
        long q_s3,
        bool q_vec,
        ushort lane
    ) {
        const device bfloat* q = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        if (q_vec) {
            return ::qs_qsa_decode_detail::unpack8_f32(*(reinterpret_cast<const device uint4*>(q + q_base) + lane));
        }
        const long l0 = (long)(lane * 8u);
        return ::qs_qsa_decode_detail::F32x8{
            float4(
                float(q[q_base + (l0 + 0l) * q_s3]), float(q[q_base + (l0 + 1l) * q_s3]),
                float(q[q_base + (l0 + 2l) * q_s3]), float(q[q_base + (l0 + 3l) * q_s3])),
            float4(
                float(q[q_base + (l0 + 4l) * q_s3]), float(q[q_base + (l0 + 5l) * q_s3]),
                float(q[q_base + (l0 + 6l) * q_s3]), float(q[q_base + (l0 + 7l) * q_s3]))
        };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_vec_fast(
        QS_CONST_REF(Bindings) b, long k_base, int pos, long k_s2, ushort lane
    ) {
        const device bfloat* k = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        return *(reinterpret_cast<const device uint4*>(k + k_base + (long)pos * k_s2) + lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_vec_fast(
        QS_CONST_REF(Bindings) b, long v_base, int pos, long v_s2, ushort lane
    ) {
        const device bfloat* v = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        return *(reinterpret_cast<const device uint4*>(v + v_base + (long)pos * v_s2) + lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_pack8(
        QS_CONST_REF(Bindings) b,
        long k_base,
        int pos,
        long k_s2,
        long k_s3,
        bool k_vec,
        ushort lane
    ) {
        const device bfloat* k = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        const long rb_k = k_base + (long)pos * k_s2;
        if (k_vec) {
            return *(reinterpret_cast<const device uint4*>(k + rb_k) + lane);
        }
        const long l0 = (long)(lane * 8u);
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(k[rb_k + (l0 + 0l) * k_s3], k[rb_k + (l0 + 1l) * k_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(k[rb_k + (l0 + 2l) * k_s3], k[rb_k + (l0 + 3l) * k_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(k[rb_k + (l0 + 4l) * k_s3], k[rb_k + (l0 + 5l) * k_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(k[rb_k + (l0 + 6l) * k_s3], k[rb_k + (l0 + 7l) * k_s3])));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_pack8(
        QS_CONST_REF(Bindings) b,
        long v_base,
        int pos,
        long v_s2,
        long v_s3,
        bool v_vec,
        ushort lane
    ) {
        const device bfloat* v = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        const long rb_v = v_base + (long)pos * v_s2;
        if (v_vec) {
            return *(reinterpret_cast<const device uint4*>(v + rb_v) + lane);
        }
        const long l0 = (long)(lane * 8u);
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(v[rb_v + (l0 + 0l) * v_s3], v[rb_v + (l0 + 1l) * v_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(v[rb_v + (l0 + 2l) * v_s3], v[rb_v + (l0 + 3l) * v_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(v[rb_v + (l0 + 4l) * v_s3], v[rb_v + (l0 + 5l) * v_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(v[rb_v + (l0 + 6l) * v_s3], v[rb_v + (l0 + 7l) * v_s3])));
    }
#endif
};

// Batched linear-verify loader (`grid.z = M`, `1 <= M <= 8`): row `r` sees causal
// `kL = p.qs__op_k_len + r` and reads its own `[1, M, KB]` block row and `[1, hq, M, 256]` Q row,
// matching sequential `M=1` `QsaDecodeParts` + `QsaDecodeMerge` at 0-ULP while leaving `M=1` AIR untouched.
struct QsaDecodeKvBf16BatchedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasTree = false;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;
    QS_STATIC_CONSTEXPR int kCh = TNX_QSA_DECODE_CH;
    QS_STATIC_CONSTEXPR int kRatioDivCh = 1;

    static QS_DEVICE QS_FORCEINLINE int row_idx_z(qs_u32 bz) { return (int)bz; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool row_oob(QS_PARAM_REF(Params) p, int row) {
        return row >= (int)p.qs__op_m_rows;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE int resolve_k_len(QS_PARAM_REF(Params) p, int row) {
        return (int)p.qs__op_k_len + row;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long bl_row_base(QS_PARAM_REF(Params) p, int row) {
        return (long)row * (long)p.qs__op_bl_s1;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long q_row_off(QS_PARAM_REF(Params) p, int row) {
        return (long)row * (long)p.qs__op_q_s2;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool q_row_vec_ok(QS_PARAM_REF(Params) p) {
        return (((long)p.qs__op_q_s2) & 7l) == 0l;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long out_row_idx(QS_PARAM_REF(Params) p, int row, int head, int NS, int split) {
        return ((long)row * (long)p.qs__op_hq + (long)head) * (long)NS + (long)split;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return QsaDecodeKvBf16Loader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_block(QS_CONST_REF(Bindings) b, long idx) {
        return QsaDecodeKvBf16Loader::load_block(b, idx);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_qsa_decode_detail::F32x8 load_q_vec8(
        QS_CONST_REF(Bindings) b, long q_base, long q_s3, bool q_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_q_vec8(b, q_base, q_s3, q_vec, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_vec_fast(
        QS_CONST_REF(Bindings) b, long k_base, int pos, long k_s2, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_k_vec_fast(b, k_base, pos, k_s2, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_vec_fast(
        QS_CONST_REF(Bindings) b, long v_base, int pos, long v_s2, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_v_vec_fast(b, v_base, pos, v_s2, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_pack8(
        QS_CONST_REF(Bindings) b, long k_base, int pos, long k_s2, long k_s3, bool k_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_k_pack8(b, k_base, pos, k_s2, k_s3, k_vec, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_pack8(
        QS_CONST_REF(Bindings) b, long v_base, int pos, long v_s2, long v_s3, bool v_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_v_pack8(b, v_base, pos, v_s2, v_s3, v_vec, lane);
    }
#endif
};

// Batched tree/linear separate-KV verify loader (`grid.z = M`, `2 <= M <= 8`):
// reads immutable history `(k, v)` (`[0..p0)`) and separate candidate `(nk, nv)` (`[0..nk_len)`)
// with per-row ancestor mask `ancb[row]` (`tree_mode != 0`) and extra-block mapping (`nb_blk_limit > 0`).
// Output partial layout matches `QsaDecodeKvBf16BatchedLoader` (`[M, hq, 65, 256]`) so
// `QsaDecodeMergeNs65BatchedLoader` is reused unchanged, and `M = 1` AIR stays untouched.
struct QsaDecodeKvBf16TreeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasTree = true;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;
    QS_STATIC_CONSTEXPR int kCh = TNX_QSA_DECODE_CH;
    QS_STATIC_CONSTEXPR int kRatioDivCh = 1;

    static QS_DEVICE QS_FORCEINLINE int row_idx_z(qs_u32 bz) { return (int)bz; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool row_oob(QS_PARAM_REF(Params) p, int row) {
        return row >= (int)p.qs__op_m_rows;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long bl_row_base(QS_PARAM_REF(Params) p, int row) {
        return (long)row * (long)p.qs__op_bl_s1;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long q_row_off(QS_PARAM_REF(Params) p, int row) {
        return (long)row * (long)p.qs__op_q_s2;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool q_row_vec_ok(QS_PARAM_REF(Params) p) {
        return (((long)p.qs__op_q_s2) & 7l) == 0l;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long out_row_idx(QS_PARAM_REF(Params) p, int row, int head, int NS, int split) {
        return ((long)row * (long)p.qs__op_hq + (long)head) * (long)NS + (long)split;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return QsaDecodeKvBf16Loader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_block(QS_CONST_REF(Bindings) b, long idx) {
        return QsaDecodeKvBf16Loader::load_block(b, idx);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_anc_mask(QS_CONST_REF(Bindings) b, int row) {
        return reinterpret_cast<const device uint*>(b.qs__op_ancb)[row];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_qsa_decode_detail::F32x8 load_q_vec8(
        QS_CONST_REF(Bindings) b, long q_base, long q_s3, bool q_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_q_vec8(b, q_base, q_s3, q_vec, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_vec_fast(
        QS_CONST_REF(Bindings) b, long k_base, int pos, long k_s2, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_k_vec_fast(b, k_base, pos, k_s2, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_vec_fast(
        QS_CONST_REF(Bindings) b, long v_base, int pos, long v_s2, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_v_vec_fast(b, v_base, pos, v_s2, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nk_vec_fast(
        QS_CONST_REF(Bindings) b, long nk_base, int pos, long nk_s2, ushort lane
    ) {
        const device bfloat* nk = reinterpret_cast<const device bfloat*>(b.qs__op_nk);
        return *(reinterpret_cast<const device uint4*>(nk + nk_base + (long)pos * nk_s2) + lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nv_vec_fast(
        QS_CONST_REF(Bindings) b, long nv_base, int pos, long nv_s2, ushort lane
    ) {
        const device bfloat* nv = reinterpret_cast<const device bfloat*>(b.qs__op_nv);
        return *(reinterpret_cast<const device uint4*>(nv + nv_base + (long)pos * nv_s2) + lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_pack8(
        QS_CONST_REF(Bindings) b, long k_base, int pos, long k_s2, long k_s3, bool k_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_k_pack8(b, k_base, pos, k_s2, k_s3, k_vec, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_pack8(
        QS_CONST_REF(Bindings) b, long v_base, int pos, long v_s2, long v_s3, bool v_vec, ushort lane
    ) {
        return QsaDecodeKvBf16Loader::load_v_pack8(b, v_base, pos, v_s2, v_s3, v_vec, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nk_pack8(
        QS_CONST_REF(Bindings) b, long nk_base, int pos, long nk_s2, long nk_s3, bool nk_vec, ushort lane
    ) {
        const device bfloat* nk = reinterpret_cast<const device bfloat*>(b.qs__op_nk);
        const long rb = nk_base + (long)pos * nk_s2;
        if (nk_vec) return *(reinterpret_cast<const device uint4*>(nk + rb) + lane);
        const long l0 = (long)(lane * 8u);
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(nk[rb + (l0 + 0l) * nk_s3], nk[rb + (l0 + 1l) * nk_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nk[rb + (l0 + 2l) * nk_s3], nk[rb + (l0 + 3l) * nk_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nk[rb + (l0 + 4l) * nk_s3], nk[rb + (l0 + 5l) * nk_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nk[rb + (l0 + 6l) * nk_s3], nk[rb + (l0 + 7l) * nk_s3])));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nv_pack8(
        QS_CONST_REF(Bindings) b, long nv_base, int pos, long nv_s2, long nv_s3, bool nv_vec, ushort lane
    ) {
        const device bfloat* nv = reinterpret_cast<const device bfloat*>(b.qs__op_nv);
        const long rb = nv_base + (long)pos * nv_s2;
        if (nv_vec) return *(reinterpret_cast<const device uint4*>(nv + rb) + lane);
        const long l0 = (long)(lane * 8u);
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(nv[rb + (l0 + 0l) * nv_s3], nv[rb + (l0 + 1l) * nv_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nv[rb + (l0 + 2l) * nv_s3], nv[rb + (l0 + 3l) * nv_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nv[rb + (l0 + 4l) * nv_s3], nv[rb + (l0 + 5l) * nv_s3])),
            as_type<uint>(metal::vec<bfloat, 2>(nv[rb + (l0 + 6l) * nv_s3], nv[rb + (l0 + 7l) * nv_s3])));
    }
#endif
};

struct QsaDecodePartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pacc[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_partial(
        QS_CONST_REF(Bindings) b,
        long row_out,
        ushort lane,
        float4 acc_lo,
        float4 acc_hi,
        float m_acc,
        float l_acc
    ) {
        device float* pacc = reinterpret_cast<device float*>(b.qs__op_pacc);
        device float* pml = reinterpret_cast<device float*>(b.qs__op_pml);
        device float* pa = pacc + row_out * 256l + (long)lane * 8l;
        *reinterpret_cast<device float4*>(pa) = acc_lo;
        *reinterpret_cast<device float4*>(pa + 4) = acc_hi;
        if (lane == 0u) {
            pml[row_out * 2l] = (l_acc > 0.0f) ? m_acc : -INFINITY;
            pml[row_out * 2l + 1l] = l_acc;
        }
    }
#endif
};

// ── 2. Hooks for `QsaDecodeMergeCore` (swappable NS=65 / NS=64) ──────────────

#define QS_DEFINE_QSA_DECODE_MERGE_LOADER(NAME, NS_VAL) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    QS_STATIC_CONSTEXPR int kNs = (NS_VAL); \
    static QS_DEVICE QS_FORCEINLINE int row_idx_y(qs_u32) { return 0; } \
    template <typename Params> \
    static QS_DEVICE QS_FORCEINLINE bool row_oob(QS_PARAM_REF(Params), int) { return false; } \
    template <typename Params> \
    static QS_DEVICE QS_FORCEINLINE int slot_idx(QS_PARAM_REF(Params), int head, int) { return head; } \
    template <typename Params> \
    static QS_DEVICE QS_FORCEINLINE long out_elem_idx(QS_PARAM_REF(Params), int head, int, int d) { \
        return (long)head * 256l + (long)d; \
    } \
    static QS_DEVICE QS_FORCEINLINE bool skip_zero_tail(int, float) { return false; } \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_pacc[(size_t)ctx.col_idx]; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float load_pml(QS_CONST_REF(Bindings) b, long idx) { \
        return reinterpret_cast<const device float*>(b.qs__op_pml)[idx]; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* pacc_col_ptr( \
        QS_CONST_REF(Bindings) b, int slot, int d \
    ) { \
        return reinterpret_cast<const device float*>(b.qs__op_pacc) + (long)slot * (long)kNs * 256l + (long)d; \
    } \
}

QS_DEFINE_QSA_DECODE_MERGE_LOADER(QsaDecodeMergeNs65Loader, TNX_QSA_DECODE_NS_65);
QS_DEFINE_QSA_DECODE_MERGE_LOADER(QsaDecodeMergeNs64Loader, TNX_QSA_DECODE_NS_64);
#undef QS_DEFINE_QSA_DECODE_MERGE_LOADER

// Batched merge loader (`grid = (hq, M, 1)`, `NS = 65`): merges `pacc[M, hq, 65, 256]` into
// `out[1, hq, M, 256]`, skipping split 64 when `w == 0.0f` so `tail == 0` is 0-ULP bit-exact with `NS = 64`.
struct QsaDecodeMergeNs65BatchedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kNs = TNX_QSA_DECODE_NS_65;
    static QS_DEVICE QS_FORCEINLINE int row_idx_y(qs_u32 by) { return (int)by; }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE bool row_oob(QS_PARAM_REF(Params) p, int row) {
        return row >= (int)p.qs__op_m_rows;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE int slot_idx(QS_PARAM_REF(Params) p, int head, int row) {
        return row * (int)p.qs__op_hq + head;
    }
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE long out_elem_idx(QS_PARAM_REF(Params) p, int head, int row, int d) {
        return ((long)head * (long)p.qs__op_m_rows + (long)row) * 256l + (long)d;
    }
    static QS_DEVICE QS_FORCEINLINE bool skip_zero_tail(int j, float w) {
        return (j == 64) && (w == 0.0f);
    }
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return QsaDecodeMergeNs65Loader::apply(ctx);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_pml(QS_CONST_REF(Bindings) b, long idx) {
        return QsaDecodeMergeNs65Loader::load_pml(b, idx);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pacc_col_ptr(
        QS_CONST_REF(Bindings) b, int slot, int d
    ) {
        return QsaDecodeMergeNs65Loader::pacc_col_ptr(b, slot, d);
    }
};

struct QsaDecodeMergeBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_elem(
        QS_CONST_REF(Bindings) b, long idx, float val
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_out)[idx] = bfloat(val);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Grid: `(ns, hkv, 1)`, TG: `(256, 1, 1)` (8 SGs = GQA heads), `smem = 0`.
struct QsaDecodePartsCore {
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
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int GQA = Loader::kGqa;
        constexpr int CH = Loader::kCh;
        constexpr int RATIO_DIV_CH = Loader::kRatioDivCh;

        const int row = Loader::row_idx_z(QS_BLOCK_IDX_Z());
        if (Loader::row_oob(p, row)) return;

        const int ratio_v = (int)p.qs__op_ratio;
        const int KB = (int)p.qs__op_kb;
        const float scale_log2e = p.qs__op_scale * 1.44269504088896340736f;
        const int NS = (int)p.qs__op_ns;

        const int split = (int)QS_BLOCK_IDX_X();
        const int hk = (int)QS_BLOCK_IDX_Y();
        const ushort lane = (ushort)QS_HW_LANE_ID();
        const int head = hk * GQA + (int)QS_HW_WARP_ID();

        const long bl_base = Loader::bl_row_base(p, row);
        const long bl_s2 = (long)p.qs__op_bl_s2;
        int lo_b = 0;
        int hi_b = KB;
        while (lo_b < hi_b) {
            const int mid_b = (lo_b + hi_b) >> 1;
            if (Loader::load_block(b, bl_base + (long)mid_b * bl_s2) != 0x7fffffff) {
                lo_b = mid_b + 1;
            } else {
                hi_b = mid_b;
            }
        }
        const int nsel = lo_b;
        const int sel_len = nsel * ratio_v;

        const long q_s1 = (long)p.qs__op_q_s1;
        const long q_s3 = (long)p.qs__op_q_s3;
        const long k_s1 = (long)p.qs__op_k_s1;
        const long k_s2 = (long)p.qs__op_k_s2;
        const long k_s3 = (long)p.qs__op_k_s3;
        const long v_s1 = (long)p.qs__op_v_s1;
        const long v_s2 = (long)p.qs__op_v_s2;
        const long v_s3 = (long)p.qs__op_v_s3;

        const long q_base = (long)head * q_s1 + Loader::q_row_off(p, row);
        const long k_base = (long)hk * k_s1;
        const long v_base = (long)hk * v_s1;
        const bool q_vec = ((reinterpret_cast<ulong>(b.qs__op_q) & 15ul) == 0ul) && (q_s3 == 1l) && ((q_s1 & 7l) == 0l) && Loader::q_row_vec_ok(p);
        const bool k_vec = ((reinterpret_cast<ulong>(b.qs__op_k) & 15ul) == 0ul) && (k_s3 == 1l) && ((k_s1 & 7l) == 0l) && ((k_s2 & 7l) == 0l);
        const bool v_vec = ((reinterpret_cast<ulong>(b.qs__op_v) & 15ul) == 0ul) && (v_s3 == 1l) && ((v_s1 & 7l) == 0l) && ((v_s2 & 7l) == 0l);

        const ::qs_qsa_decode_detail::F32x8 q_raw = Loader::load_q_vec8(b, q_base, q_s3, q_vec, lane);
        const float4 qf_lo = q_raw.lo * scale_log2e;
        const float4 qf_hi = q_raw.hi * scale_log2e;

        float m_acc = -3.0e38f;
        float l_acc = 0.0f;
        float4 acc_lo = float4(0.0f);
        float4 acc_hi = float4(0.0f);
        bool poison =
            qs_is_nonfinite_f32(qf_lo.x) | qs_is_nonfinite_f32(qf_lo.y) |
            qs_is_nonfinite_f32(qf_lo.z) | qs_is_nonfinite_f32(qf_lo.w) |
            qs_is_nonfinite_f32(qf_hi.x) | qs_is_nonfinite_f32(qf_hi.y) |
            qs_is_nonfinite_f32(qf_hi.z) | qs_is_nonfinite_f32(qf_hi.w);

        if constexpr (!Loader::kHasTree) {
        const int kL = Loader::resolve_k_len(p, row);
        const int complete = (kL > 0) ? (kL / ratio_v) : 0;
        const int tail_start = complete * ratio_v;
        const int L = sel_len + (kL - tail_start);
        const int j_lo = split * CH;
        const int j_hi = metal::min(j_lo + CH, L);

        if (j_lo < j_hi) {
            // Fast path for served `RATIO == 4` and 16B-aligned contiguous KV (`k_vec && v_vec`):
            // eliminates 128 dead strided scalar loads and 64 runtime integer divisions per split
            // while keeping 0-ULP bit-exact arithmetic with verbatim v1.
            if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec) {
                const int blk_base = j_lo >> 2;
                int bp0 = ((blk_base + 0) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 0) * bl_s2) * 4) : 0;
                int bp1 = ((blk_base + 1) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 1) * bl_s2) * 4) : 0;
                int bp2 = ((blk_base + 2) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 2) * bl_s2) * 4) : 0;
                int bp3 = ((blk_base + 3) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 3) * bl_s2) * 4) : 0;
                int bp4 = ((blk_base + 4) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 4) * bl_s2) * 4) : 0;
                int bp5 = ((blk_base + 5) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 5) * bl_s2) * 4) : 0;
                int bp6 = ((blk_base + 6) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 6) * bl_s2) * 4) : 0;
                int bp7 = ((blk_base + 7) * 4 < sel_len) ? (Loader::load_block(b, bl_base + (long)(blk_base + 7) * bl_s2) * 4) : 0;

                for (int bi = 0; bi < CH / 8; ++bi) {
                    const int jb = j_lo + bi * 8;
                    if (jb >= j_hi) break;
                    const int b_lo = (bi == 0) ? bp0 : (bi == 1) ? bp2 : (bi == 2) ? bp4 : bp6;
                    const int b_hi = (bi == 0) ? bp1 : (bi == 1) ? bp3 : (bi == 2) ? bp5 : bp7;
                    uint4 kr0 = uint4(0u), kr1 = uint4(0u), kr2 = uint4(0u), kr3 = uint4(0u);
                    uint4 kr4 = uint4(0u), kr5 = uint4(0u), kr6 = uint4(0u), kr7 = uint4(0u);
                    uint4 vr0 = uint4(0u), vr1 = uint4(0u), vr2 = uint4(0u), vr3 = uint4(0u);
                    uint4 vr4 = uint4(0u), vr5 = uint4(0u), vr6 = uint4(0u), vr7 = uint4(0u);
                    uint tok_mask = 0u;
                    auto load_fast = [&](int i, int blk_off, thread uint4& k_out, thread uint4& v_out) __attribute__((always_inline)) {
                        const int j = jb + i;
                        if (j < j_hi) {
                            const int pos_raw = (j < sel_len) ? (blk_off + (i & 3)) : (tail_start + (j - sel_len));
                            if (pos_raw >= 0 && pos_raw < kL) tok_mask |= (1u << (uint)i);
                            const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
                            k_out = Loader::load_k_vec_fast(b, k_base, pos, k_s2, lane);
                            v_out = Loader::load_v_vec_fast(b, v_base, pos, v_s2, lane);
                        }
                    };
                    load_fast(0, b_lo, kr0, vr0); load_fast(1, b_lo, kr1, vr1);
                    load_fast(2, b_lo, kr2, vr2); load_fast(3, b_lo, kr3, vr3);
                    load_fast(4, b_hi, kr4, vr4); load_fast(5, b_hi, kr5, vr5);
                    load_fast(6, b_hi, kr6, vr6); load_fast(7, b_hi, kr7, vr7);

                    auto dot_k = [&](uint4 kr_v) __attribute__((always_inline)) -> float {
                        const ::qs_qsa_decode_detail::F32x8 kf = ::qs_qsa_decode_detail::unpack8_f32(kr_v);
                        float a0 = qf_lo.x * kf.lo.x, a1 = qf_lo.y * kf.lo.y;
                        a0 = metal::fma(qf_lo.z, kf.lo.z, a0); a1 = metal::fma(qf_lo.w, kf.lo.w, a1);
                        a0 = metal::fma(qf_hi.x, kf.hi.x, a0); a1 = metal::fma(qf_hi.y, kf.hi.y, a1);
                        a0 = metal::fma(qf_hi.z, kf.hi.z, a0); a1 = metal::fma(qf_hi.w, kf.hi.w, a1);
                        return a0 + a1;
                    };
                    const float4 part_lo = float4(dot_k(kr0), dot_k(kr1), dot_k(kr2), dot_k(kr3));
                    const float4 part_hi = float4(dot_k(kr4), dot_k(kr5), dot_k(kr6), dot_k(kr7));
                    const float total = ::qs_qsa_decode_detail::reduce8(part_lo, part_hi, lane);
                    const uint slot_idx = (uint)(lane >> 2u);
                    const bool lane_valid = (((tok_mask >> slot_idx) & 1u) != 0u) && (jb + (int)slot_idx < j_hi);
                    const float y = lane_valid ? total : -INFINITY;
                    poison |= (lane_valid & qs_is_nonfinite_f32(y));
                    float bm = metal::max(y, metal::simd_shuffle_xor(y, ushort(4)));
                    bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(8)));
                    bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(16)));
                    const float m_new = metal::max(m_acc, bm);
                    const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
                    const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                    float lb = p_wt + metal::simd_shuffle_xor(p_wt, ushort(4));
                    lb += metal::simd_shuffle_xor(lb, ushort(8));
                    lb += metal::simd_shuffle_xor(lb, ushort(16));
                    l_acc = l_acc * factor + lb;
                    m_acc = m_new;
                    acc_lo *= factor;
                    acc_hi *= factor;
                    auto accum_v = [&](int i, uint4 vr_v) __attribute__((always_inline)) {
                        const ::qs_qsa_decode_detail::F32x8 vf = ::qs_qsa_decode_detail::unpack8_f32(vr_v);
                        const float pi = metal::simd_shuffle(p_wt, ushort(4 * i));
                        acc_lo = metal::fma(float4(pi), vf.lo, acc_lo);
                        acc_hi = metal::fma(float4(pi), vf.hi, acc_hi);
                    };
                    accum_v(0, vr0); accum_v(1, vr1); accum_v(2, vr2); accum_v(3, vr3);
                    accum_v(4, vr4); accum_v(5, vr5); accum_v(6, vr6); accum_v(7, vr7);
                }
            } else {
                // General strided / non-4-ratio fallback (0 stack allocas, compact loop).
                for (int bi = 0; bi < CH / 8; ++bi) {
                    const int jb = j_lo + bi * 8;
                    if (jb >= j_hi) break;
                    uint tok_mask = 0u;
                    float4 part_lo = float4(0.0f);
                    float4 part_hi = float4(0.0f);
                    auto resolve_pos = [&](int i, thread bool& ok_out) __attribute__((always_inline)) -> int {
                        const int j = jb + i;
                        if (j >= j_hi) {
                            ok_out = false;
                            return -1;
                        }
                        int pos_raw = 0;
                        if (j < sel_len) {
                            const int blk_idx = j / ratio_v;
                            pos_raw = Loader::load_block(b, bl_base + (long)blk_idx * bl_s2) * ratio_v + (j - blk_idx * ratio_v);
                        } else {
                            pos_raw = tail_start + (j - sel_len);
                        }
                        ok_out = (pos_raw >= 0 && pos_raw < kL);
                        return (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
                    };
                    for (int i = 0; i < 8; ++i) {
                        bool ok_i = false;
                        const int pos = resolve_pos(i, ok_i);
                        uint4 kr_v = uint4(0u);
                        if (jb + i < j_hi) {
                            if (ok_i) tok_mask |= (1u << (uint)i);
                            kr_v = Loader::load_k_pack8(b, k_base, pos, k_s2, k_s3, k_vec, lane);
                        }
                        const ::qs_qsa_decode_detail::F32x8 kf = ::qs_qsa_decode_detail::unpack8_f32(kr_v);
                        float a0 = qf_lo.x * kf.lo.x, a1 = qf_lo.y * kf.lo.y;
                        a0 = metal::fma(qf_lo.z, kf.lo.z, a0); a1 = metal::fma(qf_lo.w, kf.lo.w, a1);
                        a0 = metal::fma(qf_hi.x, kf.hi.x, a0); a1 = metal::fma(qf_hi.y, kf.hi.y, a1);
                        a0 = metal::fma(qf_hi.z, kf.hi.z, a0); a1 = metal::fma(qf_hi.w, kf.hi.w, a1);
                        const float d_val = a0 + a1;
                        if (i < 4) part_lo[i] = d_val; else part_hi[i - 4] = d_val;
                    }
                    const float total = ::qs_qsa_decode_detail::reduce8(part_lo, part_hi, lane);
                    const uint slot_idx = (uint)(lane >> 2u);
                    const bool lane_valid = (((tok_mask >> slot_idx) & 1u) != 0u) && (jb + (int)slot_idx < j_hi);
                    const float y = lane_valid ? total : -INFINITY;
                    poison |= (lane_valid & qs_is_nonfinite_f32(y));
                    float bm = metal::max(y, metal::simd_shuffle_xor(y, ushort(4)));
                    bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(8)));
                    bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(16)));
                    const float m_new = metal::max(m_acc, bm);
                    const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
                    const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                    float lb = p_wt + metal::simd_shuffle_xor(p_wt, ushort(4));
                    lb += metal::simd_shuffle_xor(lb, ushort(8));
                    lb += metal::simd_shuffle_xor(lb, ushort(16));
                    l_acc = l_acc * factor + lb;
                    m_acc = m_new;
                    acc_lo *= factor;
                    acc_hi *= factor;
                    for (int i = 0; i < 8; ++i) {
                        bool ok_i = false;
                        const int pos = resolve_pos(i, ok_i);
                        const uint4 vr_v = (jb + i < j_hi) ? Loader::load_v_pack8(b, v_base, pos, v_s2, v_s3, v_vec, lane) : uint4(0u);
                        const ::qs_qsa_decode_detail::F32x8 vf = ::qs_qsa_decode_detail::unpack8_f32(vr_v);
                        const float pi = metal::simd_shuffle(p_wt, ushort(4 * i));
                        acc_lo = metal::fma(float4(pi), vf.lo, acc_lo);
                        acc_hi = metal::fma(float4(pi), vf.hi, acc_hi);
                    }
                }
            }
        }
        } else {
            const int p0 = (int)p.qs__op_p0;
            const int nk_len = (int)p.qs__op_nk_len;
            const int nb_blk_limit = (int)p.qs__op_nb_blk_limit;
            const int tree_mode = (int)p.qs__op_tree_mode;
            const int hist_complete = (p0 > 0) ? (p0 / ratio_v) : 0;
            const int tail_start_h = hist_complete * ratio_v;
            const int n_htail = (p0 > tail_start_h) ? (p0 - tail_start_h) : 0;

            const uint nk_mask_lim = (nk_len >= 32) ? 0xffffffffu : ((1u << (uint)nk_len) - 1u);
            const uint anc_msk = (tree_mode != 0) ? (Loader::load_anc_mask(b, row) & nk_mask_lim) : 0u;
            const int n_anc_w = (tree_mode != 0) ? (int)metal::popcount(anc_msk) : 0;
            const int n_extra_node_w = (tree_mode != 0 && nb_blk_limit > 0) ? ((n_htail + n_anc_w) / ratio_v) : 0;
            const int n_anc_tail_off_w = (n_extra_node_w > 0) ? (n_extra_node_w * ratio_v - n_htail) : 0;
            const int n_htail_eff_w = (n_extra_node_w > 0) ? 0 : n_htail;
            const int n_anc_tail_w = (n_anc_w > n_anc_tail_off_w) ? (n_anc_w - n_anc_tail_off_w) : 0;

            const int tok_end_lin = metal::min(p0 + row + 1, p0 + nk_len);
            const int complete_lin = (tok_end_lin > 0) ? (tok_end_lin / ratio_v) : 0;
            const int tail_start_lin = complete_lin * ratio_v;
            const int ntail_lin = (tok_end_lin > tail_start_lin) ? (tok_end_lin - tail_start_lin) : 0;

            const int L = (tree_mode != 0)
                ? (sel_len + n_htail_eff_w + n_anc_tail_w)
                : ((tok_end_lin > 0) ? (sel_len + ntail_lin) : 0);
            const int j_lo = split * CH;
            const int j_hi = metal::min(j_lo + CH, L);

            const long nk_s1 = (long)p.qs__op_nk_s1;
            const long nk_s2 = (long)p.qs__op_nk_s2;
            const long nk_s3 = (long)p.qs__op_nk_s3;
            const long nv_s1 = (long)p.qs__op_nv_s1;
            const long nv_s2 = (long)p.qs__op_nv_s2;
            const long nv_s3 = (long)p.qs__op_nv_s3;
            const long nk_base = (long)hk * nk_s1;
            const long nv_base = (long)hk * nv_s1;
            const bool nk_vec = ((reinterpret_cast<ulong>(b.qs__op_nk) & 15ul) == 0ul) && (nk_s3 == 1l) && ((nk_s1 & 7l) == 0l) && ((nk_s2 & 7l) == 0l);
            const bool nv_vec = ((reinterpret_cast<ulong>(b.qs__op_nv) & 15ul) == 0ul) && (nv_s3 == 1l) && ((nv_s1 & 7l) == 0l) && ((nv_s2 & 7l) == 0l);

            auto resolve_tree_token = [&](int j, int b_id_hint, bool has_hint, thread bool& is_cand_out, thread bool& ok_out) __attribute__((always_inline)) -> int {
                is_cand_out = false;
                ok_out = false;
                if (j >= j_hi) return 0;
                if (tree_mode != 0) {
                    if (j < sel_len) {
                        const int blk_idx = j / ratio_v;
                        const int r_in_b = j - blk_idx * ratio_v;
                        const int b_id = has_hint ? b_id_hint : Loader::load_block(b, bl_base + (long)blk_idx * bl_s2);
                        if (nb_blk_limit > 0 && b_id >= hist_complete) {
                            if (b_id < hist_complete + n_extra_node_w && b_id < nb_blk_limit) {
                                const int slot = (b_id - hist_complete) * ratio_v + r_in_b;
                                if (slot < n_htail) {
                                    const int pos_h = tail_start_h + slot;
                                    ok_out = (pos_h >= 0 && pos_h < p0);
                                    return (p0 > 0) ? metal::clamp(pos_h, 0, p0 - 1) : 0;
                                } else {
                                    const int ai = slot - n_htail;
                                    const int u = ::qs_qsa_decode_detail::nth_set_bit16(anc_msk, ai);
                                    is_cand_out = true;
                                    ok_out = (u >= 0 && u < nk_len);
                                    return (nk_len > 0) ? metal::clamp(u, 0, nk_len - 1) : 0;
                                }
                            }
                            return 0;
                        }
                        const int pos_h = b_id * ratio_v + r_in_b;
                        ok_out = (b_id >= 0 && pos_h >= 0 && pos_h < p0);
                        return (p0 > 0) ? metal::clamp(pos_h, 0, p0 - 1) : 0;
                    } else if (j < sel_len + n_htail_eff_w) {
                        const int pos_h = tail_start_h + (j - sel_len);
                        ok_out = (pos_h >= 0 && pos_h < p0);
                        return (p0 > 0) ? metal::clamp(pos_h, 0, p0 - 1) : 0;
                    } else {
                        const int ai = n_anc_tail_off_w + (j - sel_len - n_htail_eff_w);
                        const int u = ::qs_qsa_decode_detail::nth_set_bit16(anc_msk, ai);
                        is_cand_out = true;
                        ok_out = (u >= 0 && u < nk_len);
                        return (nk_len > 0) ? metal::clamp(u, 0, nk_len - 1) : 0;
                    }
                } else {
                    int pos_raw = -1;
                    bool b_ok = true;
                    if (j < sel_len) {
                        const int blk_idx = j / ratio_v;
                        const int b_id = has_hint ? b_id_hint : Loader::load_block(b, bl_base + (long)blk_idx * bl_s2);
                        b_ok = (b_id >= 0) && (b_id < nb_blk_limit);
                        pos_raw = b_id * ratio_v + (j - blk_idx * ratio_v);
                    } else {
                        pos_raw = tail_start_lin + (j - sel_len);
                    }
                    ok_out = b_ok && (pos_raw >= 0 && pos_raw < tok_end_lin);
                    if (pos_raw >= p0) {
                        is_cand_out = true;
                        const int u = pos_raw - p0;
                        return (nk_len > 0) ? metal::clamp(u, 0, nk_len - 1) : 0;
                    }
                    return (p0 > 0) ? metal::clamp(pos_raw, 0, p0 - 1) : 0;
                }
            };

            if (j_lo < j_hi) {
                if (RATIO_DIV_CH != 0 && ratio_v == 4 && k_vec && v_vec && nk_vec && nv_vec) {
                    const int blk_base = j_lo >> 2;
                    const int b0 = ((blk_base + 0) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 0) * bl_s2) : -1;
                    const int b1 = ((blk_base + 1) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 1) * bl_s2) : -1;
                    const int b2 = ((blk_base + 2) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 2) * bl_s2) : -1;
                    const int b3 = ((blk_base + 3) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 3) * bl_s2) : -1;
                    const int b4 = ((blk_base + 4) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 4) * bl_s2) : -1;
                    const int b5 = ((blk_base + 5) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 5) * bl_s2) : -1;
                    const int b6 = ((blk_base + 6) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 6) * bl_s2) : -1;
                    const int b7 = ((blk_base + 7) * 4 < sel_len) ? Loader::load_block(b, bl_base + (long)(blk_base + 7) * bl_s2) : -1;

                    const bool all_hist = (j_hi <= sel_len) &&
                        ((j_lo + 0  >= j_hi) || (b0 >= 0 && b0 < hist_complete)) &&
                        ((j_lo + 4  >= j_hi) || (b1 >= 0 && b1 < hist_complete)) &&
                        ((j_lo + 8  >= j_hi) || (b2 >= 0 && b2 < hist_complete)) &&
                        ((j_lo + 12 >= j_hi) || (b3 >= 0 && b3 < hist_complete)) &&
                        ((j_lo + 16 >= j_hi) || (b4 >= 0 && b4 < hist_complete)) &&
                        ((j_lo + 20 >= j_hi) || (b5 >= 0 && b5 < hist_complete)) &&
                        ((j_lo + 24 >= j_hi) || (b6 >= 0 && b6 < hist_complete)) &&
                        ((j_lo + 28 >= j_hi) || (b7 >= 0 && b7 < hist_complete));

                    for (int bi = 0; bi < CH / 8; ++bi) {
                        const int jb = j_lo + bi * 8;
                        if (jb >= j_hi) break;
                        const int id_lo = (bi == 0) ? b0 : (bi == 1) ? b2 : (bi == 2) ? b4 : b6;
                        const int id_hi = (bi == 0) ? b1 : (bi == 1) ? b3 : (bi == 2) ? b5 : b7;
                        uint4 kr0 = uint4(0u), kr1 = uint4(0u), kr2 = uint4(0u), kr3 = uint4(0u);
                        uint4 kr4 = uint4(0u), kr5 = uint4(0u), kr6 = uint4(0u), kr7 = uint4(0u);
                        uint4 vr0 = uint4(0u), vr1 = uint4(0u), vr2 = uint4(0u), vr3 = uint4(0u);
                        uint4 vr4 = uint4(0u), vr5 = uint4(0u), vr6 = uint4(0u), vr7 = uint4(0u);
                        uint tok_mask = 0u;
                        if (all_hist) {
                            const int off_lo = id_lo * 4;
                            const int off_hi = id_hi * 4;
                            auto load_hist = [&](int i, int blk_off, thread uint4& k_out, thread uint4& v_out) __attribute__((always_inline)) {
                                const int j = jb + i;
                                if (j < j_hi) {
                                    tok_mask |= (1u << (uint)i);
                                    const int pos = blk_off + (i & 3);
                                    k_out = Loader::load_k_vec_fast(b, k_base, pos, k_s2, lane);
                                    v_out = Loader::load_v_vec_fast(b, v_base, pos, v_s2, lane);
                                }
                            };
                            load_hist(0, off_lo, kr0, vr0); load_hist(1, off_lo, kr1, vr1);
                            load_hist(2, off_lo, kr2, vr2); load_hist(3, off_lo, kr3, vr3);
                            load_hist(4, off_hi, kr4, vr4); load_hist(5, off_hi, kr5, vr5);
                            load_hist(6, off_hi, kr6, vr6); load_hist(7, off_hi, kr7, vr7);
                        } else {
                            auto load_mixed = [&](int i, int blk_id, thread uint4& k_out, thread uint4& v_out) __attribute__((always_inline)) {
                                const int j = jb + i;
                                if (j < j_hi) {
                                    bool is_cand = false;
                                    bool ok_i = false;
                                    const int idx = resolve_tree_token(j, blk_id, true, is_cand, ok_i);
                                    if (ok_i) tok_mask |= (1u << (uint)i);
                                    if (is_cand) {
                                        k_out = Loader::load_nk_vec_fast(b, nk_base, idx, nk_s2, lane);
                                        v_out = Loader::load_nv_vec_fast(b, nv_base, idx, nv_s2, lane);
                                    } else {
                                        k_out = Loader::load_k_vec_fast(b, k_base, idx, k_s2, lane);
                                        v_out = Loader::load_v_vec_fast(b, v_base, idx, v_s2, lane);
                                    }
                                }
                            };
                            load_mixed(0, id_lo, kr0, vr0); load_mixed(1, id_lo, kr1, vr1);
                            load_mixed(2, id_lo, kr2, vr2); load_mixed(3, id_lo, kr3, vr3);
                            load_mixed(4, id_hi, kr4, vr4); load_mixed(5, id_hi, kr5, vr5);
                            load_mixed(6, id_hi, kr6, vr6); load_mixed(7, id_hi, kr7, vr7);
                        }

                        auto dot_k = [&](uint4 kr_v) __attribute__((always_inline)) -> float {
                            const ::qs_qsa_decode_detail::F32x8 kf = ::qs_qsa_decode_detail::unpack8_f32(kr_v);
                            float a0 = qf_lo.x * kf.lo.x, a1 = qf_lo.y * kf.lo.y;
                            a0 = metal::fma(qf_lo.z, kf.lo.z, a0); a1 = metal::fma(qf_lo.w, kf.lo.w, a1);
                            a0 = metal::fma(qf_hi.x, kf.hi.x, a0); a1 = metal::fma(qf_hi.y, kf.hi.y, a1);
                            a0 = metal::fma(qf_hi.z, kf.hi.z, a0); a1 = metal::fma(qf_hi.w, kf.hi.w, a1);
                            return a0 + a1;
                        };
                        const float4 part_lo = float4(dot_k(kr0), dot_k(kr1), dot_k(kr2), dot_k(kr3));
                        const float4 part_hi = float4(dot_k(kr4), dot_k(kr5), dot_k(kr6), dot_k(kr7));
                        const float total = ::qs_qsa_decode_detail::reduce8(part_lo, part_hi, lane);
                        const uint slot_idx = (uint)(lane >> 2u);
                        const bool lane_valid = (((tok_mask >> slot_idx) & 1u) != 0u) && (jb + (int)slot_idx < j_hi);
                        const float y = lane_valid ? total : -INFINITY;
                        poison |= (lane_valid & qs_is_nonfinite_f32(y));
                        float bm = metal::max(y, metal::simd_shuffle_xor(y, ushort(4)));
                        bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(8)));
                        bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(16)));
                        const float m_new = metal::max(m_acc, bm);
                        const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
                        const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                        float lb = p_wt + metal::simd_shuffle_xor(p_wt, ushort(4));
                        lb += metal::simd_shuffle_xor(lb, ushort(8));
                        lb += metal::simd_shuffle_xor(lb, ushort(16));
                        l_acc = l_acc * factor + lb;
                        m_acc = m_new;
                        acc_lo *= factor;
                        acc_hi *= factor;
                        auto accum_v = [&](int i, uint4 vr_v) __attribute__((always_inline)) {
                            const ::qs_qsa_decode_detail::F32x8 vf = ::qs_qsa_decode_detail::unpack8_f32(vr_v);
                            const float pi = metal::simd_shuffle(p_wt, ushort(4 * i));
                            acc_lo = metal::fma(float4(pi), vf.lo, acc_lo);
                            acc_hi = metal::fma(float4(pi), vf.hi, acc_hi);
                        };
                        accum_v(0, vr0); accum_v(1, vr1); accum_v(2, vr2); accum_v(3, vr3);
                        accum_v(4, vr4); accum_v(5, vr5); accum_v(6, vr6); accum_v(7, vr7);
                    }
                } else {
                    for (int bi = 0; bi < CH / 8; ++bi) {
                        const int jb = j_lo + bi * 8;
                        if (jb >= j_hi) break;
                        uint tok_mask = 0u;
                        float4 part_lo = float4(0.0f);
                        float4 part_hi = float4(0.0f);
                        for (int i = 0; i < 8; ++i) {
                            bool is_cand = false;
                            bool ok_i = false;
                            const int idx = resolve_tree_token(jb + i, -1, false, is_cand, ok_i);
                            uint4 kr_v = uint4(0u);
                            if (jb + i < j_hi) {
                                if (ok_i) tok_mask |= (1u << (uint)i);
                                kr_v = is_cand
                                    ? Loader::load_nk_pack8(b, nk_base, idx, nk_s2, nk_s3, nk_vec, lane)
                                    : Loader::load_k_pack8(b, k_base, idx, k_s2, k_s3, k_vec, lane);
                            }
                            const ::qs_qsa_decode_detail::F32x8 kf = ::qs_qsa_decode_detail::unpack8_f32(kr_v);
                            float a0 = qf_lo.x * kf.lo.x, a1 = qf_lo.y * kf.lo.y;
                            a0 = metal::fma(qf_lo.z, kf.lo.z, a0); a1 = metal::fma(qf_lo.w, kf.lo.w, a1);
                            a0 = metal::fma(qf_hi.x, kf.hi.x, a0); a1 = metal::fma(qf_hi.y, kf.hi.y, a1);
                            a0 = metal::fma(qf_hi.z, kf.hi.z, a0); a1 = metal::fma(qf_hi.w, kf.hi.w, a1);
                            const float d_val = a0 + a1;
                            if (i < 4) part_lo[i] = d_val; else part_hi[i - 4] = d_val;
                        }
                        const float total = ::qs_qsa_decode_detail::reduce8(part_lo, part_hi, lane);
                        const uint slot_idx = (uint)(lane >> 2u);
                        const bool lane_valid = (((tok_mask >> slot_idx) & 1u) != 0u) && (jb + (int)slot_idx < j_hi);
                        const float y = lane_valid ? total : -INFINITY;
                        poison |= (lane_valid & qs_is_nonfinite_f32(y));
                        float bm = metal::max(y, metal::simd_shuffle_xor(y, ushort(4)));
                        bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(8)));
                        bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(16)));
                        const float m_new = metal::max(m_acc, bm);
                        const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
                        const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                        float lb = p_wt + metal::simd_shuffle_xor(p_wt, ushort(4));
                        lb += metal::simd_shuffle_xor(lb, ushort(8));
                        lb += metal::simd_shuffle_xor(lb, ushort(16));
                        l_acc = l_acc * factor + lb;
                        m_acc = m_new;
                        acc_lo *= factor;
                        acc_hi *= factor;
                        for (int i = 0; i < 8; ++i) {
                            bool is_cand = false;
                            bool ok_i = false;
                            const int idx = resolve_tree_token(jb + i, -1, false, is_cand, ok_i);
                            uint4 vr_v = uint4(0u);
                            if (jb + i < j_hi) {
                                vr_v = is_cand
                                    ? Loader::load_nv_pack8(b, nv_base, idx, nv_s2, nv_s3, nv_vec, lane)
                                    : Loader::load_v_pack8(b, v_base, idx, v_s2, v_s3, v_vec, lane);
                            }
                            const ::qs_qsa_decode_detail::F32x8 vf = ::qs_qsa_decode_detail::unpack8_f32(vr_v);
                            const float pi = metal::simd_shuffle(p_wt, ushort(4 * i));
                            acc_lo = metal::fma(float4(pi), vf.lo, acc_lo);
                            acc_hi = metal::fma(float4(pi), vf.hi, acc_hi);
                        }
                    }
                }
            }
        }

        if (metal::simd_any(poison)) {
            m_acc = qs_qnan_f32();
            l_acc = qs_qnan_f32();
        }
        const long row_out = Loader::out_row_idx(p, row, head, NS, split);
        Store::store_partial(b, row_out, lane, acc_lo, acc_hi, m_acc, l_acc);
#else
        (void)b;
        (void)p;
#endif
    }
};

// Grid: `(hq, 1, 1)`, TG: `(256, 1, 1)`, `smem = roundUp16((NS + 1) * 4)`.
struct QsaDecodeMergeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (((qs_u32)Binding::in_t::kNs + 1u) * 4u + 15u) & ~15u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int NS = Loader::kNs;
        constexpr int SLOTS = (NS + 31) / 32;

        const int head = (int)QS_BLOCK_IDX_X();
        const int row = Loader::row_idx_y(QS_BLOCK_IDX_Y());
        const int d = (int)(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const ushort lane = (ushort)QS_HW_LANE_ID();
        if (head >= (int)p.qs__op_hq || Loader::row_oob(p, row)) return;
        const int slot = Loader::slot_idx(p, head, row);

        threadgroup float* wts = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* zsum = wts + NS;

        static_assert(SLOTS >= 1 && SLOTS <= 4, "QsaDecodeMergeCore supports NS <= 128");
        if (QS_HW_WARP_ID() == 0u) {
            float4 ms = float4(-3.0e38f);
            float4 ls = float4(0.0f);
            float M = -3.0e38f;
            bool bad = false;
#pragma clang loop unroll(full)
            for (int s_i = 0; s_i < SLOTS; ++s_i) {
                const int j = (int)lane + s_i * 32;
                const long r_i = (long)slot * (long)NS + (long)j;
                const float mv = (j < NS) ? Loader::load_pml(b, r_i * 2l) : -3.0e38f;
                const float lv = (j < NS) ? Loader::load_pml(b, r_i * 2l + 1l) : 0.0f;
                ms[s_i] = mv;
                ls[s_i] = lv;
                if (j < NS) {
                    bad |= qs_is_nonfinite_f32(lv) | qs_isnan_f32(mv) | ((lv > 0.0f) & qs_is_nonfinite_f32(mv));
                }
                if (lv > 0.0f && mv > M) M = mv;
            }
            const bool any_bad = metal::simd_any(bad);
            M = qs_simd_max_nan_f32(M);
            float Z = 0.0f;
#pragma clang loop unroll(full)
            for (int s_i = 0; s_i < SLOTS; ++s_i) {
                const int j = (int)lane + s_i * 32;
                const float lv = ls[s_i];
                const float w = (lv > 0.0f) ? metal::exp2(ms[s_i] - M) : 0.0f;
                if (j < NS) wts[j] = w;
                Z += w * lv;
            }
            Z = metal::simd_sum(Z);
            if (lane == 0u) zsum[0] = (any_bad || qs_is_nonfinite_f32(Z)) ? qs_qnan_f32() : Z;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const device float* pa = Loader::pacc_col_ptr(b, slot, d);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < NS; ++j) {
            const float w = wts[j];
            if (Loader::skip_zero_tail(j, w)) continue;
            const float pv = pa[(long)j * 256l];
            if ((j & 3) == 0) a0 = metal::fma(w, pv, a0);
            else if ((j & 3) == 1) a1 = metal::fma(w, pv, a1);
            else if ((j & 3) == 2) a2 = metal::fma(w, pv, a2);
            else a3 = metal::fma(w, pv, a3);
        }
        const float denom = zsum[0];
        const float num = (a0 + a1) + (a2 + a3);
        const float out_val = qs_is_nonfinite_f32(denom)
            ? qs_qnan_f32()
            : qs_safe_div_or_zero_f32(num, (denom > 0.0f) ? denom : 0.0f);
        Store::store_elem(b, Loader::out_elem_idx(p, head, row, d), out_val);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_DECODE_CORE_QKH_HPP
