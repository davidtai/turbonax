// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Small-S Split-K Sparse Attention Partials Core (`QsaSmallSPartsCore`, `L353`).
//
// Exact 0-ULP port of `src/attention/qsa.metal` (`QSA_KERNEL == 9`, `tnx_qsa_small_s_parts`,
// `T=bfloat16, NSG=1, BK=16, NSPLIT=16`, `BD=256`):
//   - Partner of `QsaSmallSMergeCore` (`QSA_KERNEL == 10`), emitting `pacc [hq, qL, NSPLIT, 256]` f32
//     and `pml [hq, qL, NSPLIT, 2]` f32.
//   - Uses `simdgroup_float8x8` MMA with transposed `Ks [BD, BK+8]` and row-major `Vs [BK, BD+8]`
//     aliased in `12,304 B` SMEM (`<= 16 KiB`).
//
// Grid: `(qL, hkv, NSPLIT)` threadgroups, Threadgroup: `(32 * NSG, 1, 1)` (`(32, 1, 1)` for `NSG=1`).
// Zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_SMALL_S_PARTS_CORE_QKH_HPP
#define QS_QSA_SMALL_S_PARTS_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#endif

#include "common/split_attn_nonfinite.qkh.hpp"

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaSmallSPartsCore requires HEAD_DIM == 256");

namespace qs_qsa_small_s_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE short2 sg_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) + ((lane >> 1) & 3));
    const short fn = short(((qid & 2) * 2) + ((lane & 1) * 2));
    return short2(fn, fm);
}

static QS_DEVICE QS_FORCEINLINE void sg_mma(thread float2& d, float2 a, float2 b) {
    metal::simdgroup_float8x8 D, A, B, C;
    A.thread_elements()[0] = a.x;
    A.thread_elements()[1] = a.y;
    B.thread_elements()[0] = b.x;
    B.thread_elements()[1] = b.y;
    C.thread_elements()[0] = d.x;
    C.thread_elements()[1] = d.y;
    metal::simdgroup_multiply_accumulate(D, A, B, C);
    d.x = D.thread_elements()[0];
    d.y = D.thread_elements()[1];
}

static QS_DEVICE QS_FORCEINLINE float sg_row_max(float2 v) {
    float t = metal::max(v.x, v.y);
    t = metal::max(t, metal::simd_shuffle_xor(t, ushort(1)));
    t = metal::max(t, metal::simd_shuffle_xor(t, ushort(8)));
    return t;
}

static QS_DEVICE QS_FORCEINLINE float sg_row_sum(float2 v) {
    float t = v.x + v.y;
    t += metal::simd_shuffle_xor(t, ushort(1));
    t += metal::simd_shuffle_xor(t, ushort(8));
    return t;
}
#endif

} // namespace qs_qsa_small_s_detail

namespace qs_hooks {

struct QsaSmallSPartsBf16Nsg1Bk16Ns16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kNsg = 1;
    QS_STATIC_CONSTEXPR int kBk = 16;
    QS_STATIC_CONSTEXPR int kNSplit = 16;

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
    static QS_DEVICE QS_FORCEINLINE float2 load_q2(
        QS_CONST_REF(Bindings) b, long q_row, int d0, long q_s3
    ) {
        const device bfloat* q = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        return float2(
            float(q[q_row + (long)d0 * q_s3]),
            float(q[q_row + (long)(d0 + 1) * q_s3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool k_is_vec16(
        QS_CONST_REF(Bindings) b, long k_s1, long k_s2, long k_s3
    ) {
        const device bfloat* k = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        return (reinterpret_cast<ulong>(k) & 15ul) == 0ul && k_s3 == 1l &&
            (k_s1 & 7l) == 0l && (k_s2 & 7l) == 0l;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool v_is_vec16(
        QS_CONST_REF(Bindings) b, long v_s1, long v_s2, long v_s3
    ) {
        const device bfloat* v = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        return (reinterpret_cast<ulong>(v) & 15ul) == 0ul && v_s3 == 1l &&
            (v_s1 & 7l) == 0l && (v_s2 & 7l) == 0l;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_k_u4(
        QS_CONST_REF(Bindings) b, long rb, int c8, long k_s3, bool k_vec
    ) {
        const device bfloat* k = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        if (k_vec) {
            return *(reinterpret_cast<const device uint4*>(k + rb) + c8);
        }
        const bfloat e0 = k[rb + (long)(c8 * 8 + 0) * k_s3];
        const bfloat e1 = k[rb + (long)(c8 * 8 + 1) * k_s3];
        const bfloat e2 = k[rb + (long)(c8 * 8 + 2) * k_s3];
        const bfloat e3 = k[rb + (long)(c8 * 8 + 3) * k_s3];
        const bfloat e4 = k[rb + (long)(c8 * 8 + 4) * k_s3];
        const bfloat e5 = k[rb + (long)(c8 * 8 + 5) * k_s3];
        const bfloat e6 = k[rb + (long)(c8 * 8 + 6) * k_s3];
        const bfloat e7 = k[rb + (long)(c8 * 8 + 7) * k_s3];
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(e0, e1)),
            as_type<uint>(metal::vec<bfloat, 2>(e2, e3)),
            as_type<uint>(metal::vec<bfloat, 2>(e4, e5)),
            as_type<uint>(metal::vec<bfloat, 2>(e6, e7)));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v_u4(
        QS_CONST_REF(Bindings) b, long rb, int c8, long v_s3, bool v_vec
    ) {
        const device bfloat* v = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        if (v_vec) {
            return *(reinterpret_cast<const device uint4*>(v + rb) + c8);
        }
        const bfloat e0 = v[rb + (long)(c8 * 8 + 0) * v_s3];
        const bfloat e1 = v[rb + (long)(c8 * 8 + 1) * v_s3];
        const bfloat e2 = v[rb + (long)(c8 * 8 + 2) * v_s3];
        const bfloat e3 = v[rb + (long)(c8 * 8 + 3) * v_s3];
        const bfloat e4 = v[rb + (long)(c8 * 8 + 4) * v_s3];
        const bfloat e5 = v[rb + (long)(c8 * 8 + 5) * v_s3];
        const bfloat e6 = v[rb + (long)(c8 * 8 + 6) * v_s3];
        const bfloat e7 = v[rb + (long)(c8 * 8 + 7) * v_s3];
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(e0, e1)),
            as_type<uint>(metal::vec<bfloat, 2>(e2, e3)),
            as_type<uint>(metal::vec<bfloat, 2>(e4, e5)),
            as_type<uint>(metal::vec<bfloat, 2>(e6, e7)));
    }
#endif
};

struct QsaSmallSPartsStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pacc[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pacc2(
        QS_CONST_REF(Bindings) b, long pidx, int sn, int id, float2 val
    ) {
        device float* Aptr = reinterpret_cast<device float*>(b.qs__op_pacc) + pidx * 256l + (long)sn;
        Aptr[id * 8] = val.x;
        Aptr[id * 8 + 1] = val.y;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pml(
        QS_CONST_REF(Bindings) b, long pidx, float m_val, float l_val
    ) {
        device float* pml = reinterpret_cast<device float*>(b.qs__op_pml);
        pml[pidx * 2l] = m_val;
        pml[pidx * 2l + 1l] = l_val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaSmallSPartsCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr qs_u32 kBk = (qs_u32)Binding::in_t::kBk;
        constexpr qs_u32 kLdk = kBk + 8u;
        constexpr qs_u32 kKvBytes = kLdk * 256u * 2u; // 12,288 B for BK=16
        constexpr qs_u32 kValidBytes = ((kBk + 15u) & ~15u);
        return kKvBytes + kValidBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int BD = 256;
        constexpr int NSG = LoaderT::kNsg;
        constexpr int BK = LoaderT::kBk;
        constexpr int NSPLIT = LoaderT::kNSplit;
        constexpr int LDK = BK + 8;
        constexpr int LDV = BD + 8;
        constexpr int NT = 32 * NSG;

        const int qL = int(p.qs__op_q_len);
        const int Hq = int(p.qs__op_hq);
        const int Hk = int(p.qs__op_hk);
        const int gqa = Hq / Hk;
        const int offset = p.qs__op_offset;
        const int RATIO = int(p.qs__op_ratio);
        const int kL = int(p.qs__op_k_len);
        const int KB = int(p.qs__op_kb);
        const float scale_log2e = p.qs__op_scale * 1.44269504088896340736f;

        const int s = int(QS_BLOCK_IDX_X());
        const int hk = int(QS_BLOCK_IDX_Y());
        const int jsp = int(QS_BLOCK_IDX_Z());
        if (s >= qL || hk >= Hk || jsp >= NSPLIT) return;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort warp = ushort(QS_HW_WARP_ID());
        const int tix = int(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());

        const int p_tok = offset + s;
        const int complete = (p_tok + 1 > 0) ? ((p_tok + 1) / RATIO) : 0;
        const int tail_start = complete * RATIO;
        const int tok_end = metal::min(p_tok + 1, kL);
        const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;

        const long bl_s1 = (long)p.qs__op_bl_s1;
        const long bl_s2 = (long)p.qs__op_bl_s2;
        const long bl_off = (long)s * bl_s1;
        int lo_b = 0;
        int hi_b = KB;
        while (lo_b < hi_b) {
            const int mid_b = (lo_b + hi_b) >> 1;
            if (LoaderT::load_block(b, bl_off + (long)mid_b * bl_s2) != 0x7fffffff) {
                lo_b = mid_b + 1;
            } else {
                hi_b = mid_b;
            }
        }
        const int nsel = lo_b;
        const int sel_len = nsel * RATIO;
        const int L = (tok_end > 0) ? (sel_len + ntail) : 0;

        const int tiles = (L + BK - 1) / BK;
        const int tiles_per = (tiles + NSPLIT - 1) / NSPLIT;
        const int t_lo = jsp * tiles_per * BK;
        const int t_hi = metal::min(L, t_lo + tiles_per * BK);

        const long q_s1 = (long)p.qs__op_q_s1;
        const long q_s2 = (long)p.qs__op_q_s2;
        const long q_s3 = (long)p.qs__op_q_s3;
        const long k_s1 = (long)p.qs__op_k_s1;
        const long k_s2 = (long)p.qs__op_k_s2;
        const long k_s3 = (long)p.qs__op_k_s3;
        const long v_s1 = (long)p.qs__op_v_s1;
        const long v_s2 = (long)p.qs__op_v_s2;
        const long v_s3 = (long)p.qs__op_v_s3;

        const long k_base = (long)hk * k_s1;
        const long v_base = (long)hk * v_s1;
        const bool k_vec = LoaderT::k_is_vec16(b, k_s1, k_s2, k_s3);
        const bool v_vec = LoaderT::v_is_vec16(b, v_s1, v_s2, v_s3);

        threadgroup bfloat* KVs = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        threadgroup bfloat* Ks = KVs;
        threadgroup bfloat* Vs = KVs;
        threadgroup uchar* tok_valid = reinterpret_cast<threadgroup uchar*>(smem_raw + LDK * BD * 2);

        const short2 sc = ::qs_qsa_small_s_detail::sg_coord(lane);
        const short sn = sc.x;
        const short sm = sc.y;
        const short tm = 8 * short(warp);
        const int Ks_off = sm * LDK + sn;
        const int Vs_off = sm * LDV + sn;
        const int row = tm + sm;
        const bool row_ok = row < gqa;

        #define QSA_S9_FOR32(M) \
            M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) \
            M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15) \
            M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23) \
            M(24) M(25) M(26) M(27) M(28) M(29) M(30) M(31)

        #define QSA_S9_DECL_Q(i) float2 qf_##i = float2(0.0f);
        QSA_S9_FOR32(QSA_S9_DECL_Q)
        #undef QSA_S9_DECL_Q
        if (row_ok) {
            const long q_row = (long)(hk * gqa + row) * q_s1 + (long)s * q_s2;
            #define QSA_S9_LOAD_Q(i) qf_##i = LoaderT::load_q2(b, q_row, (i) * 8 + int(sn), q_s3);
            QSA_S9_FOR32(QSA_S9_LOAD_Q)
            #undef QSA_S9_LOAD_Q
        }
        #define QSA_S9_DECL_O(i) float2 of_##i = float2(0.0f);
        QSA_S9_FOR32(QSA_S9_DECL_O)
        #undef QSA_S9_DECL_O
        float max_score = -INFINITY;
        float sum_score = 0.0f;
        uint vis_any = 0u;

        for (int t0 = t_lo; t0 < t_hi; t0 += BK) {
            const int rows_k = metal::min(BK, t_hi - t0);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (int i = tix; i < BK * (BD / 8); i += NT) {
                const int r_k = i >> 5;
                const int c8 = i & 31;
                uint4 w = uint4(0u);
                if (r_k < rows_k) {
                    const int vi = t0 + r_k;
                    int pos_raw = 0;
                    if (vi < sel_len) {
                        const int b_i = vi / RATIO;
                        pos_raw = LoaderT::load_block(b, bl_off + (long)b_i * bl_s2) * RATIO + (vi - b_i * RATIO);
                    } else {
                        pos_raw = tail_start + (vi - sel_len);
                    }
                    const bool ok_t = (pos_raw >= 0 && pos_raw < tok_end);
                    if (c8 == 0) tok_valid[r_k] = ok_t ? 1u : 0u;
                    const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
                    const long rb = k_base + (long)pos * k_s2;
                    w = LoaderT::load_k_u4(b, rb, c8, k_s3, k_vec);
                } else if (c8 == 0) {
                    tok_valid[r_k] = 0u;
                }
                const int cb = c8 * 8;
                const metal::vec<bfloat, 2> p0 = as_type<metal::vec<bfloat, 2>>(w.x);
                const metal::vec<bfloat, 2> p1 = as_type<metal::vec<bfloat, 2>>(w.y);
                const metal::vec<bfloat, 2> p2 = as_type<metal::vec<bfloat, 2>>(w.z);
                const metal::vec<bfloat, 2> p3 = as_type<metal::vec<bfloat, 2>>(w.w);
                Ks[(cb + 0) * LDK + r_k] = p0.x;
                Ks[(cb + 1) * LDK + r_k] = p0.y;
                Ks[(cb + 2) * LDK + r_k] = p1.x;
                Ks[(cb + 3) * LDK + r_k] = p1.y;
                Ks[(cb + 4) * LDK + r_k] = p2.x;
                Ks[(cb + 5) * LDK + r_k] = p2.y;
                Ks[(cb + 6) * LDK + r_k] = p3.x;
                Ks[(cb + 7) * LDK + r_k] = p3.y;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float2 sf0 = float2(0.0f);
            float2 sf1 = float2(0.0f);
            #define QSA_S9_QK(dd) {                                                                    \
                const int kbase_ = Ks_off + (dd) * 8 * LDK;                                            \
                ::qs_qsa_small_s_detail::sg_mma(sf0, qf_##dd, float2(float(Ks[kbase_ + 0]), float(Ks[kbase_ + 1]))); \
                ::qs_qsa_small_s_detail::sg_mma(sf1, qf_##dd, float2(float(Ks[kbase_ + 8]), float(Ks[kbase_ + 9]))); \
            }
            QSA_S9_FOR32(QSA_S9_QK)
            #undef QSA_S9_QK
            sf0 *= scale_log2e;
            sf1 *= scale_log2e;
            if (sn >= rows_k || tok_valid[sn] == 0u) sf0.x = -INFINITY;
            if (sn + 1 >= rows_k || tok_valid[sn + 1] == 0u) sf0.y = -INFINITY;
            if (8 + sn >= rows_k || tok_valid[8 + sn] == 0u) sf1.x = -INFINITY;
            if (8 + sn + 1 >= rows_k || tok_valid[8 + sn + 1] == 0u) sf1.y = -INFINITY;
            vis_any |= uint(sn < rows_k && tok_valid[sn] != 0u) |
                       uint(sn + 1 < rows_k && tok_valid[sn + 1] != 0u) |
                       uint(8 + sn < rows_k && tok_valid[8 + sn] != 0u) |
                       uint(8 + sn + 1 < rows_k && tok_valid[8 + sn + 1] != 0u);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (int i = tix; i < BK * (BD / 8); i += NT) {
                const int r_v = i >> 5;
                const int c8 = i & 31;
                uint4 w = uint4(0u);
                if (r_v < rows_k) {
                    const int vi = t0 + r_v;
                    int pos_raw = 0;
                    if (vi < sel_len) {
                        const int b_i = vi / RATIO;
                        pos_raw = LoaderT::load_block(b, bl_off + (long)b_i * bl_s2) * RATIO + (vi - b_i * RATIO);
                    } else {
                        pos_raw = tail_start + (vi - sel_len);
                    }
                    const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
                    const long rb = v_base + (long)pos * v_s2;
                    w = LoaderT::load_v_u4(b, rb, c8, v_s3, v_vec);
                }
                *(reinterpret_cast<threadgroup uint4*>(Vs + r_v * LDV) + c8) = w;
            }

            float new_max = max_score;
            new_max = metal::max(new_max, ::qs_qsa_small_s_detail::sg_row_max(sf0));
            new_max = metal::max(new_max, ::qs_qsa_small_s_detail::sg_row_max(sf1));
            sf0.x = (sf0.x == -INFINITY) ? 0.0f : metal::exp2(sf0.x - new_max);
            sf0.y = (sf0.y == -INFINITY) ? 0.0f : metal::exp2(sf0.y - new_max);
            sf1.x = (sf1.x == -INFINITY) ? 0.0f : metal::exp2(sf1.x - new_max);
            sf1.y = (sf1.y == -INFINITY) ? 0.0f : metal::exp2(sf1.y - new_max);
            const float rowsum = ::qs_qsa_small_s_detail::sg_row_sum(sf0) + ::qs_qsa_small_s_detail::sg_row_sum(sf1);
            const float factor = (max_score == -INFINITY) ? 0.0f : metal::exp2(max_score - new_max);
            max_score = new_max;
            sum_score = sum_score * factor + rowsum;
            #define QSA_S9_SCALE_O(i) of_##i *= factor;
            QSA_S9_FOR32(QSA_S9_SCALE_O)
            #undef QSA_S9_SCALE_O

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            #define QSA_S9_PV(id) {                                                                    \
                const int vbase_ = Vs_off + (id) * 8;                                                  \
                ::qs_qsa_small_s_detail::sg_mma(of_##id, sf0, float2(float(Vs[vbase_]), float(Vs[vbase_ + 1]))); \
                ::qs_qsa_small_s_detail::sg_mma(of_##id, sf1, float2(float(Vs[vbase_ + 8 * LDV]), float(Vs[vbase_ + 8 * LDV + 1]))); \
            }
            QSA_S9_FOR32(QSA_S9_PV)
            #undef QSA_S9_PV
        }

        const bool any_visible = metal::simd_any(vis_any != 0u);
        const ::qs_hooks::QsSplitAttnRule::MlPair ml =
            ::qs_hooks::QsSplitAttnRule::canonical_ml_sg4(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(max_score, sum_score),
                any_visible,
                row_ok,
                [&]() __attribute__((always_inline)) {
                    bool q_nf = false;
                    #define QSA_S9_Q_NF(id) q_nf |= ::qs_hooks::QsSplitAttnRule::q_nonfinite_f32x2(qf_##id);
                    QSA_S9_FOR32(QSA_S9_Q_NF)
                    #undef QSA_S9_Q_NF
                    return q_nf;
                });

        if (row_ok) {
            const int hq = hk * gqa + row;
            const long pidx = ((long)hq * (long)qL + (long)s) * (long)NSPLIT + (long)jsp;
            #define QSA_S9_STORE_O(id) StoreT::store_pacc2(b, pidx, int(sn), (id), of_##id);
            QSA_S9_FOR32(QSA_S9_STORE_O)
            #undef QSA_S9_STORE_O
            if (sn == 0) {
                StoreT::store_pml(b, pidx, ml.m, ml.l);
            }
        }
        #undef QSA_S9_FOR32
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_SMALL_S_PARTS_CORE_QKH_HPP
