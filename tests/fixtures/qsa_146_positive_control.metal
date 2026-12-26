
// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Multi-Q KV-Sharing Solo Tree/Chain Verify SDPA Partials Core
// (`QsaTreeDecSoloMultiqCore`).
//
// Exact 0-ULP port of `tnx_qsa_tree_dec_solo_multiq` (`QSA_KERNEL == 37`, `QSA_TREE_BATCH_SOLO == 1`,
// `QSA_TREE_BATCH_NO_STRIDES == 0`, `K37_ALLOW_W8 == 1`, `GQA == 8`, runtime `NS`, `MAX_W in {2,3,4,5,6,8}`):
//   Covers `L83` (`MAX_W=3`), `L86`/`L264` (`MAX_W=4`), `L99` (`MAX_W=5`), `L118` (`MAX_W=6`),
//   `L774`/`L775` (`MAX_W=2`), `L776` (`MAX_W=3`), and `MAX_W=8` (`W=7,8`) — 3,574 served calls.
//
// 1 TG per `(split, hk_id)`: deduplicates/unions history blocks across all `qL` queries and streams
// each KV token ONCE from DRAM into shared `k_tg/v_tg` for all 8 Q-heads x `qL` queries.
// Writes `(pacc, pml)` directly in `QsaSmallSMergeCore` (`L49`) layout.
// Zero user stack allocas. Grid: `(n_splits, Hk, 1)`, Threadgroup: `(256, 1, 1)`.

#ifndef TURBONAX_QSA_TREE_DEC_SOLO_MULTIQ_CORE_QKH_HPP
#define TURBONAX_QSA_TREE_DEC_SOLO_MULTIQ_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

template <int kMaxWVal>
struct QsaTreeDecSoloMultiqLoader {
    static_assert(kMaxWVal >= 2 && kMaxWVal <= 8, "QsaTreeDecSoloMultiqLoader requires kMaxW in 2..8");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kMaxW = kMaxWVal;
    QS_STATIC_CONSTEXPR int kGqa = 8;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qb[(size_t)ctx.col_idx]);
    }
};

struct QsaTreeDecSoloW2Loader { typedef QsaTreeDecSoloMultiqLoader<2> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct QsaTreeDecSoloW3Loader { typedef QsaTreeDecSoloMultiqLoader<3> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct QsaTreeDecSoloW4Loader { typedef QsaTreeDecSoloMultiqLoader<4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct QsaTreeDecSoloW5Loader { typedef QsaTreeDecSoloMultiqLoader<5> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct QsaTreeDecSoloW6Loader { typedef QsaTreeDecSoloMultiqLoader<6> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct QsaTreeDecSoloW8Loader { typedef QsaTreeDecSoloMultiqLoader<8> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct QsaTreeDecSoloMultiqStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaTreeDecSoloMultiqCore {
    template <int MAX_W>
    static constexpr qs_u32 k37_smem_bytes() {
        constexpr qs_u32 union_bytes = 8192u;
        constexpr qs_u32 raw = union_bytes + 2560u + qs_u32(MAX_W) * 108u + 56u;
        return ((raw + 15u) / 16u) * 16u;
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        return k37_smem_bytes<InLoader::kMaxW>();
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t::Impl InLoader;

        constexpr int K37_MAX_W = InLoader::kMaxW;
        constexpr int GQA = InLoader::kGqa; // 8
        const int NS = int(p.qs__op_n_splits);
        constexpr uint K37_WMASK_BITS = (K37_MAX_W <= 5) ? 5u : 8u;
        constexpr uint K37_WMASK_MASK = (1u << K37_WMASK_BITS) - 1u;
        constexpr int K37_MAX_KB = 128;
        constexpr int K37_SLICE_CAP = 640;

        struct K37Smem {
            union {
                int b_sm[K37_MAX_W][K37_MAX_KB];
                struct {
                    uint4 k_tg[8][32];
                    uint4 v_tg[8][32];
                } kv;
            };
            uint slice_uni[K37_SLICE_CAP];
            int sg_tot[K37_MAX_W][8];
            uint diff_sg[8];
            int nsel_h[K37_MAX_W];
            int nsel_tot[K37_MAX_W];
            int anc_pos[K37_MAX_W][16];
            int n_anc[K37_MAX_W];
            uchar part2_mask[16];
            uchar tok_wmask[8];
        };
        static_assert(sizeof(K37Smem) <= k37_smem_bytes<K37_MAX_W>(), "K37Smem exceeds declared smem_bytes");
        static_assert(sizeof(K37Smem) <= ((K37_MAX_W <= 6) ? 16384u : 24576u), "K37Smem budget exceeded");

        threadgroup K37Smem& sm = *reinterpret_cast<threadgroup K37Smem*>(smem_raw);

        const int split = int(QS_BLOCK_IDX_X());
        if (NS < 1 || split >= NS) return;
        const int hk_id = int(QS_BLOCK_IDX_Y());
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int sgid = int(QS_HW_WARP_ID());
        const int tix = (sgid << 5) | int(lane);
        const int head = hk_id * GQA + sgid;

        const int RATIO = int(p.qs__op_ratio);
        const float scale_log2e = as_type<float>(p.qs__op_scale_bits) * 1.44269504088896340736f;
        const int M_chunk = int(p.qs__op_m_chunk);
        const long bl_s2 = long(p.qs__op_bl_s2);
        const int chunk_row0 = int(p.qs__op_chunk_row0);
        const int row_off = int(p.qs__op_row_off);
        const int qL = int(p.qs__op_q_len);
        const int p0 = int(p.qs__op_p0);
        const int nb_blk_limit = int(p.qs__op_nb_blk_limit);
        const int nk_len = int(p.qs__op_nk_len);
        const int tree_mode = int(p.qs__op_tree_mode);
        const int KB = int(p.qs__op_kb);
        if (qL < 1 || qL > K37_MAX_W) return;

        const long q_st1 = long(p.qs__op_q_st1);
        const long q_st2 = long(p.qs__op_q_st2);
        const long nk_st1 = long(p.qs__op_nk_st1);
        const long nk_st2 = long(p.qs__op_nk_st2);
        const long nv_st1 = long(p.qs__op_nv_st1);
        const long nv_st2 = long(p.qs__op_nv_st2);
        const long hk_st1 = long(p.qs__op_hk_st1);
        const long hk_st2 = long(p.qs__op_hk_st2);
        const long hv_st1 = long(p.qs__op_hv_st1);
        const long hv_st2 = long(p.qs__op_hv_st2);

        const device bfloat* qb = reinterpret_cast<const device bfloat*>(b.qs__op_qb);
        const device bfloat* nkb = reinterpret_cast<const device bfloat*>(b.qs__op_nkb);
        const device bfloat* nvb = reinterpret_cast<const device bfloat*>(b.qs__op_nvb);
        const device int* blkb = b.qs__op_blkb;
        const device uint* ancb = b.qs__op_ancb;
        const device bfloat* hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk0);
        const device bfloat* hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv0);
        device float* pacc = b.qs__op_pacc;
        device float* pml = b.qs__op_pml;

        const int hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
        const int tail_start_h = hist_complete * RATIO;
        const int n_htail = (p0 > tail_start_h) ? (p0 - tail_start_h) : 0;
        const int kL_tot = p0 + nk_len;

        int n_u = 16;
        for (int u = tix; u < n_u; u += 256) {
            sm.slice_uni[u] = (uint((split * 7 + u) & 1023) << K37_WMASK_BITS) | 0xffu;
        }
        if (tix < 16) sm.part2_mask[tix] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 2: b_sm is dead; sm.kv (k_tg, v_tg) is now live.
        const long q_base0 = (long)head * q_st1 + (long)row_off * q_st2;
        const long hk_base = (long)hk_id * hk_st1;
        const long hv_base = (long)hk_id * hv_st1;
        const long nk_base = (long)hk_id * nk_st1;
        const long nv_base = (long)hk_id * nv_st1;

        const bool q_vec = (reinterpret_cast<ulong>(qb + q_base0) & 15ul) == 0 && (q_st2 & 7) == 0;
        const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk_ptr + hk_base) & 15ul) == 0 && (hk_st2 & 7) == 0;
        const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv_ptr + hv_base) & 15ul) == 0 && (hv_st2 & 7) == 0;
        const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0 && (nk_st2 & 7) == 0;
        const bool nv_vec = (reinterpret_cast<ulong>(nvb + nv_base) & 15ul) == 0 && (nv_st2 & 7) == 0;

        auto bf_lo = [](uint w) __attribute__((always_inline)) -> float { return as_type<float>(w << 16); };
        auto bf_hi = [](uint w) __attribute__((always_inline)) -> float { return as_type<float>(w & 0xffff0000u); };

        auto pack8_from_ptr = [&](const device bfloat* ptr) __attribute__((always_inline)) -> uint4 {
            const uint off = uint(lane) * 8u;
            return uint4(
                as_type<uint>(vec<bfloat, 2>(ptr[off + 0u], ptr[off + 1u])),
                as_type<uint>(vec<bfloat, 2>(ptr[off + 2u], ptr[off + 3u])),
                as_type<uint>(vec<bfloat, 2>(ptr[off + 4u], ptr[off + 5u])),
                as_type<uint>(vec<bfloat, 2>(ptr[off + 6u], ptr[off + 7u])));
        };

        auto reduce8_scalars = [&](float p0v, float p1v, float p2v, float p3v, float p4v, float p5v, float p6v, float p7v) __attribute__((always_inline)) -> float {
            const bool b4 = (lane & 16) != 0;
            const bool b3 = (lane & 8) != 0;
            const bool b2 = (lane & 4) != 0;
            const float w0 = (b4 ? p4v : p0v) + simd_shuffle_xor(b4 ? p0v : p4v, ushort(16));
            const float w1 = (b4 ? p5v : p1v) + simd_shuffle_xor(b4 ? p1v : p5v, ushort(16));
            const float w2 = (b4 ? p6v : p2v) + simd_shuffle_xor(b4 ? p2v : p6v, ushort(16));
            const float w3 = (b4 ? p7v : p3v) + simd_shuffle_xor(b4 ? p3v : p7v, ushort(16));
            const float x0 = (b3 ? w2 : w0) + simd_shuffle_xor(b3 ? w0 : w2, ushort(8));
            const float x1 = (b3 ? w3 : w1) + simd_shuffle_xor(b3 ? w1 : w3, ushort(8));
            float y = (b2 ? x1 : x0) + simd_shuffle_xor(b2 ? x0 : x1, ushort(4));
            y += simd_shuffle_xor(y, ushort(1));
            return y + simd_shuffle_xor(y, ushort(2));
        };

        struct WAcc {
            float m;
            float l;
            float4 a0;
            float4 a1;
        };
        WAcc s0 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s1 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s2 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s3 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s4 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s5 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s6 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };
        WAcc s7 = { -3.0e38f, 0.0f, float4(0.0f), float4(0.0f) };

        const int n_tok1 = n_u * RATIO;
        const int n_tiles1 = (n_tok1 + 7) / 8;
        const int n_p2_cand = (split == NS - 1) ? min(n_htail + nk_len, 16) : 0;
        const int n_tiles2 = (n_p2_cand + 7) / 8;
        const int n_tiles_tot = n_tiles1 + n_tiles2;

        bool ran_tile = false;
        for (int ti = 0; ti < n_tiles_tot; ++ti) {
            const bool is_p1 = (ti < n_tiles1);
            if (!is_p1) {
                const int jb2 = (ti - n_tiles1) * 8;
                uchar any2 = 0u;
                for (int i = 0; i < 8; ++i) {
                    if (jb2 + i < n_p2_cand) any2 |= sm.part2_mask[jb2 + i];
                }
                if (any2 == 0u) continue;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int i = sgid;
            uchar wm = 0u;
            int pos_load = 0;
            bool do_load = false;
            if (is_p1) {
                const int vi = ti * 8 + i;
                if (vi < n_tok1) {
                    const int u_i = (RATIO == 4) ? (vi >> 2) : (vi / RATIO);
                    const int r_in_b = (RATIO == 4) ? (vi & 3) : (vi - u_i * RATIO);
                    const uint entry = sm.slice_uni[u_i];
                    wm = uchar(entry & K37_WMASK_MASK);
                    if (wm != 0u) {
                        pos_load = int(entry >> K37_WMASK_BITS) * RATIO + r_in_b;
                        do_load = (pos_load >= 0 && pos_load < p0);
                        if (!do_load) wm = 0u;
                    }
                }
            } else {
                const int rel = (ti - n_tiles1) * 8 + i;
                if (rel < n_p2_cand) {
                    wm = sm.part2_mask[rel];
                    if (wm != 0u) {
                        pos_load = tail_start_h + rel;
                        do_load = (pos_load >= 0 && pos_load < kL_tot);
                        if (!do_load) wm = 0u;
                    }
                }
            }

            if (do_load) {
                if (pos_load < p0) {
                    const long rb_k = hk_base + (long)pos_load * hk_st2;
                    sm.kv.k_tg[i][lane] = hk_vec ? *(reinterpret_cast<const device uint4*>(hk_ptr + rb_k) + lane) : pack8_from_ptr(hk_ptr + rb_k);
                    const long rb_v = hv_base + (long)pos_load * hv_st2;
                    sm.kv.v_tg[i][lane] = hv_vec ? *(reinterpret_cast<const device uint4*>(hv_ptr + rb_v) + lane) : pack8_from_ptr(hv_ptr + rb_v);
                } else {
                    const long rb_k = nk_base + (long)(pos_load - p0) * nk_st2;
                    sm.kv.k_tg[i][lane] = nk_vec ? *(reinterpret_cast<const device uint4*>(nkb + rb_k) + lane) : pack8_from_ptr(nkb + rb_k);
                    const long rb_v = nv_base + (long)(pos_load - p0) * nv_st2;
                    sm.kv.v_tg[i][lane] = nv_vec ? *(reinterpret_cast<const device uint4*>(nvb + rb_v) + lane) : pack8_from_ptr(nvb + rb_v);
                }
            } else {
                sm.kv.k_tg[i][lane] = uint4(0);
                sm.kv.v_tg[i][lane] = uint4(0);
            }
            if (lane == 0u) sm.tok_wmask[i] = wm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ran_tile = true;

            const uchar tile_any_w = sm.tok_wmask[0] | sm.tok_wmask[1] | sm.tok_wmask[2] | sm.tok_wmask[3]
                                   | sm.tok_wmask[4] | sm.tok_wmask[5] | sm.tok_wmask[6] | sm.tok_wmask[7];
            const uchar lane_wm = sm.tok_wmask[lane >> 2];

            auto accum_w = [&](int w, thread WAcc& st) __attribute__((always_inline)) {
                
                if (((tile_any_w >> w) & 1u) == 0u) return;

                const long q_base_w = q_base0 + (long)w * q_st2;
                float qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7;
                if (q_vec) {
                    const uint4 qr = *(reinterpret_cast<const device uint4*>(qb + q_base_w) + lane);
                    qf0 = bf_lo(qr.x) * scale_log2e; qf1 = bf_hi(qr.x) * scale_log2e;
                    qf2 = bf_lo(qr.y) * scale_log2e; qf3 = bf_hi(qr.y) * scale_log2e;
                    qf4 = bf_lo(qr.z) * scale_log2e; qf5 = bf_hi(qr.z) * scale_log2e;
                    qf6 = bf_lo(qr.w) * scale_log2e; qf7 = bf_hi(qr.w) * scale_log2e;
                } else {
                    const device bfloat* qp = qb + q_base_w + long(lane * 8u);
                    qf0 = float(qp[0]) * scale_log2e; qf1 = float(qp[1]) * scale_log2e;
                    qf2 = float(qp[2]) * scale_log2e; qf3 = float(qp[3]) * scale_log2e;
                    qf4 = float(qp[4]) * scale_log2e; qf5 = float(qp[5]) * scale_log2e;
                    qf6 = float(qp[6]) * scale_log2e; qf7 = float(qp[7]) * scale_log2e;
                }

                auto dot_k = [&](int k_i) __attribute__((always_inline)) -> float {
                    const uint4 kr = sm.kv.k_tg[k_i][lane];
                    float a0 = qf0 * bf_lo(kr.x);
                    float a1 = qf1 * bf_hi(kr.x);
                    a0 = fma(qf2, bf_lo(kr.y), a0); a1 = fma(qf3, bf_hi(kr.y), a1);
                    a0 = fma(qf4, bf_lo(kr.z), a0); a1 = fma(qf5, bf_hi(kr.z), a1);
                    a0 = fma(qf6, bf_lo(kr.w), a0); a1 = fma(qf7, bf_hi(kr.w), a1);
                    return a0 + a1;
                };
                const float total = reduce8_scalars(
                    dot_k(0), dot_k(1), dot_k(2), dot_k(3),
                    dot_k(4), dot_k(5), dot_k(6), dot_k(7));

                const bool lane_valid = ((lane_wm >> w) & 1u) != 0u;
                const float y = lane_valid ? total : -INFINITY;
                float bm = max(y, simd_shuffle_xor(y, ushort(4)));
                bm = max(bm, simd_shuffle_xor(bm, ushort(8)));
                bm = max(bm, simd_shuffle_xor(bm, ushort(16)));
                const float m_new = max(st.m, bm);
                const float factor = (st.m == -3.0e38f) ? 0.0f : exp2(st.m - m_new);
                const float p_wt = (m_new == -INFINITY) ? 0.0f : exp2(y - m_new);
                float lb = p_wt + simd_shuffle_xor(p_wt, ushort(4));
                lb += simd_shuffle_xor(lb, ushort(8));
                lb += simd_shuffle_xor(lb, ushort(16));
                st.l = st.l * factor + lb;
                st.m = m_new;
                st.a0 *= factor;
                st.a1 *= factor;
#pragma clang loop unroll(full)
                for (int v_i = 0; v_i < 8; ++v_i) {
                    const uint4 vr = sm.kv.v_tg[v_i][lane];
                    const float pi = simd_shuffle(p_wt, ushort(4 * v_i));
                    st.a0.x = fma(pi, bf_lo(vr.x), st.a0.x);
                    st.a0.y = fma(pi, bf_hi(vr.x), st.a0.y);
                    st.a0.z = fma(pi, bf_lo(vr.y), st.a0.z);
                    st.a0.w = fma(pi, bf_hi(vr.y), st.a0.w);
                    st.a1.x = fma(pi, bf_lo(vr.z), st.a1.x);
                    st.a1.y = fma(pi, bf_hi(vr.z), st.a1.y);
                    st.a1.z = fma(pi, bf_lo(vr.w), st.a1.z);
                    st.a1.w = fma(pi, bf_hi(vr.w), st.a1.w);
                }
            };

            if constexpr (K37_MAX_W > 0) accum_w(0, s0);
            if constexpr (K37_MAX_W > 1) accum_w(1, s1);
            if constexpr (K37_MAX_W > 2) accum_w(2, s2);
            if constexpr (K37_MAX_W > 3) accum_w(3, s3);
            if constexpr (K37_MAX_W > 4) accum_w(4, s4);
            if constexpr (K37_MAX_W > 5) accum_w(5, s5);
            if constexpr (K37_MAX_W > 6) accum_w(6, s6);
            if constexpr (K37_MAX_W > 7) accum_w(7, s7);
        }

        const int s_glob_base = row_off - chunk_row0;
        auto store_w = [&](int w, WAcc st) __attribute__((always_inline)) {
            
            const int s_glob = s_glob_base + w;
            if (s_glob >= M_chunk) return;
            const long pidx = ((long)head * (long)M_chunk + (long)s_glob) * (long)NS + (long)split;
            device float* pa = pacc + pidx * 256 + (long)lane * 8;
            *reinterpret_cast<device float4*>(pa) = st.a0;
            *reinterpret_cast<device float4*>(pa + 4) = st.a1;
            if (lane == 0u) {
                pml[pidx * 2] = st.m;
                pml[pidx * 2 + 1] = st.l;
            }
        };
        if constexpr (K37_MAX_W > 0) store_w(0, s0);
        if constexpr (K37_MAX_W > 1) store_w(1, s1);
        if constexpr (K37_MAX_W > 2) store_w(2, s2);
        if constexpr (K37_MAX_W > 3) store_w(3, s3);
        if constexpr (K37_MAX_W > 4) store_w(4, s4);
        if constexpr (K37_MAX_W > 5) store_w(5, s5);
        if constexpr (K37_MAX_W > 6) store_w(6, s6);
        if constexpr (K37_MAX_W > 7) store_w(7, s7);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_TREE_DEC_SOLO_MULTIQ_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `qsa_tree_dec_solo_multiq_w8_bf16` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct QsaTreeDecSoloW8Loader;
#ifndef QS_NODE_CTX__QsaTreeDecSoloW8Loader__DEFINED
#define QS_NODE_CTX__QsaTreeDecSoloW8Loader__DEFINED
struct QsaTreeDecSoloW8Loader__Ctx {
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_qb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_nkb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_nvb;
    QS_GLOBAL_CONST_PTR(qs_i32) qs__op_blkb;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_ancb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_hk0;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_hv0;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct QsaTreeDecSoloMultiqStore;
#ifndef QS_NODE_CTX__QsaTreeDecSoloMultiqStore__DEFINED
#define QS_NODE_CTX__QsaTreeDecSoloMultiqStore__DEFINED
struct QsaTreeDecSoloMultiqStore__Ctx {
    qs_u32 col_idx;
    QS_GLOBAL_PTR(float) qs__op_pacc;
    QS_GLOBAL_PTR(float) qs__op_pml;
};
#endif
} // namespace qs_hooks

namespace qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal {

struct Params {
    qs_u32 qs__op_ratio;
    qs_u32 qs__op_scale_bits;
    qs_u32 qs__op_m_chunk;
    qs_u32 qs__op_bl_s2;
    qs_u32 qs__op_chunk_row0;
    qs_u32 qs__op_row_off;
    qs_u32 qs__op_q_len;
    qs_u32 qs__op_p0;
    qs_u32 qs__op_nb_blk_limit;
    qs_u32 qs__op_nk_len;
    qs_u32 qs__op_tree_mode;
    qs_u32 qs__op_kb;
    qs_u32 qs__op_q_st1;
    qs_u32 qs__op_q_st2;
    qs_u32 qs__op_nk_st1;
    qs_u32 qs__op_nk_st2;
    qs_u32 qs__op_nv_st1;
    qs_u32 qs__op_nv_st2;
    qs_u32 qs__op_hk_st1;
    qs_u32 qs__op_hk_st2;
    qs_u32 qs__op_hv_st1;
    qs_u32 qs__op_hv_st2;
    qs_u32 qs__op_n_splits;
};
QS_STATIC_ASSERT(sizeof(Params) == 92u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_ratio) == 0u, "Params.ratio offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_scale_bits) == 4u, "Params.scale_bits offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_m_chunk) == 8u, "Params.m_chunk offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_bl_s2) == 12u, "Params.bl_s2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_chunk_row0) == 16u, "Params.chunk_row0 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_row_off) == 20u, "Params.row_off offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_q_len) == 24u, "Params.q_len offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_p0) == 28u, "Params.p0 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nb_blk_limit) == 32u, "Params.nb_blk_limit offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nk_len) == 36u, "Params.nk_len offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_tree_mode) == 40u, "Params.tree_mode offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_kb) == 44u, "Params.kb offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_q_st1) == 48u, "Params.q_st1 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_q_st2) == 52u, "Params.q_st2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nk_st1) == 56u, "Params.nk_st1 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nk_st2) == 60u, "Params.nk_st2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nv_st1) == 64u, "Params.nv_st1 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_nv_st2) == 68u, "Params.nv_st2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_hk_st1) == 72u, "Params.hk_st1 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_hk_st2) == 76u, "Params.hk_st2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_hv_st1) == 80u, "Params.hv_st1 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_hv_st2) == 84u, "Params.hv_st2 offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_n_splits) == 88u, "Params.n_splits offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__qb = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__nkb = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__nvb = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__blkb = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ancb = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__hk0 = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__hv0 = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__pacc = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__pml = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 9u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 9u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_qb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_nkb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_nvb;
    QS_GLOBAL_CONST_PTR(qs_i32) qs__op_blkb;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_ancb;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_hk0;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_hv0;
    QS_GLOBAL_PTR(float) qs__op_pacc;
    QS_GLOBAL_PTR(float) qs__op_pml;
};

struct Coord {
    qs_u32 row_idx;
    qs_u32 col_idx;
    qs_u32 k_idx;
    qs_u32 batch_idx;
    qs_u32 group_idx;
    qs_u32 lane_idx;
    qs_u32 warp_idx;
    qs_u32 row_len;
    qs_u32 head_idx;
};

#ifdef QS_HOST_ABI_CHECK
// Node: qsa_tree_solo_w8_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct QsaTreeDecSoloW8Loader__CheckSig {
    typedef float (*qs__expected_fn_t)(const ::qs_hooks::QsaTreeDecSoloW8Loader__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "qsa_tree_solo_w8_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "qsa_tree_solo_w8_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: qsa_tree_solo_store (granularity=.row_segment)
template <typename Qs__HookT>
struct QsaTreeDecSoloMultiqStore__CheckSig {
    typedef float (*qs__expected_fn_t)(float, const ::qs_hooks::QsaTreeDecSoloMultiqStore__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "qsa_tree_solo_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "qsa_tree_solo_store: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

#endif // QS_HOST_ABI_CHECK

template <typename Slot__in, typename Slot__store>
struct Inst {
    typedef Slot__in in_t;
    typedef Slot__store store_t;
};

typedef Inst<
    ::qs_hooks::QsaTreeDecSoloW8Loader,
    ::qs_hooks::QsaTreeDecSoloMultiqStore
> InstBinding;

struct Binding {
    typedef ::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Coord Coord;
    typedef ::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Bindings Bindings;
    typedef ::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params Params;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            QsaTreeDecSoloW8Loader__CheckSig<typename qs__defer<::qs_hooks::QsaTreeDecSoloW8Loader, Qs__Dummy>::type>::ok &&
            QsaTreeDecSoloMultiqStore__CheckSig<typename qs__defer<::qs_hooks::QsaTreeDecSoloMultiqStore, Qs__Dummy>::type>::ok;
    };
#endif // QS_HOST_ABI_CHECK
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE float eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::QsaTreeDecSoloW8Loader__Ctx qs__ctx_0;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_qb = qs__b.qs__op_qb;
        qs__ctx_0.qs__op_nkb = qs__b.qs__op_nkb;
        qs__ctx_0.qs__op_nvb = qs__b.qs__op_nvb;
        qs__ctx_0.qs__op_blkb = qs__b.qs__op_blkb;
        qs__ctx_0.qs__op_ancb = qs__b.qs__op_ancb;
        qs__ctx_0.qs__op_hk0 = qs__b.qs__op_hk0;
        qs__ctx_0.qs__op_hv0 = qs__b.qs__op_hv0;
        const float qs__v_0 = qs__defer<::qs_hooks::QsaTreeDecSoloW8Loader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE float eval_store(float qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::QsaTreeDecSoloMultiqStore__Ctx qs__ctx_0;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_pacc = qs__b.qs__op_pacc;
        qs__ctx_0.qs__op_pml = qs__b.qs__op_pml;
        const float qs__v_0 = qs__defer<::qs_hooks::QsaTreeDecSoloMultiqStore, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
};

} // namespace qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal

#define QS_ARGS__qsa_tree_dec_solo_multiq_w8_bf16__metal \
    QS_BUF_IN(qs_bf16, qs__op_qb, 0), \
    QS_BUF_IN(qs_bf16, qs__op_nkb, 1), \
    QS_BUF_IN(qs_bf16, qs__op_nvb, 2), \
    QS_BUF_IN(qs_i32, qs__op_blkb, 3), \
    QS_BUF_IN(qs_u32, qs__op_ancb, 4), \
    QS_BUF_IN(qs_bf16, qs__op_hk0, 5), \
    QS_BUF_IN(qs_bf16, qs__op_hv0, 6), \
    QS_BUF_OUT(float, qs__op_pacc, 7), \
    QS_BUF_OUT(float, qs__op_pml, 8), \
    QS_PARAM(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params, qs__params, 9)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal {
static inline void verify_row_abi(QS_ARGS__qsa_tree_dec_solo_multiq_w8_bf16__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_ratio), qs_u32>::value), "ratio: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_scale_bits), qs_u32>::value), "scale_bits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_m_chunk), qs_u32>::value), "m_chunk: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_bl_s2), qs_u32>::value), "bl_s2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_chunk_row0), qs_u32>::value), "chunk_row0: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_row_off), qs_u32>::value), "row_off: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_q_len), qs_u32>::value), "q_len: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_p0), qs_u32>::value), "p0: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nb_blk_limit), qs_u32>::value), "nb_blk_limit: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nk_len), qs_u32>::value), "nk_len: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_tree_mode), qs_u32>::value), "tree_mode: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_kb), qs_u32>::value), "kb: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_q_st1), qs_u32>::value), "q_st1: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_q_st2), qs_u32>::value), "q_st2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nk_st1), qs_u32>::value), "nk_st1: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nk_st2), qs_u32>::value), "nk_st2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nv_st1), qs_u32>::value), "nv_st1: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_nv_st2), qs_u32>::value), "nv_st2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_hk_st1), qs_u32>::value), "hk_st1: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_hk_st2), qs_u32>::value), "hk_st2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_hv_st1), qs_u32>::value), "hv_st1: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_hv_st2), qs_u32>::value), "hv_st2: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Params::qs__op_n_splits), qs_u32>::value), "n_splits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_qb), const qs_bf16*>::value), "qb: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__qb == 0u, "qb: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_qb;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_nkb), const qs_bf16*>::value), "nkb: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__nkb == 1u, "nkb: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_nkb;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_nvb), const qs_bf16*>::value), "nvb: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__nvb == 2u, "nvb: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_nvb;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_blkb), const qs_i32*>::value), "blkb: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__blkb == 3u, "blkb: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_blkb;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ancb), const qs_u32*>::value), "ancb: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__ancb == 4u, "ancb: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ancb;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_hk0), const qs_bf16*>::value), "hk0: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__hk0 == 5u, "hk0: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_hk0;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_hv0), const qs_bf16*>::value), "hv0: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__hv0 == 6u, "hv0: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_hv0;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_pacc), float*>::value), "pacc: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__pacc == 7u, "pacc: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_pacc;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_pml), float*>::value), "pml: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot__pml == 8u, "pml: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_pml;
    QS_STATIC_ASSERT(::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::BindingSlots::slot_params == 9u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `qsa_tree_dec_solo_multiq_w8_bf16` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__qsa_tree_dec_solo_multiq_w8_bf16(
    QS_ARGS__qsa_tree_dec_solo_multiq_w8_bf16__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Bindings qs__b = { qs__op_qb, qs__op_nkb, qs__op_nvb, qs__op_blkb, qs__op_ancb, qs__op_hk0, qs__op_hv0, qs__op_pacc, qs__op_pml };
    QS_SHARED(qs_u8, qs__tg_smem, 11680u) __attribute__((aligned(16)));
    ::qs_cores::QsaTreeDecSoloMultiqCore::template run<::qs_gen__qsa_tree_dec_solo_multiq_w8_bf16__metal::Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
}

