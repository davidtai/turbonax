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
        constexpr qs_u32 union_bytes = (qs_u32(MAX_W) * 2048u > 8192u) ? (qs_u32(MAX_W) * 2048u) : 8192u;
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
        constexpr int K37_MAX_KB = 512;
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

        // Step 1: per-query nsel_tot, nsel_h (< hist_complete), and tree ancestors.
        if (tix < qL) {
            const int w = tix;
            if (KB == 0) {
                sm.nsel_tot[w] = 0;
                sm.nsel_h[w] = hist_complete;
            } else {
                const long bl_off_w = (long)(row_off + w) * bl_s2;
                int lo_b = 0;
                int hi_b = KB;
                while (lo_b < hi_b) {
                    const int mid_b = (lo_b + hi_b) >> 1;
                    if (blkb[bl_off_w + (long)mid_b] != 0x7fffffff) {
                        lo_b = mid_b + 1;
                    } else {
                        hi_b = mid_b;
                    }
                }
                const int nt = lo_b;
                sm.nsel_tot[w] = nt;
                int lo_h = 0;
                int hi_h = nt;
                while (lo_h < hi_h) {
                    const int mid_h = (lo_h + hi_h) >> 1;
                    if (blkb[bl_off_w + (long)mid_h] < hist_complete) {
                        lo_h = mid_h + 1;
                    } else {
                        hi_h = mid_h;
                    }
                }
                sm.nsel_h[w] = lo_h;
            }
            if (tree_mode != 0) {
                const uint msk = ancb[row_off + w];
                int na = 0;
                const int lim = min(nk_len, 16);
                for (int u = 0; u < lim; ++u) {
                    if ((msk >> u) & 1u) sm.anc_pos[w][na++] = p0 + u;
                }
                sm.n_anc[w] = na;
            } else {
                sm.n_anc[w] = 0;
            }
        }
        if (tix < 16) sm.part2_mask[tix] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: cooperatively cache sorted history block lists into SMEM + check identical fast path.
        const int n0 = sm.nsel_h[0];
        if (KB == 0) {
            if (lane == 0u) sm.diff_sg[sgid] = 0u;
            if (split == NS - 1 && tix == 0) {
                for (int w = 0; w < qL; ++w) {
                    const uchar wbit = uchar(1u << w);
                    for (int rel = 0; rel < n_htail; ++rel) {
                        if (rel < 16) sm.part2_mask[rel] |= wbit;
                    }
                    if (tree_mode != 0) {
                        const int n_anc_w = sm.n_anc[w];
                        for (int ai = 0; ai < n_anc_w; ++ai) {
                            const int pos_raw = sm.anc_pos[w][ai];
                            if (pos_raw >= p0 && pos_raw < kL_tot) {
                                const int rel = pos_raw - tail_start_h;
                                if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= wbit;
                            }
                        }
                    } else {
                        const int tok_end_w = min(p0 + w + 1, p0 + qL);
                        for (int pos_raw = p0; pos_raw < tok_end_w; ++pos_raw) {
                            const int rel = pos_raw - tail_start_h;
                            if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= wbit;
                        }
                    }
                }
            }
        } else {
            bool lens_eq = true;
            for (int w = 1; w < qL; ++w) {
                if (sm.nsel_h[w] != n0) lens_eq = false;
            }
            uint any_diff = lens_eq ? 0u : 1u;
            const long bl_off0 = (long)row_off * bl_s2;
            int v0_0 = 0;
            int v0_1 = 0;
            if (tix < n0 && tix < K37_MAX_KB) {
                v0_0 = blkb[bl_off0 + (long)tix];
                sm.b_sm[0][tix] = v0_0;
            }
            if (tix + 256 < n0 && tix + 256 < K37_MAX_KB) {
                v0_1 = blkb[bl_off0 + (long)(tix + 256)];
                sm.b_sm[0][tix + 256] = v0_1;
            }
            for (int w = 1; w < qL; ++w) {
                const int nw = sm.nsel_h[w];
                const long bl_off_w = (long)(row_off + w) * bl_s2;
                if (tix < nw && tix < K37_MAX_KB) {
                    const int vw = blkb[bl_off_w + (long)tix];
                    sm.b_sm[w][tix] = vw;
                    if (lens_eq && vw != v0_0) any_diff = 1u;
                }
                if (tix + 256 < nw && tix + 256 < K37_MAX_KB) {
                    const int vw = blkb[bl_off_w + (long)(tix + 256)];
                    sm.b_sm[w][tix + 256] = vw;
                    if (lens_eq && vw != v0_1) any_diff = 1u;
                }
            }
            const uint sg_diff = simd_any(any_diff != 0u) ? 1u : 0u;
            if (lane == 0u) sm.diff_sg[sgid] = sg_diff;

            if (split == NS - 1 && tix == 0) {
                for (int w = 0; w < qL; ++w) {
                    const long bl_off_w = (long)(row_off + w) * bl_s2;
                    const int nsel_w = sm.nsel_tot[w];
                    const int nsel_hw = sm.nsel_h[w];
                    const int sel_len_w = nsel_w * RATIO;
                    if (tree_mode != 0) {
                        const int n_anc_w = sm.n_anc[w];
                        const int n_extra_node_w = (nb_blk_limit > 0) ? ((n_htail + n_anc_w) / RATIO) : 0;
                        const int n_anc_tail_off_w = (n_extra_node_w > 0) ? (n_extra_node_w * RATIO - n_htail) : 0;
                        const int n_htail_eff_w = (n_extra_node_w > 0) ? 0 : n_htail;
                        const int n_anc_tail_w = (n_anc_w > n_anc_tail_off_w) ? (n_anc_w - n_anc_tail_off_w) : 0;
                        const int L_w = sel_len_w + n_htail_eff_w + n_anc_tail_w;
                        for (int vi = nsel_hw * RATIO; vi < L_w; ++vi) {
                            int pos_raw = 0;
                            bool ok_t = false;
                            if (vi < sel_len_w) {
                                const int b_i = vi / RATIO;
                                const int r_in_b = vi - b_i * RATIO;
                                const int b_id_val = blkb[bl_off_w + (long)b_i];
                                if (nb_blk_limit > 0 && b_id_val >= hist_complete) {
                                    if (b_id_val < hist_complete + n_extra_node_w) {
                                        const int slot = (b_id_val - hist_complete) * RATIO + r_in_b;
                                        if (slot < n_htail) {
                                            pos_raw = tail_start_h + slot;
                                            ok_t = (pos_raw >= 0 && pos_raw < p0);
                                        } else {
                                            const int ai = slot - n_htail;
                                            pos_raw = (ai < n_anc_w) ? sm.anc_pos[w][ai] : 0;
                                            ok_t = (ai < n_anc_w && pos_raw >= p0 && pos_raw < kL_tot);
                                        }
                                    } else {
                                        ok_t = false;
                                    }
                                } else {
                                    pos_raw = b_id_val * RATIO + r_in_b;
                                    ok_t = (pos_raw >= 0 && pos_raw < p0);
                                }
                            } else if (vi < sel_len_w + n_htail_eff_w) {
                                pos_raw = tail_start_h + (vi - sel_len_w);
                                ok_t = (pos_raw >= 0 && pos_raw < p0);
                            } else {
                                const int ai = n_anc_tail_off_w + (vi - sel_len_w - n_htail_eff_w);
                                pos_raw = (ai < n_anc_w) ? sm.anc_pos[w][ai] : 0;
                                ok_t = (ai < n_anc_w && pos_raw >= p0 && pos_raw < kL_tot);
                            }
                            if (ok_t) {
                                const int rel = pos_raw - tail_start_h;
                                if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= uchar(1u << w);
                            }
                        }
                    } else {
                        const int p_w = p0 + w;
                        const int complete_w = (p_w + 1 > 0) ? ((p_w + 1) / RATIO) : 0;
                        const int tail_start_w = complete_w * RATIO;
                        const int tok_end_w = min(p_w + 1, p0 + qL);
                        const int ntail_w = (tok_end_w > tail_start_w) ? (tok_end_w - tail_start_w) : 0;
                        const int L_w = (tok_end_w > 0) ? (sel_len_w + ntail_w) : 0;
                        for (int vi = nsel_hw * RATIO; vi < L_w; ++vi) {
                            int pos_raw = 0;
                            if (vi < sel_len_w) {
                                const int b_i = vi / RATIO;
                                pos_raw = blkb[bl_off_w + (long)b_i] * RATIO + (vi - b_i * RATIO);
                            } else {
                                pos_raw = tail_start_w + (vi - sel_len_w);
                            }
                            if (pos_raw >= 0 && pos_raw < tok_end_w) {
                                const int rel = pos_raw - tail_start_h;
                                if (rel >= 0 && rel < 16) sm.part2_mask[rel] |= uchar(1u << w);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tot_diff = 0u;
#pragma clang loop unroll(full)
        for (int s_i = 0; s_i < 8; ++s_i) tot_diff |= sm.diff_sg[s_i];

        // Step 3: construct this split's union slice sm.slice_uni[0..n_u-1].
        int n_u = 0;
        if (KB == 0) {
            const int U = hist_complete;
            const int u_lo = (NS == 40) ? ((U * split) / 40) : ((U * split) / NS);
            const int u_hi = (NS == 40) ? ((U * (split + 1)) / 40) : ((U * (split + 1)) / NS);
            n_u = min(u_hi - u_lo, K37_SLICE_CAP);
            const uint full_mask = (1u << qL) - 1u;
            for (int u = tix; u < n_u; u += 256) {
                sm.slice_uni[u] = (uint(u_lo + u) << K37_WMASK_BITS) | full_mask;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (tot_diff == 0u) {
            const int U = min(n0, K37_MAX_KB);
            const int u_lo = (NS == 40) ? ((U * split) / 40) : ((U * split) / NS);
            const int u_hi = (NS == 40) ? ((U * (split + 1)) / 40) : ((U * (split + 1)) / NS);
            n_u = min(u_hi - u_lo, K37_SLICE_CAP);
            const uint full_mask = (1u << qL) - 1u;
            for (int u = tix; u < n_u; u += 256) {
                const int bx = sm.b_sm[0][u_lo + u];
                sm.slice_uni[u] = (bx >= 0) ? ((uint(bx) << K37_WMASK_BITS) | full_mask) : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            auto has_blk = [&](int w_tgt, int x) -> bool {
                int lo = 0;
                int hi = min(sm.nsel_h[w_tgt], K37_MAX_KB);
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    const int mv = sm.b_sm[w_tgt][mid];
                    if (mv < x) lo = mid + 1;
                    else hi = mid;
                }
                return (lo < min(sm.nsel_h[w_tgt], K37_MAX_KB)) && (sm.b_sm[w_tgt][lo] == x);
            };

            uint2 mp0 = uint2(0u), mp1 = uint2(0u), mp2 = uint2(0u), mp3 = uint2(0u);
            uint2 mp4 = uint2(0u), mp5 = uint2(0u), mp6 = uint2(0u), mp7 = uint2(0u);
            int so0 = 0, so1 = 0, so2 = 0, so3 = 0, so4 = 0, so5 = 0, so6 = 0, so7 = 0;

            auto dedup_w = [&](int w, thread uint2& mp, thread int& so) __attribute__((always_inline)) {
                int cnt = 0;
                if (w < qL) {
                    const int nw = min(sm.nsel_h[w], K37_MAX_KB);
                    const int idx0 = 2 * tix;
                    if (idx0 < nw) {
                        const int x = sm.b_sm[w][idx0];
                        if (x >= 0) {
                            bool dup = false;
                            for (int v = 0; v < w; ++v) {
                                if (has_blk(v, x)) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                uint msk = (1u << w);
                                for (int v = w + 1; v < qL; ++v) {
                                    if (has_blk(v, x)) msk |= (1u << v);
                                }
                                mp.x = (uint(x) << K37_WMASK_BITS) | msk;
                                cnt += 1;
                            }
                        }
                    }
                    const int idx1 = 2 * tix + 1;
                    if (idx1 < nw) {
                        const int x = sm.b_sm[w][idx1];
                        if (x >= 0) {
                            bool dup = false;
                            for (int v = 0; v < w; ++v) {
                                if (has_blk(v, x)) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                uint msk = (1u << w);
                                for (int v = w + 1; v < qL; ++v) {
                                    if (has_blk(v, x)) msk |= (1u << v);
                                }
                                mp.y = (uint(x) << K37_WMASK_BITS) | msk;
                                cnt += 1;
                            }
                        }
                    }
                }
                so = simd_prefix_exclusive_sum(cnt);
                const int sg_s = simd_sum(cnt);
                if (lane == 0u) sm.sg_tot[w][sgid] = sg_s;
            };

            if constexpr (K37_MAX_W > 0) dedup_w(0, mp0, so0);
            if constexpr (K37_MAX_W > 1) dedup_w(1, mp1, so1);
            if constexpr (K37_MAX_W > 2) dedup_w(2, mp2, so2);
            if constexpr (K37_MAX_W > 3) dedup_w(3, mp3, so3);
            if constexpr (K37_MAX_W > 4) dedup_w(4, mp4, so4);
            if constexpr (K37_MAX_W > 5) dedup_w(5, mp5, so5);
            if constexpr (K37_MAX_W > 6) dedup_w(6, mp6, so6);
            if constexpr (K37_MAX_W > 7) dedup_w(7, mp7, so7);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0, sb4 = 0, sb5 = 0, sb6 = 0, sb7 = 0;
            int run_u = 0;
            auto prefix_w = [&](int w, thread int& sb) __attribute__((always_inline)) {
                int pref_sg = 0;
                const int w_start = run_u;
#pragma clang loop unroll(full)
                for (int s_i = 0; s_i < 8; ++s_i) {
                    if (s_i < sgid) pref_sg += sm.sg_tot[w][s_i];
                    run_u += sm.sg_tot[w][s_i];
                }
                sb = w_start + pref_sg;
            };
            if constexpr (K37_MAX_W > 0) prefix_w(0, sb0);
            if constexpr (K37_MAX_W > 1) prefix_w(1, sb1);
            if constexpr (K37_MAX_W > 2) prefix_w(2, sb2);
            if constexpr (K37_MAX_W > 3) prefix_w(3, sb3);
            if constexpr (K37_MAX_W > 4) prefix_w(4, sb4);
            if constexpr (K37_MAX_W > 5) prefix_w(5, sb5);
            if constexpr (K37_MAX_W > 6) prefix_w(6, sb6);
            if constexpr (K37_MAX_W > 7) prefix_w(7, sb7);

            const int U = run_u;
            const int u_lo = (NS == 40) ? ((U * split) / 40) : ((U * split) / NS);
            const int u_hi = (NS == 40) ? ((U * (split + 1)) / 40) : ((U * (split + 1)) / NS);
            n_u = min(u_hi - u_lo, K37_SLICE_CAP);

            auto scatter_w = [&](int sb, int so, uint2 mp) __attribute__((always_inline)) {
                int pos = sb + so;
                if (mp.x != 0u) {
                    if (pos >= u_lo && pos < u_lo + n_u) sm.slice_uni[pos - u_lo] = mp.x;
                    pos += 1;
                }
                if (mp.y != 0u) {
                    if (pos >= u_lo && pos < u_lo + n_u) sm.slice_uni[pos - u_lo] = mp.y;
                }
            };
            if constexpr (K37_MAX_W > 0) scatter_w(sb0, so0, mp0);
            if constexpr (K37_MAX_W > 1) scatter_w(sb1, so1, mp1);
            if constexpr (K37_MAX_W > 2) scatter_w(sb2, so2, mp2);
            if constexpr (K37_MAX_W > 3) scatter_w(sb3, so3, mp3);
            if constexpr (K37_MAX_W > 4) scatter_w(sb4, so4, mp4);
            if constexpr (K37_MAX_W > 5) scatter_w(sb5, so5, mp5);
            if constexpr (K37_MAX_W > 6) scatter_w(sb6, so6, mp6);
            if constexpr (K37_MAX_W > 7) scatter_w(sb7, so7, mp7);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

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

        const int n_tok1 = n_u * RATIO;
        const int n_tiles1 = (n_tok1 + 7) / 8;
        const int n_p2_cand = (split == NS - 1) ? min(n_htail + nk_len, 16) : 0;
        const int n_tiles2 = (n_p2_cand + 7) / 8;
        const int n_tiles_tot = n_tiles1 + n_tiles2;

        // For K37_MAX_W <= 5 (w2..w5), all WAcc accumulators stay in registers (0 B AGX stack)
        // in a single KV pass. For K37_MAX_W > 5 (w6, w8), keeping 6 or 8 WAcc structs live
        // across the KV tile loop spills 64 B (w6) or 160 B (w8) to thread stack; under
        // concurrent multi-TG execution, values parked on the stack come back as zero.
        // Splitting Phase 2 into 2 passes of K37_PASS_W = (K37_MAX_W + 1) / 2 queries
        // (3 for w6, 4 for w8) keeps every variant at 0 B stack with 0-ULP bit-exact math.
        constexpr int K37_NUM_PASSES = (K37_MAX_W <= 5) ? 1 : 2;
        constexpr int K37_PASS_W = (K37_MAX_W <= 5) ? K37_MAX_W : ((K37_MAX_W + 1) / 2);
        static_assert(K37_PASS_W <= 5, "K37_PASS_W must stay <= 5 to keep 0 B stack");

        auto run_kv_pass = [&](int w_base) __attribute__((always_inline)) {
            WAcc s0 = { -INFINITY, 0.0f, float4(0.0f), float4(0.0f) };
            WAcc s1 = { -INFINITY, 0.0f, float4(0.0f), float4(0.0f) };
            WAcc s2 = { -INFINITY, 0.0f, float4(0.0f), float4(0.0f) };
            WAcc s3 = { -INFINITY, 0.0f, float4(0.0f), float4(0.0f) };
            WAcc s4 = { -INFINITY, 0.0f, float4(0.0f), float4(0.0f) };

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
                if (ran_tile) threadgroup_barrier(mem_flags::mem_threadgroup);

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
                    if (w >= qL) return;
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
                    const float factor = (st.m == -INFINITY) ? 0.0f : exp2(st.m - m_new);
                    const float p_wt = (y == -INFINITY) ? 0.0f : exp2(y - m_new);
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

                if constexpr (K37_PASS_W > 0) accum_w(w_base + 0, s0);
                if constexpr (K37_PASS_W > 1) accum_w(w_base + 1, s1);
                if constexpr (K37_PASS_W > 2) accum_w(w_base + 2, s2);
                if constexpr (K37_PASS_W > 3) accum_w(w_base + 3, s3);
                if constexpr (K37_PASS_W > 4) accum_w(w_base + 4, s4);
            }

            const int s_glob_base = row_off - chunk_row0;
            uint empty_wmask = 0u;
            auto store_w = [&](int wi, int w, WAcc st) __attribute__((always_inline)) {
                if (w >= qL) return;
                const int s_glob = s_glob_base + w;
                if (s_glob >= M_chunk) return;
                const long pidx = ((long)head * (long)M_chunk + (long)s_glob) * (long)NS + (long)split;
                device float* pa = pacc + pidx * 256 + (long)lane * 8;
                *reinterpret_cast<device float4*>(pa) = st.a0;
                *reinterpret_cast<device float4*>(pa + 4) = st.a1;
                if (st.l <= 0.0f) empty_wmask |= (1u << uint(wi));
                if (lane == 0u) {
                    if (qs_is_nonfinite_f32(st.l) || qs_isnan_f32(st.m) || ((st.l > 0.0f) && qs_is_nonfinite_f32(st.m))) {
                        pml[pidx * 2] = qs_qnan_f32();
                        pml[pidx * 2 + 1] = qs_qnan_f32();
                    } else {
                        const bool empty = (st.l <= 0.0f);
                        pml[pidx * 2] = empty ? -INFINITY : st.m;
                        pml[pidx * 2 + 1] = empty ? 0.0f : st.l;
                    }
                }
            };
            if constexpr (K37_PASS_W > 0) store_w(0, w_base + 0, s0);
            if constexpr (K37_PASS_W > 1) store_w(1, w_base + 1, s1);
            if constexpr (K37_PASS_W > 2) store_w(2, w_base + 2, s2);
            if constexpr (K37_PASS_W > 3) store_w(3, w_base + 3, s3);
            if constexpr (K37_PASS_W > 4) store_w(4, w_base + 4, s4);

            // Single cold empty-row Q check (`empty_wmask` is warp-uniform; never taken on active splits,
            // runs after all `s0..s4` accumulators are dead so hot-loop register pressure is unchanged).
            if (empty_wmask != 0u) {
                for (int wi = 0; wi < K37_PASS_W; ++wi) {
                    if (((empty_wmask >> uint(wi)) & 1u) == 0u) continue;
                    const int w = w_base + wi;
                    const device bfloat* qp = qb + q_base0 + (long)w * q_st2 + long(lane * 8u);
                    bool q_nf = false;
#pragma clang loop unroll(full)
                    for (int qi = 0; qi < 8; ++qi) q_nf |= qs_is_nonfinite_f32(float(qp[qi]));
                    if (simd_any(q_nf)) {
                        const long pidx = ((long)head * (long)M_chunk + (long)(s_glob_base + w)) * (long)NS + (long)split;
                        device float* pa = pacc + pidx * 256 + (long)lane * 8;
                        *reinterpret_cast<device float4*>(pa) = float4(qs_qnan_f32());
                        *reinterpret_cast<device float4*>(pa + 4) = float4(qs_qnan_f32());
                        if (lane == 0u) {
                            pml[pidx * 2] = qs_qnan_f32();
                            pml[pidx * 2 + 1] = qs_qnan_f32();
                        }
                    }
                }
            }
        };

        if constexpr (K37_NUM_PASSES == 1) {
            run_kv_pass(0);
        } else {
#pragma clang loop unroll(disable)
            for (int w_pass = 0; w_pass < K37_NUM_PASSES; ++w_pass) {
                const int w_base = w_pass * K37_PASS_W;
                if (w_base >= qL) break;
                if (w_pass > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                run_kv_pass(w_base);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_TREE_DEC_SOLO_MULTIQ_CORE_QKH_HPP
