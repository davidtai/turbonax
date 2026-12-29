// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Tree/Chain Split-KV Verify Attention Partials Core (`QsaTreeDecodePartsCore`, `L275`).
//
// Exact 0-ULP port of `src/attention/qsa.metal` (`QSA_KERNEL == 16`, `tnx_qsa_tree_decode_parts`,
// `T=bfloat16, GQA=8, CH=32, NS=65, TREE_MODE=1`, `HD=256`):
//   - TG-shared K/V (`k_tg[8][32]`, `v_tg[8][32]`, `8,352 B` SMEM <= `16 KiB`), reading
//     historical KV (`hk`, `hv`, `[1, Hk, >=p0, 256]`) and new tokens (`nk`, `nv`, `[1, Hk, nk_len, 256]`).
//   - Writes `pacc [Hq, qL, NS, 256]` f32 and `pml [Hq, qL, NS, 2]` f32 in `QsaSmallSMergeCore` layout.
//   - Reuses `qs_qsa_decode_detail::unpack8_f32` and `reduce8` from `qsa_decode_core.qkh.hpp`.
//
// Grid: `(NS, Hk, qL)` threadgroups, Threadgroup: `(GQA * 32, 1, 1)` (`(256, 1, 1)`).
// Zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_TREE_DECODE_PARTS_CORE_QKH_HPP
#define QS_QSA_TREE_DECODE_PARTS_CORE_QKH_HPP

#include "qsa/qsa_decode_core.qkh.hpp"
#include "common/split_attn_nonfinite.qkh.hpp"

namespace qs_qsa_tree_dec_detail {

struct TreeDecSmem {
    qs_i32 nsel_tg;
    qs_i32 n_anc_tg;
    qs_i32 pad0;
    qs_i32 pad1;
    qs_i32 anc_pos[32];
    qs_u32 k_tg[8][32 * 4]; // 8 * 32 * uint4 = 4,096 B
    qs_u32 v_tg[8][32 * 4]; // 8 * 32 * uint4 = 4,096 B
    qs_u8 tok_ok_tg[16];
};
static_assert(sizeof(TreeDecSmem) == 8352u, "TreeDecSmem size mismatch");

} // namespace qs_qsa_tree_dec_detail

namespace qs_hooks {

template <bool kTreeModeV>
struct QsaTreeDecodePartsBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kGqa = TNX_QSA_GQA_SERVED;
    QS_STATIC_CONSTEXPR bool kTreeMode = kTreeModeV;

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
    static QS_DEVICE QS_FORCEINLINE uint load_anc_mask(QS_CONST_REF(Bindings) b, int s) {
        return reinterpret_cast<const device uint*>(b.qs__op_anc_mask)[s];
    }

    static QS_DEVICE QS_FORCEINLINE bool ptr_is_vec16(
        const device bfloat* ptr, long s1, long s2, long s3
    ) {
        return (reinterpret_cast<ulong>(ptr) & 15ul) == 0ul && s3 == 1l &&
            (s1 & 7l) == 0l && (s2 & 7l) == 0l;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 load_vec8_u4(
        const device bfloat* ptr, long rb, long s3, ushort lane, bool is_vec
    ) {
        if (is_vec) {
            return *(reinterpret_cast<const device uint4*>(ptr + rb) + lane);
        }
        const long l0 = (long)(lane * 8u);
        uint4 res = uint4(0u);
        #pragma clang loop unroll(disable)
        for (int d = 0; d < 4; ++d) {
            const bfloat e0 = ptr[rb + (l0 + (long)(2 * d)) * s3];
            const bfloat e1 = ptr[rb + (l0 + (long)(2 * d + 1)) * s3];
            const uint w = as_type<uint>(metal::vec<bfloat, 2>(e0, e1));
            res = uint4(res.y, res.z, res.w, w);
        }
        return res;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_qsa_decode_detail::F32x8 load_q8(
        QS_CONST_REF(Bindings) b, long q_base, long q_s1, long q_s2, long q_s3, ushort lane
    ) {
        const device bfloat* q = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        const bool is_vec = ptr_is_vec16(q, q_s1, q_s2, q_s3);
        return ::qs_qsa_decode_detail::unpack8_f32(load_vec8_u4(q, q_base, q_s3, lane, is_vec));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_hk8(
        QS_CONST_REF(Bindings) b, long rb, long s3, ushort lane, bool is_vec
    ) {
        return load_vec8_u4(reinterpret_cast<const device bfloat*>(b.qs__op_hk), rb, s3, lane, is_vec);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_hv8(
        QS_CONST_REF(Bindings) b, long rb, long s3, ushort lane, bool is_vec
    ) {
        return load_vec8_u4(reinterpret_cast<const device bfloat*>(b.qs__op_hv), rb, s3, lane, is_vec);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nk8(
        QS_CONST_REF(Bindings) b, long rb, long s3, ushort lane, bool is_vec
    ) {
        return load_vec8_u4(reinterpret_cast<const device bfloat*>(b.qs__op_nk), rb, s3, lane, is_vec);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_nv8(
        QS_CONST_REF(Bindings) b, long rb, long s3, ushort lane, bool is_vec
    ) {
        return load_vec8_u4(reinterpret_cast<const device bfloat*>(b.qs__op_nv), rb, s3, lane, is_vec);
    }
#endif
};

struct QsaTreeDecodePartsTreeBf16Loader {
    typedef QsaTreeDecodePartsBf16Loader<true> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return Impl::apply(ctx);
    }
};

struct QsaTreeDecodePartsLinearBf16Loader {
    typedef QsaTreeDecodePartsBf16Loader<false> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return Impl::apply(ctx);
    }
};

struct QsaTreeDecodePartsStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pacc[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pacc8(
        QS_CONST_REF(Bindings) b, long pidx, ushort lane, float4 lo, float4 hi
    ) {
        device float* pa = reinterpret_cast<device float*>(b.qs__op_pacc) + pidx * 256l + (long)lane * 8l;
        *reinterpret_cast<device float4*>(pa) = lo;
        *reinterpret_cast<device float4*>(pa + 4) = hi;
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

struct QsaTreeDecodePartsCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (qs_u32)sizeof(::qs_qsa_tree_dec_detail::TreeDecSmem);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int GQA = LoaderT::kGqa;
        constexpr bool TREE_MODE = LoaderT::kTreeMode;

        const int qL = int(p.qs__op_q_len);
        const int nk_len = int(p.qs__op_nk_len);
        const int hk_id = int(QS_BLOCK_IDX_Y());
        const int s = int(QS_BLOCK_IDX_Z());
        const int split = int(QS_BLOCK_IDX_X());
        const int NS = int(p.qs__op_ns);
        constexpr int CH = TNX_QSA_DECODE_CH;
        if (split >= NS || s >= qL || int(p.qs__op_ch) != CH) return;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const int sgid = int(QS_HW_WARP_ID());
        const int tix = int(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const int head = hk_id * GQA + sgid;

        const int p0 = p.qs__op_p0;
        const int RATIO = int(p.qs__op_ratio);
        const int KB = int(p.qs__op_kb);
        const float scale_log2e = p.qs__op_scale * 1.44269504088896340736f;
        const int nb_blk_limit = p.qs__op_nb_blk_limit;

        const long bl_s1 = (long)p.qs__op_bl_s1;
        const long bl_s2 = (long)p.qs__op_bl_s2;
        const long bl_off = (long)s * bl_s1;

        threadgroup ::qs_qsa_tree_dec_detail::TreeDecSmem& sm =
            *reinterpret_cast<threadgroup ::qs_qsa_tree_dec_detail::TreeDecSmem*>(smem_raw);
        threadgroup uint4 (*k_tg)[32] = reinterpret_cast<threadgroup uint4 (*)[32]>(sm.k_tg);
        threadgroup uint4 (*v_tg)[32] = reinterpret_cast<threadgroup uint4 (*)[32]>(sm.v_tg);

        if (tix == 0) {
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
            sm.nsel_tg = lo_b;
            if constexpr (TREE_MODE) {
                const uint msk = LoaderT::load_anc_mask(b, s);
                int na = 0;
                const int lim = metal::min(nk_len, 32);
                for (int u = 0; u < lim; ++u) {
                    if ((msk >> u) & 1u) sm.anc_pos[na++] = p0 + u;
                }
                sm.n_anc_tg = na;
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int nsel = sm.nsel_tg;
        const int sel_len = nsel * RATIO;

        int n_anc = 0;
        int hist_complete = 0;
        int n_htail = 0;
        int tail_start = 0;
        int tok_end = 0;
        int n_htail_eff = 0;
        int n_anc_tail_off = 0;
        int n_extra_node = 0;
        int L = 0;

        if constexpr (TREE_MODE) {
            n_anc = sm.n_anc_tg;
            hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
            tail_start = hist_complete * RATIO;
            n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
            n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
            if (n_extra_node > 0) {
                n_anc_tail_off = n_extra_node * RATIO - n_htail;
                n_htail_eff = 0;
            } else {
                n_anc_tail_off = 0;
                n_htail_eff = n_htail;
            }
            const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
            L = sel_len + n_htail_eff + n_anc_tail;
        } else {
            const int p_tok = p0 + s;
            const int complete = (p_tok + 1 > 0) ? ((p_tok + 1) / RATIO) : 0;
            tail_start = complete * RATIO;
            tok_end = metal::min(p_tok + 1, p0 + qL);
            const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
            L = (tok_end > 0) ? (sel_len + ntail) : 0;
        }

        const int j_lo = split * CH;
        const int j_hi = metal::min(j_lo + CH, L);

        float m_acc = -INFINITY;
        float l_acc = 0.0f;
        float4 acc_lo = float4(0.0f);
        float4 acc_hi = float4(0.0f);

        if (j_lo < j_hi) {
            const long q_base = (long)head * (long)p.qs__op_q_s1 + (long)s * (long)p.qs__op_q_s2;
            ::qs_qsa_decode_detail::F32x8 qf = LoaderT::load_q8(
                b, q_base, (long)p.qs__op_q_s1, (long)p.qs__op_q_s2, (long)p.qs__op_q_s3, lane);
            qf.lo *= scale_log2e;
            qf.hi *= scale_log2e;

            const long hk_base = (long)hk_id * (long)p.qs__op_hk_s1;
            const long hv_base = (long)hk_id * (long)p.qs__op_hv_s1;
            const long nk_base = (long)hk_id * (long)p.qs__op_nk_s1;
            const long nv_base = (long)hk_id * (long)p.qs__op_nv_s1;
            const bool hk_vec = (p0 > 0) && LoaderT::ptr_is_vec16(
                reinterpret_cast<const device bfloat*>(b.qs__op_hk), (long)p.qs__op_hk_s1, (long)p.qs__op_hk_s2, (long)p.qs__op_hk_s3);
            const bool hv_vec = (p0 > 0) && LoaderT::ptr_is_vec16(
                reinterpret_cast<const device bfloat*>(b.qs__op_hv), (long)p.qs__op_hv_s1, (long)p.qs__op_hv_s2, (long)p.qs__op_hv_s3);
            const bool nk_vec = LoaderT::ptr_is_vec16(
                reinterpret_cast<const device bfloat*>(b.qs__op_nk), (long)p.qs__op_nk_s1, (long)p.qs__op_nk_s2, (long)p.qs__op_nk_s3);
            const bool nv_vec = LoaderT::ptr_is_vec16(
                reinterpret_cast<const device bfloat*>(b.qs__op_nv), (long)p.qs__op_nv_s1, (long)p.qs__op_nv_s2, (long)p.qs__op_nv_s3);

            const int kL_tot = p0 + nk_len;
            constexpr int n_bi = CH >> 3;
            for (int bi = 0; bi < n_bi; ++bi) {
                const int jb = j_lo + bi * 8;
                if (jb >= j_hi) break;
                if (bi > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                for (int i = sgid; i < 8; i += GQA) {
                    const int vi = jb + i;
                    int pos_raw = 0;
                    bool ok_t = false;
                    if (vi < j_hi) {
                        if constexpr (TREE_MODE) {
                            if (vi < sel_len) {
                                const int b_i = vi / RATIO;
                                const int r_in_b = vi - b_i * RATIO;
                                const int b_id = LoaderT::load_block(b, bl_off + (long)b_i * (long)p.qs__op_bl_s2);
                                if (nb_blk_limit > 0 && b_id >= hist_complete) {
                                    if (b_id < hist_complete + n_extra_node) {
                                        const int slot = (b_id - hist_complete) * RATIO + r_in_b;
                                        if (slot < n_htail) {
                                            pos_raw = tail_start + slot;
                                            ok_t = (pos_raw >= 0 && pos_raw < p0);
                                        } else {
                                            const int ai = slot - n_htail;
                                            pos_raw = (ai < n_anc) ? sm.anc_pos[ai] : 0;
                                            ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                                        }
                                    } else {
                                        ok_t = false;
                                    }
                                } else {
                                    pos_raw = b_id * RATIO + r_in_b;
                                    ok_t = (pos_raw >= 0 && pos_raw < p0);
                                }
                            } else if (vi < sel_len + n_htail_eff) {
                                pos_raw = tail_start + (vi - sel_len);
                                ok_t = (pos_raw >= 0 && pos_raw < p0);
                            } else {
                                const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
                                pos_raw = (ai < n_anc) ? sm.anc_pos[ai] : 0;
                                ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                            }
                        } else {
                            if (vi < sel_len) {
                                const int b_i = vi / RATIO;
                                pos_raw = LoaderT::load_block(b, bl_off + (long)b_i * (long)p.qs__op_bl_s2) * RATIO + (vi - b_i * RATIO);
                            } else {
                                pos_raw = tail_start + (vi - sel_len);
                            }
                            ok_t = (pos_raw >= 0 && pos_raw < tok_end);
                        }
                    }
                    if (lane == 0u) sm.tok_ok_tg[i] = ok_t ? 1u : 0u;
                    if (ok_t) {
                        const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
                        if (pos < p0) {
                            k_tg[i][lane] = LoaderT::load_hk8(b, hk_base + (long)pos * (long)p.qs__op_hk_s2, (long)p.qs__op_hk_s3, lane, hk_vec);
                            v_tg[i][lane] = LoaderT::load_hv8(b, hv_base + (long)pos * (long)p.qs__op_hv_s2, (long)p.qs__op_hv_s3, lane, hv_vec);
                        } else {
                            k_tg[i][lane] = LoaderT::load_nk8(b, nk_base + (long)(pos - p0) * (long)p.qs__op_nk_s2, (long)p.qs__op_nk_s3, lane, nk_vec);
                            v_tg[i][lane] = LoaderT::load_nv8(b, nv_base + (long)(pos - p0) * (long)p.qs__op_nv_s2, (long)p.qs__op_nv_s3, lane, nv_vec);
                        }
                    } else {
                        k_tg[i][lane] = uint4(0u);
                        v_tg[i][lane] = uint4(0u);
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                float4 part_lo, part_hi;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    const ::qs_qsa_decode_detail::F32x8 kf = ::qs_qsa_decode_detail::unpack8_f32(k_tg[i][lane]);
                    float a0 = qf.lo.x * kf.lo.x;
                    float a1 = qf.lo.y * kf.lo.y;
                    a0 = metal::fma(qf.lo.z, kf.lo.z, a0);
                    a1 = metal::fma(qf.lo.w, kf.lo.w, a1);
                    a0 = metal::fma(qf.hi.x, kf.hi.x, a0);
                    a1 = metal::fma(qf.hi.y, kf.hi.y, a1);
                    a0 = metal::fma(qf.hi.z, kf.hi.z, a0);
                    a1 = metal::fma(qf.hi.w, kf.hi.w, a1);
                    if (i < 4) part_lo[i] = a0 + a1;
                    else part_hi[i - 4] = a0 + a1;
                }
                const float total = ::qs_qsa_decode_detail::reduce8(part_lo, part_hi, lane);
                const bool lane_valid = (sm.tok_ok_tg[lane >> 2] != 0u) && (jb + int(lane >> 2) < j_hi);
                const float y = lane_valid ? total : -INFINITY;
                float bm = metal::max(y, metal::simd_shuffle_xor(y, ushort(4)));
                bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(8)));
                bm = metal::max(bm, metal::simd_shuffle_xor(bm, ushort(16)));
                const float m_new = metal::max(m_acc, bm);
                const float factor = (m_acc == -INFINITY) ? 0.0f : metal::exp2(m_acc - m_new);
                const float p_wt = (y == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                float lb = p_wt + metal::simd_shuffle_xor(p_wt, ushort(4));
                lb += metal::simd_shuffle_xor(lb, ushort(8));
                lb += metal::simd_shuffle_xor(lb, ushort(16));
                l_acc = l_acc * factor + lb;
                m_acc = m_new;
                acc_lo *= factor;
                acc_hi *= factor;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    const ::qs_qsa_decode_detail::F32x8 vf = ::qs_qsa_decode_detail::unpack8_f32(v_tg[i][lane]);
                    const float pi = metal::simd_shuffle(p_wt, ushort(4 * i));
                    acc_lo = metal::fma(float4(pi), vf.lo, acc_lo);
                    acc_hi = metal::fma(float4(pi), vf.hi, acc_hi);
                }
            }
            if (l_acc == 0.0f) {
                const bool q_nf =
                    qs_is_nonfinite_f32(qf.lo.x) | qs_is_nonfinite_f32(qf.lo.y) |
                    qs_is_nonfinite_f32(qf.lo.z) | qs_is_nonfinite_f32(qf.lo.w) |
                    qs_is_nonfinite_f32(qf.hi.x) | qs_is_nonfinite_f32(qf.hi.y) |
                    qs_is_nonfinite_f32(qf.hi.z) | qs_is_nonfinite_f32(qf.hi.w);
                if (metal::simd_any(q_nf)) {
                    m_acc = qs_qnan_f32();
                    l_acc = qs_qnan_f32();
                }
            }
        }

        const long pidx = ((long)head * (long)qL + (long)s) * (long)NS + (long)split;
        StoreT::store_pacc8(b, pidx, lane, acc_lo, acc_hi);
        if (lane == 0u) {
            const ::qs_hooks::QsSplitAttnRule::MlPair ml =
                ::qs_hooks::QsSplitAttnRule::canonical_ml(m_acc, l_acc);
            StoreT::store_pml(b, pidx, ml.m, ml.l);
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_TREE_DECODE_PARTS_CORE_QKH_HPP
