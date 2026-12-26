// SPDX-License-Identifier: Apache-2.0
// Composable Metal 4.0 BF16 QSA Select/Decode cores (oQ4e route):
//   1. SparseSelectPackedCore (qsa_select_topk)
//   2. SparseDecodePartsCore (qsa_gather_decode_partial_bf16)
//   3. SparseDecodeMergeCore (qsa_gather_decode_merge_bf16)

#ifndef QS_QSA_BF16_DECODE_SELECT_CORE_QKH_HPP
#define QS_QSA_BF16_DECODE_SELECT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_qsa_served_detail {

#if defined(__METAL_VERSION__)

static QS_DEVICE QS_FORCEINLINE uint ord_f32(float v) {
    if (metal::isnan(v)) return 0xFFFFFFFFu;
    if (v == 0.0f) return 0x80000000u;
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

static QS_DEVICE QS_FORCEINLINE float bf_lo(uint w) { return as_type<float>(w << 16); }
static QS_DEVICE QS_FORCEINLINE float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }

static QS_DEVICE QS_FORCEINLINE void unpack8_f32(uint4 r, thread float* f) {
    f[0] = bf_lo(r.x); f[1] = bf_hi(r.x);
    f[2] = bf_lo(r.y); f[3] = bf_hi(r.y);
    f[4] = bf_lo(r.z); f[5] = bf_hi(r.z);
    f[6] = bf_lo(r.w); f[7] = bf_hi(r.w);
}

template <typename ElemT>
static QS_DEVICE QS_FORCEINLINE uint4 pack8_elem(thread const ElemT* e) {
    return uint4(
        as_type<uint>(vec<ElemT, 2>(e[0], e[1])),
        as_type<uint>(vec<ElemT, 2>(e[2], e[3])),
        as_type<uint>(vec<ElemT, 2>(e[4], e[5])),
        as_type<uint>(vec<ElemT, 2>(e[6], e[7]))
    );
}

static QS_DEVICE QS_FORCEINLINE float reduce8(thread float* v, ushort lane) {
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8) != 0;
    const bool b2 = (lane & 4) != 0;
    float w[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        w[i] = (b4 ? v[i + 4] : v[i]) + simd_shuffle_xor(b4 ? v[i] : v[i + 4], 16);
    }
    float x[2];
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        x[i] = (b3 ? w[i + 2] : w[i]) + simd_shuffle_xor(b3 ? w[i] : w[i + 2], 8);
    }
    float y = (b2 ? x[1] : x[0]) + simd_shuffle_xor(b2 ? x[0] : x[1], 4);
    y += simd_shuffle_xor(y, 1);
    return y + simd_shuffle_xor(y, 2);
}

static QS_DEVICE QS_FORCEINLINE uint2 scan_packed(
    uint gt, uint eq, uint lane, uint sg, uint nsg, threadgroup uint* sums
) {
    const uint counts = gt | (eq << 16);
    const uint pre = metal::simd_prefix_exclusive_sum(counts);
    const uint total = metal::simd_sum(counts);
    if (lane == 0u) sums[sg] = total;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint group = (lane < nsg) ? sums[lane] : 0u;
    const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(group), sg);
    return uint2(pre + off, metal::simd_sum(group));
}


#endif

} // namespace qs_qsa_served_detail

namespace qs_hooks {

// ── 1. Hooks for `SparseSelectPackedCore` ───────────────────────────────────────

struct SparseSelectPackedScoreLoader {
    QS_STATIC_CONSTEXPR qs_u32 kTgs = 512u;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = 512u;
    QS_STATIC_CONSTEXPR qs_u32 kDigits = 11u;
    QS_STATIC_CONSTEXPR qs_u32 kItemsThr = 16u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_scores[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* row_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint nb
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_scores) + ulong(row) * ulong(nb);
    }

    static QS_DEVICE QS_FORCEINLINE bool is_vec16_aligned(const device float* sc) {
        return (reinterpret_cast<ulong>(sc) & 15ul) == 0ul;
    }

    static QS_DEVICE QS_FORCEINLINE float4 load_vec4(const device float* sc, uint idx) {
        return *reinterpret_cast<const device float4*>(sc + idx);
    }

    static QS_DEVICE QS_FORCEINLINE float load_scalar(const device float* sc, uint idx) {
        return sc[idx];
    }
#endif
};

struct SparseSelectPackedIdStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ids[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* row_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_ids) + ulong(row) * ulong(ktop);
    }

    static QS_DEVICE QS_FORCEINLINE void write_id(device int* outp, uint pos, int val) {
        outp[pos] = val;
    }
#endif
};


// ── 3. Hooks for `SparseDecodePartsCore` ────────────────────────────────────────

struct SparseDecodePartsKvLoader {
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR int kCh = 32;
    QS_STATIC_CONSTEXPR int kRatioDivCh = 1;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_block(QS_CONST_REF(Bindings) b, long idx) {
        return reinterpret_cast<const device int*>(b.qs__op_blocks)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_q_vec8(
        QS_CONST_REF(Bindings) b,
        long q_base,
        long q_s3,
        bool q_vec,
        ushort lane,
        thread float (&qf)[8]
    ) {
        const device bfloat* q = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        if (q_vec) {
            ::qs_qsa_served_detail::unpack8_f32(*(reinterpret_cast<const device uint4*>(q + q_base) + lane), qf);
        } else {
#pragma clang loop unroll(full)
            for (int d = 0; d < 8; ++d) qf[d] = float(q[q_base + long(lane * 8 + d) * q_s3]);
        }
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
        const long rb_k = k_base + long(pos) * k_s2;
        if (k_vec) {
            return *(reinterpret_cast<const device uint4*>(k + rb_k) + lane);
        }
        bfloat ke[8];
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) ke[d] = k[rb_k + long(lane * 8 + d) * k_s3];
        return ::qs_qsa_served_detail::pack8_elem(ke);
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
        const long rb_v = v_base + long(pos) * v_s2;
        if (v_vec) {
            return *(reinterpret_cast<const device uint4*>(v + rb_v) + lane);
        }
        bfloat ve[8];
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) ve[d] = v[rb_v + long(lane * 8 + d) * v_s3];
        return ::qs_qsa_served_detail::pack8_elem(ve);
    }
#endif
};

struct SparseDecodePartsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pacc[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_partial(
        QS_CONST_REF(Bindings) b,
        long row_out,
        ushort lane,
        const thread float (&acc)[8],
        float m_acc,
        float l_acc
    ) {
        device float* pacc = reinterpret_cast<device float*>(b.qs__op_pacc);
        device float* pml = reinterpret_cast<device float*>(b.qs__op_pml);
        device float* pa = pacc + row_out * 256l + long(lane) * 8l;
        *reinterpret_cast<device float4*>(pa) = float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<device float4*>(pa + 4) = float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0u) {
            pml[row_out * 2l] = (l_acc > 0.0f) ? m_acc : -INFINITY;
            pml[row_out * 2l + 1l] = l_acc;
        }
    }
#endif
};

// ── 4. Hooks for `SparseDecodeMergeCore` ────────────────────────────────────────

struct SparseDecodeMergeLoader {
    QS_STATIC_CONSTEXPR int kNs = 65;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_pacc[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_pml(QS_CONST_REF(Bindings) b, long idx) {
        return reinterpret_cast<const device float*>(b.qs__op_pml)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pacc_col_ptr(
        QS_CONST_REF(Bindings) b, int head, int ns, int d
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_pacc) + long(head) * long(ns) * 256l + long(d);
    }
#endif
};

struct SparseDecodeMergeBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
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

// ── 1. `SparseSelectPackedCore` ─────────────────────────────────────────────────
// Exact 0-ULP match with `v1_qsa_select_packed_f32_k512_d11` (`QSA_KERNEL == 2`,
// `QSA_SELECT_PACKED == 1`, `T=float, TGS=512, K=512, DIGITS=11, K2_FAST=1, ITEMS_THR=16`).
// Grid: `(1, seq_len, 1)`, TG: `(512, 1, 1)`, `smem_bytes = 8352u`.
struct SparseSelectPackedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // hist[2048] (8192B) + sgs[2][16] (128B) + sh[2][4] (32B) = 8352B (16B aligned).
        return 8192u + 128u + 32u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr uint TGN = 512u;
        constexpr uint SIMDW = 32u;
        constexpr uint NSIMD = TGN / SIMDW;
        constexpr uint BINS = 2048u;
        constexpr uint NLEV = 3u;
        constexpr uint MAX_BITS = 32u;
        constexpr uint KTOP = 512u;
        constexpr int SENTINEL = 2147483647;
        constexpr uint ITEMS_PER_THR = 16u;
        constexpr uint V4_PASSES = ITEMS_PER_THR / 4u;

        threadgroup metal::atomic_uint* hist = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        threadgroup uint* sgs_flat = reinterpret_cast<threadgroup uint*>(smem + 8192u);
        threadgroup uint* sh_flat = reinterpret_cast<threadgroup uint*>(smem + 8320u);

        const uint row = qs_tgid3.y;
        if (row >= p.qs__op_seq_len) return;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        const uint nb = p.qs__op_nb;
        const int q_pos = int(p.qs__op_q_offset) + int(row);
        const int ratio_v = int(p.qs__op_ratio);
        const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
        const uint vb = (vbi > 0) ? uint(vbi) : 0u;

        const device float* sc = Loader::row_ptr(b, row, nb);
        device int* outp = Store::row_ptr(b, row, KTOP);

        if (vb <= KTOP) {
            for (uint i = tid; i < KTOP; i += TGN) {
                Store::write_id(outp, i, (i < vb) ? int(i) : SENTINEL);
            }
            return;
        }

        uint pref = 0u;
        uint fixed = 0u;
        uint need = KTOP;
        uint T_thresh = 0u;
        uint need_eq = 0u;

        const bool vec16_ok = Loader::is_vec16_aligned(sc);

        if (vb <= TGN * ITEMS_PER_THR) {
            uint u_fast[ITEMS_PER_THR];
            const uint base_t = tid * ITEMS_PER_THR;
            const bool thr_active = (base_t < vb);
            const uint n_valid = thr_active ? metal::min(ITEMS_PER_THR, vb - base_t) : 0u;
            if (thr_active) {
                if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
#pragma clang loop unroll(full)
                    for (uint vp = 0u; vp < V4_PASSES; ++vp) {
                        const float4 v4 = Loader::load_vec4(sc, base_t + vp * 4u);
#pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            u_fast[vp * 4u + k] = ::qs_qsa_served_detail::ord_f32(v4[k]);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                        u_fast[k] = (k < n_valid)
                            ? ::qs_qsa_served_detail::ord_f32(Loader::load_scalar(sc, base_t + k))
                            : 0u;
                    }
                }
            }

            for (uint lv = 0u; lv < NLEV; ++lv) {
                const uint width = (lv == 2u) ? 10u : 11u;
                const uint nbins = 1u << width;
                const uint shift = MAX_BITS - fixed - width;
                const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
                const uint sh_off = (lv & 1u) * 4u;

                for (uint bi = tid; bi < nbins; bi += TGN) {
                    metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                }
                if (tid == 0u) {
                    sh_flat[sh_off + 0u] = 0u;
                    sh_flat[sh_off + 1u] = 0u;
                    sh_flat[sh_off + 2u] = 0u;
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                uint last_d = 0xFFFFFFFFu;
                uint run = 0u;
                if (thr_active) {
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                        if (k < n_valid) {
                            const uint u = u_fast[k];
                            if (fixed == 0u || (u >> hi_b) == pref) {
                                const uint d_bin = (u >> shift) & (nbins - 1u);
                                if (d_bin == last_d) {
                                    run += 1u;
                                } else {
                                    if (run != 0u) {
                                        metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                                    }
                                    last_d = d_bin;
                                    run = 1u;
                                }
                            }
                        }
                    }
                }
                const uint b0 = metal::simd_shuffle(last_d, 0);
                if (metal::simd_all(run != 0u && last_d == b0)) {
                    const uint sg_sum = metal::simd_sum(run);
                    if (lane == 0u) {
                        metal::atomic_fetch_add_explicit(&hist[b0], sg_sum, metal::memory_order_relaxed);
                    }
                } else if (run != 0u) {
                    metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                // nbins is 2048 or 1024, both >= TGN (512).
                const uint chunk = nbins / TGN;
                const uint base_b = nbins - (tid + 1u) * chunk;
                uint tot = 0u;
                for (uint j = 0u; j < chunk; ++j) {
                    tot += metal::atomic_load_explicit(&hist[base_b + j], metal::memory_order_relaxed);
                }
                const uint sg_pre_l = metal::simd_prefix_exclusive_sum(tot);
                const uint sg_tot = metal::simd_sum(tot);
                if (lane == 0u) sgs_flat[sg] = sg_tot;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint a = (lane < NSIMD) ? sgs_flat[lane] : 0u;
                const uint pa = metal::simd_prefix_exclusive_sum(a);
                const uint pre = metal::simd_shuffle(pa, sg) + sg_pre_l;
                if (pre < need && need <= pre + tot) {
                    uint acc = pre;
                    for (uint jj = chunk; jj > 0u; --jj) {
                        const uint bidx = base_b + jj - 1u;
                        const uint c_bin = metal::atomic_load_explicit(&hist[bidx], metal::memory_order_relaxed);
                        if (acc + c_bin >= need) {
                            sh_flat[sh_off + 0u] = bidx;
                            sh_flat[sh_off + 1u] = acc;
                            sh_flat[sh_off + 2u] = c_bin;
                            break;
                        }
                        acc += c_bin;
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint d_sel = sh_flat[sh_off + 0u];
                const uint above_w = sh_flat[sh_off + 1u];
                const uint cnt_d = sh_flat[sh_off + 2u];

                need = need - above_w;
                pref = (pref << width) | d_sel;
                fixed += width;
                if (cnt_d == need || fixed >= MAX_BITS) {
                    T_thresh = (fixed >= MAX_BITS) ? pref : (pref << (MAX_BITS - fixed));
                    need_eq = need;
                    break;
                }
            }

            uint gt_mask = 0u;
            uint eq_mask = 0u;
            if (thr_active) {
#pragma clang loop unroll(full)
                for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                    if (k < n_valid) {
                        const uint u = u_fast[k];
                        gt_mask |= (u > T_thresh) ? (1u << k) : 0u;
                        eq_mask |= (u == T_thresh) ? (1u << k) : 0u;
                    }
                }
            }
            const uint tg = metal::popcount(gt_mask);
            const uint te = metal::popcount(eq_mask);
            const uint2 scan = ::qs_qsa_served_detail::scan_packed(tg, te, lane, sg, NSIMD, sgs_flat);
            uint gb = scan.x & 0xffffu;
            uint eb = scan.x >> 16;
            uint sel_mask = gt_mask | ((eb < need_eq) ? eq_mask : 0u);
            while (sel_mask != 0u) {
                const uint k = metal::ctz(sel_mask);
                sel_mask &= (sel_mask - 1u);
                const uint bit = 1u << k;
                if ((gt_mask & bit) != 0u) {
                    const uint pos = gb + metal::min(eb, need_eq);
                    if (pos < KTOP) Store::write_id(outp, pos, int(base_t + k));
                    gb += 1u;
                } else {
                    if (eb < need_eq) {
                        const uint pos = gb + eb;
                        if (pos < KTOP) Store::write_id(outp, pos, int(base_t + k));
                    }
                    eb += 1u;
                }
            }
        } else {
            (void)BINS;
            for (uint lv = 0u; lv < NLEV; ++lv) {
                const uint width = (lv == 2u) ? 10u : 11u;
                const uint nbins = 1u << width;
                const uint shift = 32u - fixed - width;
                const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
                const uint sh_off = (lv & 1u) * 4u;

                for (uint bi = tid; bi < nbins; bi += TGN) {
                    metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                }
                if (tid == 0u) {
                    sh_flat[sh_off + 0u] = 0u;
                    sh_flat[sh_off + 1u] = 0u;
                    sh_flat[sh_off + 2u] = 0u;
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                uint last_d = 0xFFFFFFFFu;
                uint run = 0u;
                for (uint base = 0u; base < vb; base += TGN * 4u) {
                    const uint i0 = base + tid * 4u;
                    uint u_arr[4] = {0u, 0u, 0u, 0u};
                    uint ok_arr[4] = {0u, 0u, 0u, 0u};
                    if (vec16_ok && i0 + 4u <= vb) {
                        const float4 v4 = Loader::load_vec4(sc, i0);
#pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            u_arr[k] = ::qs_qsa_served_detail::ord_f32(v4[k]);
                            ok_arr[k] = 1u;
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            if (i0 + k < vb) {
                                u_arr[k] = ::qs_qsa_served_detail::ord_f32(Loader::load_scalar(sc, i0 + k));
                                ok_arr[k] = 1u;
                            }
                        }
                    }
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        if (ok_arr[k] != 0u) {
                            const uint u = u_arr[k];
                            if (!(fixed != 0u && (u >> hi_b) != pref)) {
                                const uint d_bin = (u >> shift) & (nbins - 1u);
                                if (d_bin == last_d) {
                                    run += 1u;
                                } else {
                                    if (run != 0u) {
                                        metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                                    }
                                    last_d = d_bin;
                                    run = 1u;
                                }
                            }
                        }
                    }
                }
                {
                    const uint b0 = metal::simd_shuffle(last_d, 0);
                    if (metal::simd_all(run != 0u && last_d == b0)) {
                        const uint sg_sum = metal::simd_sum(run);
                        if (lane == 0u) {
                            metal::atomic_fetch_add_explicit(&hist[b0], sg_sum, metal::memory_order_relaxed);
                        }
                    } else if (run != 0u) {
                        metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (sg == 0u) {
                    const uint chunk = nbins / SIMDW;
                    const uint base_b = nbins - (lane + 1u) * chunk;
                    uint tot = 0u;
                    for (uint j = 0u; j < chunk; ++j) {
                        tot += metal::atomic_load_explicit(&hist[base_b + j], metal::memory_order_relaxed);
                    }
                    const uint pre = metal::simd_prefix_exclusive_sum(tot);
                    if (pre < need && need <= pre + tot) {
                        uint acc = pre;
                        for (uint jj = chunk; jj > 0u; --jj) {
                            const uint bidx = base_b + jj - 1u;
                            const uint c_bin = metal::atomic_load_explicit(&hist[bidx], metal::memory_order_relaxed);
                            if (acc + c_bin >= need) {
                                sh_flat[sh_off + 0u] = bidx;
                                sh_flat[sh_off + 1u] = acc;
                                sh_flat[sh_off + 2u] = c_bin;
                                break;
                            }
                            acc += c_bin;
                        }
                    }
                }
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint d_sel = sh_flat[sh_off + 0u];
                const uint above_w = sh_flat[sh_off + 1u];
                const uint cnt_d = sh_flat[sh_off + 2u];

                need = need - above_w;
                pref = (pref << width) | d_sel;
                fixed += width;
                if (cnt_d == need || fixed >= MAX_BITS) {
                    T_thresh = (fixed >= 32u) ? pref : (pref << (32u - fixed));
                    need_eq = need;
                    break;
                }
            }

            uint run_gt = 0u;
            uint run_eq = 0u;
            uint iter_s = 0u;
            for (uint base = 0u; base < vb; base += TGN * 4u, ++iter_s) {
                const uint buf = iter_s & 1u;
                const uint i0 = base + tid * 4u;
                uint gtf[4] = {0u, 0u, 0u, 0u};
                uint eq_f[4] = {0u, 0u, 0u, 0u};
                int out_idx_arr[4] = {SENTINEL, SENTINEL, SENTINEL, SENTINEL};
                uint tg = 0u;
                uint te = 0u;
                if (vec16_ok && i0 + 4u <= vb) {
                    const float4 v4 = Loader::load_vec4(sc, i0);
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint u = ::qs_qsa_served_detail::ord_f32(v4[k]);
                        out_idx_arr[k] = int(i0 + k);
                        const uint g = (u > T_thresh) ? 1u : 0u;
                        const uint e = (u == T_thresh) ? 1u : 0u;
                        gtf[k] = g;
                        eq_f[k] = e;
                        tg += g;
                        te += e;
                    }
                } else {
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        if (i0 + k < vb) {
                            const uint u = ::qs_qsa_served_detail::ord_f32(Loader::load_scalar(sc, i0 + k));
                            out_idx_arr[k] = int(i0 + k);
                            const uint g = (u > T_thresh) ? 1u : 0u;
                            const uint e = (u == T_thresh) ? 1u : 0u;
                            gtf[k] = g;
                            eq_f[k] = e;
                            tg += g;
                            te += e;
                        }
                    }
                }
                const uint2 scan = ::qs_qsa_served_detail::scan_packed(tg, te, lane, sg, NSIMD, sgs_flat + buf * NSIMD);
                uint gb = run_gt + (scan.x & 0xffffu);
                uint eb = run_eq + (scan.x >> 16);
                const uint tot_g = scan.y & 0xffffu;
                const uint tot_e = scan.y >> 16;
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (gtf[k] != 0u) {
                        const uint pos = gb + metal::min(eb, need_eq);
                        if (pos < KTOP) Store::write_id(outp, pos, out_idx_arr[k]);
                        gb += 1u;
                    } else if (eq_f[k] != 0u) {
                        if (eb < need_eq) {
                            const uint pos = gb + eb;
                            if (pos < KTOP) Store::write_id(outp, pos, out_idx_arr[k]);
                        }
                        eb += 1u;
                    }
                }
                run_gt += tot_g;
                run_eq += tot_e;
                if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// `T=bfloat, GQA=8, CH=32, RATIO_DIV_CH=1`).
// Grid: `(ns, hkv, 1)`, TG: `(256, 1, 1)`, `smem_bytes = 0u`.
struct SparseDecodePartsCore {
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
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int GQA = Loader::kGqa;
        constexpr int CH = Loader::kCh;
        constexpr int RATIO_DIV_CH = Loader::kRatioDivCh;

        const int ratio_v = int(p.qs__op_ratio);
        const int kL = int(p.qs__op_k_len);
        const int KB = int(p.qs__op_kb);
        const float scale_log2e = p.qs__op_scale * 1.44269504088896340736f;
        const int NS = int(p.qs__op_ns);

        const int split = int(qs_tgid3.x);
        const int hk = int(qs_tgid3.y);
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int head = hk * GQA + int(QS_HW_WARP_ID());

        const long q_s1 = long(p.qs__op_q_s1);
        const long q_s3 = long(p.qs__op_q_s3);
        const long k_s1 = long(p.qs__op_k_s1);
        const long k_s2 = long(p.qs__op_k_s2);
        const long k_s3 = long(p.qs__op_k_s3);
        const long v_s1 = long(p.qs__op_v_s1);
        const long v_s2 = long(p.qs__op_v_s2);
        const long v_s3 = long(p.qs__op_v_s3);
        const long bl_s2 = long(p.qs__op_bl_s2);

        int lo_b = 0;
        int hi_b = KB;
        while (lo_b < hi_b) {
            const int mid_b = (lo_b + hi_b) >> 1;
            if (Loader::load_block(b, long(mid_b) * bl_s2) != 0x7fffffff) {
                lo_b = mid_b + 1;
            } else {
                hi_b = mid_b;
            }
        }
        const int nsel = lo_b;
        const int complete = (kL > 0) ? (kL / ratio_v) : 0;
        const int sel_len = nsel * ratio_v;
        const int tail_start = complete * ratio_v;
        const int L = sel_len + (kL - tail_start);
        const int j_lo = split * CH;
        const int j_hi = metal::min(j_lo + CH, L);

        const long q_base = long(head) * q_s1;
        const long k_base = long(hk) * k_s1;
        const long v_base = long(hk) * v_s1;
        const bool q_vec = (reinterpret_cast<ulong>(b.qs__op_q) & 15ul) == 0ul && q_s3 == 1l && (q_s1 & 7l) == 0l;
        const bool k_vec = (reinterpret_cast<ulong>(b.qs__op_k) & 15ul) == 0ul && k_s3 == 1l && (k_s1 & 7l) == 0l && (k_s2 & 7l) == 0l;
        const bool v_vec = (reinterpret_cast<ulong>(b.qs__op_v) & 15ul) == 0ul && v_s3 == 1l && (v_s1 & 7l) == 0l && (v_s2 & 7l) == 0l;

        float qf[8];
        Loader::load_q_vec8(b, q_base, q_s3, q_vec, lane, qf);
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

        float m_acc = -3.0e38f;
        float l_acc = 0.0f;
        float acc[8];
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

        if (j_lo < j_hi) {
            int bp[CH];
            if (RATIO_DIV_CH != 0 && (j_lo % ratio_v) == 0) {
                const int nbp = CH / ratio_v;
                for (int i = 0; i < nbp; ++i) {
                    const int bi_idx = j_lo / ratio_v + i;
                    bp[i] = (bi_idx * ratio_v < sel_len) ? Loader::load_block(b, long(bi_idx) * bl_s2) * ratio_v : 0;
                }
            }

            for (int bi = 0; bi < CH / 8; ++bi) {
                const int jb = j_lo + bi * 8;
                if (jb >= j_hi) break;
                uint4 kr[8], vr[8];
                bool tok_ok[8];
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    const int jj = bi * 8 + i;
                    const int j = j_lo + jj;
                    if (j < j_hi) {
                        int pos_raw = 0;
                        if (j < sel_len) {
                            if (RATIO_DIV_CH != 0 && (j_lo % ratio_v) == 0) {
                                pos_raw = bp[jj / ratio_v] + (jj % ratio_v);
                            } else {
                                const int blk_i = j / ratio_v;
                                pos_raw = Loader::load_block(b, long(blk_i) * bl_s2) * ratio_v + (j - blk_i * ratio_v);
                            }
                        } else {
                            pos_raw = tail_start + (j - sel_len);
                        }
                        tok_ok[i] = (pos_raw >= 0 && pos_raw < kL);
                        const int pos = (kL > 0) ? metal::clamp(pos_raw, 0, kL - 1) : 0;
                        kr[i] = Loader::load_k_pack8(b, k_base, pos, k_s2, k_s3, k_vec, lane);
                        vr[i] = Loader::load_v_pack8(b, v_base, pos, v_s2, v_s3, v_vec, lane);
                    } else {
                        tok_ok[i] = false;
                        kr[i] = uint4(0);
                        vr[i] = uint4(0);
                    }
                }

                float part[8];
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    float kf[8];
                    ::qs_qsa_served_detail::unpack8_f32(kr[i], kf);
                    float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
                    a0 = metal::fma(qf[2], kf[2], a0); a1 = metal::fma(qf[3], kf[3], a1);
                    a0 = metal::fma(qf[4], kf[4], a0); a1 = metal::fma(qf[5], kf[5], a1);
                    a0 = metal::fma(qf[6], kf[6], a0); a1 = metal::fma(qf[7], kf[7], a1);
                    part[i] = a0 + a1;
                }
                const float total = ::qs_qsa_served_detail::reduce8(part, lane);
                const bool lane_valid = tok_ok[lane >> 2] && (jb + int(lane >> 2) < j_hi);
                const float y = lane_valid ? total : -INFINITY;
                float bm = metal::max(y, simd_shuffle_xor(y, 4));
                bm = metal::max(bm, simd_shuffle_xor(bm, 8));
                bm = metal::max(bm, simd_shuffle_xor(bm, 16));
                const float m_new = metal::max(m_acc, bm);
                const float factor = (m_acc == -3.0e38f) ? 0.0f : metal::exp2(m_acc - m_new);
                const float p_wt = (m_new == -INFINITY) ? 0.0f : metal::exp2(y - m_new);
                float lb = p_wt + simd_shuffle_xor(p_wt, 4);
                lb += simd_shuffle_xor(lb, 8);
                lb += simd_shuffle_xor(lb, 16);
                l_acc = l_acc * factor + lb;
                m_acc = m_new;
#pragma clang loop unroll(full)
                for (int d = 0; d < 8; ++d) acc[d] *= factor;
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    float vf[8];
                    ::qs_qsa_served_detail::unpack8_f32(vr[i], vf);
                    const float pi = simd_shuffle(p_wt, ushort(4 * i));
#pragma clang loop unroll(full)
                    for (int d = 0; d < 8; ++d) acc[d] = metal::fma(pi, vf[d], acc[d]);
                }
            }
        }

        bool q_nf = false;
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) q_nf |= qs_is_nonfinite_f32(qf[d]);
        if (metal::simd_any(q_nf) || qs_is_nonfinite_f32(m_acc) || qs_is_nonfinite_f32(l_acc)) {
            m_acc = qs_qnan_f32();
            l_acc = qs_qnan_f32();
        }
        const long row_out = long(head) * long(NS) + long(split);
        Store::store_partial(b, row_out, lane, acc, m_acc, l_acc);
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 4. `SparseDecodeMergeCore` ──────────────────────────────────────────────────
// Exact 0-ULP match with `v1_qsa_decode_merge_ns65` (`QSA_KERNEL == 8`,
// `T=bfloat, NS=65`, `threadgroup float wts[NS]`, 4-way FMA).
// Grid: `(hq, 1, 1)`, TG: `(256, 1, 1)`, `smem_bytes = 272u` (for `NS=65`).
struct SparseDecodeMergeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // wts[NS] + zsum[1], rounded up to 16B alignment: ((65 + 1) * 4 + 15) & ~15 = 272u.
        return (((qs_u32(Binding::in_t::kNs) + 1u) * 4u) + 15u) & ~15u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr int NS = Loader::kNs;

        const int head = int(qs_tgid3.x);
        const uint sg = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int d = int(sg * 32u + uint(lane));

        threadgroup float* wts = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* zsum = wts + NS;

        if (sg == 0u) {
            constexpr int SLOTS = (NS + 31) / 32;
            float ms[SLOTS], ls[SLOTS];
            float M = -3.0e38f;
            bool bad = false;
#pragma clang loop unroll(full)
            for (int s_i = 0; s_i < SLOTS; ++s_i) {
                const int j = int(lane) + s_i * 32;
                const long r_i = long(head) * long(NS) + long(j);
                ms[s_i] = (j < NS) ? Loader::load_pml(b, r_i * 2l) : -3.0e38f;
                ls[s_i] = (j < NS) ? Loader::load_pml(b, r_i * 2l + 1l) : 0.0f;
                if (j < NS) {
                    bad |= qs_is_nonfinite_f32(ls[s_i]) | qs_isnan_f32(ms[s_i]) | ((ls[s_i] > 0.0f) & qs_is_nonfinite_f32(ms[s_i]));
                }
                if (ls[s_i] > 0.0f && ms[s_i] > M) M = ms[s_i];
            }
            const bool any_bad = simd_any(bad);
            M = qs_simd_max_nan_f32(M);
            float Z = 0.0f;
#pragma clang loop unroll(full)
            for (int s_i = 0; s_i < SLOTS; ++s_i) {
                const int j = int(lane) + s_i * 32;
                const float w = (ls[s_i] > 0.0f) ? metal::exp2(ms[s_i] - M) : 0.0f;
                if (j < NS) wts[j] = w;
                Z += w * ls[s_i];
            }
            Z = simd_sum(Z);
            if (lane == 0u) zsum[0] = (any_bad || qs_is_nonfinite_f32(Z)) ? qs_qnan_f32() : Z;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const device float* pa = Loader::pacc_col_ptr(b, head, NS, d);
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int j = 0; j < NS; ++j) {
            a[j & 3] = metal::fma(wts[j], pa[long(j) * 256l], a[j & 3]);
        }
        const float denom = zsum[0];
        const float num = (a[0] + a[1]) + (a[2] + a[3]);
        const float val = qs_is_nonfinite_f32(denom)
            ? qs_qnan_f32()
            : qs_safe_div_or_zero_f32(num, (denom > 0.0f) ? denom : 0.0f);
        Store::store_elem(b, long(head) * 256l + long(d), val);
        (void)p;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_BF16_DECODE_SELECT_CORE_QKH_HPP
