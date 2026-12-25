// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA 2-Pass Split MSD-Radix Top-K Selector (`QsaSelectSplitCore`, `L351` & `L352`).
//
// ONE composable core covering BOTH split-select stages via swappable loaders:
//   - `QsaSelectSplitLocalF32T512K512D8Loader` (`QSA_KERNEL == 3`, `L351`, `T=float32, TGS=512, K=512, DIGITS=8`):
//       Grid `(G, seq_len, 1)` threadgroups, TG `(512, 1, 1)` -> `ids [1, seq_len, G * K]` i32.
//   - `QsaSelectSplitMergeF32T1024K512D8Loader` (`QSA_KERNEL == 4`, `L352`, `T=float32, TGS=1024, K=512, DIGITS=8`):
//       Grid `(1, seq_len, 1)` threadgroups, TG `(1024, 1, 1)` -> `ids [1, seq_len, K]` i32.
//
// Reuses `qs_qsa_select_detail::ord_f32` from `qsa_select_packed_core.qkh.hpp`.
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (including ascending index order
// and exact tie-breaking). Zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_SELECT_SPLIT_CORE_QKH_HPP
#define QS_QSA_SELECT_SPLIT_CORE_QKH_HPP

#include "qsa/qsa_select_packed_core.qkh.hpp"

namespace qs_qsa_select_split_detail {

template <qs_u32 kNsimd>
struct SelectSplitSmem {
    qs_u32 hist[2 * 256];      // 2,048 B (atomic_uint[512])
    qs_u32 sgs[8][2 * kNsimd]; // 1,024 B (TGS=512) or 2,048 B (TGS=1024)
    qs_u32 sh[2][4];           //    32 B
};

} // namespace qs_qsa_select_split_detail

namespace qs_hooks {

struct QsaSelectSplitLocalF32T512K512D8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsMerge = false;
    QS_STATIC_CONSTEXPR qs_u32 kTgs = 512u;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = 512u;
    QS_STATIC_CONSTEXPR qs_u32 kDigits = 8u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_scores[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* score_row(
        QS_CONST_REF(Bindings) b, uint row, uint nb
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_scores) + (ulong)row * (ulong)nb;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* local_row(
        QS_CONST_REF(Bindings) b, uint row, uint nc
    ) {
        (void)b;
        (void)row;
        (void)nc;
        return nullptr;
    }
#endif
};

struct QsaSelectSplitMergeF32T1024K512D8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsMerge = true;
    QS_STATIC_CONSTEXPR qs_u32 kTgs = 1024u;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = 512u;
    QS_STATIC_CONSTEXPR qs_u32 kDigits = 8u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_scores[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* score_row(
        QS_CONST_REF(Bindings) b, uint row, uint nb
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_scores) + (ulong)row * (ulong)nb;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* local_row(
        QS_CONST_REF(Bindings) b, uint row, uint nc
    ) {
        return reinterpret_cast<const device int*>(b.qs__op_local_ids) + (ulong)row * (ulong)nc;
    }
#endif
};

struct QsaSelectSplitStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ids[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* out_slice(
        QS_CONST_REF(Bindings) b, ulong slice_idx, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_ids) + slice_idx * (ulong)ktop;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaSelectSplitCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr qs_u32 kNsimd = Binding::in_t::kTgs / 32u;
        return (qs_u32)sizeof(::qs_qsa_select_split_detail::SelectSplitSmem<kNsimd>);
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

        constexpr bool IS_MERGE = LoaderT::kIsMerge;
        constexpr uint TGN = LoaderT::kTgs;
        constexpr uint SIMDW = 32u;
        constexpr uint NSIMD = TGN / SIMDW;
        constexpr uint BINS = 256u;
        constexpr uint NLEV = 4u;
        constexpr uint MAX_BITS = 32u;
        constexpr uint KTOP = LoaderT::kTopK;
        constexpr int SENTINEL = 2147483647;

        const uint row = QS_BLOCK_IDX_Y();
        if (row >= p.qs__op_seq_len) return;
        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();

        typedef ::qs_qsa_select_split_detail::SelectSplitSmem<NSIMD> SmemT;
        threadgroup SmemT& sm = *reinterpret_cast<threadgroup SmemT*>(smem_raw);
        threadgroup metal::atomic_uint* hist = reinterpret_cast<threadgroup metal::atomic_uint*>(sm.hist);

        const uint nb = p.qs__op_nb;
        const device float* sc = LoaderT::score_row(b, row, nb);
        const device int* loc = nullptr;
        device int* outp = nullptr;
        uint sel_lo = 0u;
        uint sel_hi = 0u;

        if constexpr (!IS_MERGE) {
            const uint g = QS_BLOCK_IDX_X();
            const uint G = p.qs__op_n_groups;
            if (g >= G) return;
            const int q_pos = p.qs__op_offset + int(row);
            const int ratio_v = int(p.qs__op_ratio);
            const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
            const uint vb = (vbi > 0) ? (uint)vbi : 0u;
            sel_lo = (uint)(((ulong)g * (ulong)vb) / (ulong)G);
            sel_hi = (uint)(((ulong)(g + 1u) * (ulong)vb) / (ulong)G);
            const uint nsl = sel_hi - sel_lo;
            outp = StoreT::out_slice(b, (ulong)row * (ulong)G + (ulong)g, KTOP);
            if (nsl <= KTOP) {
                for (uint i = tid; i < KTOP; i += TGN) {
                    outp[i] = (i < nsl) ? int(sel_lo + i) : SENTINEL;
                }
                return;
            }
        } else {
            const uint nc = p.qs__op_nc;
            loc = LoaderT::local_row(b, row, nc);
            outp = StoreT::out_slice(b, (ulong)row, KTOP);

            uint nvalid = 0u;
            for (uint base = 0u; base < nc; base += TGN) {
                const uint i = base + tid;
                uint v_flag = 0u;
                if (i < nc) v_flag = (loc[i] != SENTINEL) ? 1u : 0u;
                nvalid += metal::simd_sum(v_flag);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (lane == 0u) sm.sgs[0][sg] = nvalid;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            {
                const uint a = (lane < NSIMD) ? sm.sgs[0][lane] : 0u;
                nvalid = metal::simd_sum(a);
            }
            if (nvalid <= KTOP) {
                for (uint i = tid; i < KTOP; i += TGN) outp[i] = SENTINEL;
                metal::threadgroup_barrier(metal::mem_flags::mem_device);
                uint run_cnt = 0u;
                uint iter_k4 = 0u;
                for (uint base = 0u; base < nc; base += TGN, ++iter_k4) {
                    const uint buf = iter_k4 & 1u;
                    const uint i = base + tid;
                    uint gtf = 0u;
                    int idx_val = SENTINEL;
                    if (i < nc) {
                        idx_val = loc[i];
                        gtf = (idx_val != SENTINEL) ? 1u : 0u;
                    }
                    const uint pg = metal::simd_prefix_exclusive_sum(gtf);
                    const uint sg_g = metal::simd_sum(gtf);
                    if (lane == 0u) sm.sgs[buf][sg] = sg_g;
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    const uint a = (lane < NSIMD) ? sm.sgs[buf][lane] : 0u;
                    const uint pa = metal::simd_prefix_exclusive_sum(a);
                    const uint off_g = metal::simd_shuffle(pa, sg);
                    const uint tot_g = metal::simd_sum(a);
                    const uint pos = run_cnt + off_g + pg;
                    if (gtf != 0u && pos < KTOP) outp[pos] = idx_val;
                    run_cnt += tot_g;
                }
                return;
            }
            sel_lo = 0u;
            sel_hi = nc;
        }

        uint pref = 0u;
        uint fixed = 0u;
        uint need = KTOP;
        uint T_thresh = 0u;
        uint need_eq = 0u;
        const bool vec4_ok = (!IS_MERGE) && ((reinterpret_cast<ulong>(sc + sel_lo) & 15ul) == 0ul);

        for (uint lv = 0u; lv < NLEV; ++lv) {
            constexpr uint width = 8u;
            constexpr uint nbins = BINS;
            const uint shift = 32u - fixed - width;
            const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
            const uint sh_b = lv & 1u;

            for (uint bk = tid; bk < nbins; bk += TGN) {
                metal::atomic_store_explicit(&hist[bk], 0u, metal::memory_order_relaxed);
            }
            if (tid == 0u) {
                sm.sh[sh_b][0] = 0u;
                sm.sh[sh_b][1] = 0u;
                sm.sh[sh_b][2] = 0u;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            uint last_d = 0xFFFFFFFFu;
            uint run = 0u;
            for (uint base = sel_lo; base < sel_hi; base += TGN * 4u) {
                const uint i0 = base + tid * 4u;
                uint4 u_vec = uint4(0u);
                uint4 ok_vec = uint4(0u);
                if constexpr (!IS_MERGE) {
                    if (vec4_ok && i0 + 4u <= sel_hi) {
                        const float4 v4 = *reinterpret_cast<const device float4*>(sc + i0);
                        u_vec = uint4(
                            ::qs_qsa_select_detail::ord_f32(v4.x),
                            ::qs_qsa_select_detail::ord_f32(v4.y),
                            ::qs_qsa_select_detail::ord_f32(v4.z),
                            ::qs_qsa_select_detail::ord_f32(v4.w));
                        ok_vec = uint4(1u);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint k = 0u; k < 4u; ++k) {
                            if (i0 + k < sel_hi) {
                                u_vec[k] = ::qs_qsa_select_detail::ord_f32(sc[i0 + k]);
                                ok_vec[k] = 1u;
                            }
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        if (i0 + k < sel_hi) {
                            const int lid = loc[i0 + k];
                            if (lid != SENTINEL) {
                                u_vec[k] = ::qs_qsa_select_detail::ord_f32(sc[lid]);
                                ok_vec[k] = 1u;
                            }
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (ok_vec[k] != 0u) {
                        const uint u = u_vec[k];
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
                const uint b0 = metal::simd_shuffle(last_d, ushort(0));
                if (metal::simd_all(run != 0u && last_d == b0)) {
                    const uint sg_sum = metal::simd_sum(run);
                    if (lane == 0u) {
                        metal::atomic_fetch_add_explicit(&hist[b0], sg_sum, metal::memory_order_relaxed);
                    }
                } else if (run != 0u) {
                    metal::atomic_fetch_add_explicit(&hist[last_d], run, metal::memory_order_relaxed);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg == 0u) {
                constexpr uint chunk = nbins / SIMDW;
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
                            sm.sh[sh_b][0] = bidx;
                            sm.sh[sh_b][1] = acc;
                            sm.sh[sh_b][2] = c_bin;
                            break;
                        }
                        acc += c_bin;
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const uint d_sel = sm.sh[sh_b][0];
            const uint above_w = sm.sh[sh_b][1];
            const uint cnt_d = sm.sh[sh_b][2];

            need -= above_w;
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
        for (uint base = sel_lo; base < sel_hi; base += TGN * 4u, ++iter_s) {
            const uint buf = iter_s & 1u;
            const uint i0 = base + tid * 4u;
            uint4 gtf = uint4(0u);
            uint4 eqf = uint4(0u);
            int4 out_idx = int4(SENTINEL);
            uint tg = 0u;
            uint te = 0u;

            if constexpr (!IS_MERGE) {
                if (vec4_ok && i0 + 4u <= sel_hi) {
                    const float4 v4 = *reinterpret_cast<const device float4*>(sc + i0);
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint u = ::qs_qsa_select_detail::ord_f32(v4[k]);
                        out_idx[k] = int(i0 + k);
                        const uint g = (u > T_thresh) ? 1u : 0u;
                        const uint e = (u == T_thresh) ? 1u : 0u;
                        gtf[k] = g;
                        eqf[k] = e;
                        tg += g;
                        te += e;
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < 4u; ++k) {
                        if (i0 + k < sel_hi) {
                            const uint u = ::qs_qsa_select_detail::ord_f32(sc[i0 + k]);
                            out_idx[k] = int(i0 + k);
                            const uint g = (u > T_thresh) ? 1u : 0u;
                            const uint e = (u == T_thresh) ? 1u : 0u;
                            gtf[k] = g;
                            eqf[k] = e;
                            tg += g;
                            te += e;
                        }
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (i0 + k < sel_hi) {
                        const int lid = loc[i0 + k];
                        if (lid != SENTINEL) {
                            const uint u = ::qs_qsa_select_detail::ord_f32(sc[lid]);
                            out_idx[k] = lid;
                            const uint g = (u > T_thresh) ? 1u : 0u;
                            const uint e = (u == T_thresh) ? 1u : 0u;
                            gtf[k] = g;
                            eqf[k] = e;
                            tg += g;
                            te += e;
                        }
                    }
                }
            }

            const uint pg_base = metal::simd_prefix_exclusive_sum(tg);
            const uint pe_base = metal::simd_prefix_exclusive_sum(te);
            const uint sg_g = metal::simd_sum(tg);
            const uint sg_e = metal::simd_sum(te);
            if (lane == 0u) {
                sm.sgs[buf][sg] = sg_g;
                sm.sgs[buf][NSIMD + sg] = sg_e;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const uint a = (lane < NSIMD) ? sm.sgs[buf][lane] : 0u;
            const uint bv = (lane < NSIMD) ? sm.sgs[buf][NSIMD + lane] : 0u;
            const uint pa = metal::simd_prefix_exclusive_sum(a);
            const uint pb = metal::simd_prefix_exclusive_sum(bv);
            const uint off_g = metal::simd_shuffle(pa, sg);
            const uint off_e = metal::simd_shuffle(pb, sg);
            const uint tot_g = metal::simd_sum(a);
            const uint tot_e = metal::simd_sum(bv);

            uint gb = run_gt + off_g + pg_base;
            uint eb = run_eq + off_e + pe_base;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                if (gtf[k] != 0u) {
                    const uint pos = gb + metal::min(eb, need_eq);
                    if (pos < KTOP) outp[pos] = out_idx[k];
                    gb += 1u;
                } else if (eqf[k] != 0u) {
                    if (eb < need_eq) {
                        const uint pos = gb + eb;
                        if (pos < KTOP) outp[pos] = out_idx[k];
                    }
                    eb += 1u;
                }
            }
            run_gt += tot_g;
            run_eq += tot_e;
            if (run_gt + metal::min(run_eq, need_eq) >= KTOP) break;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_SELECT_SPLIT_CORE_QKH_HPP
