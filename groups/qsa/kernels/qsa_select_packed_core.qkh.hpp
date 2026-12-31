// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Packed MSD-Radix Top-K Selector (`QsaSelectPackedCore`) and hooks.
//
// ONE core covering ALL 5 served `tnx_qsa_select_packed` (`QSA_KERNEL == 2`, `QSA_SELECT_PACKED == 1`,
// `K2_FAST == 1`) rows via swappable loader/policy hooks:
//   - `QsaSelectHalf512K512D8Loader`  (L274: `half,  TGS=512, K=512, DIGITS=8,  ITEMS_THR=16`)
//   - `QsaSelectF32T512K512D11Loader` (L51:  `float, TGS=512, K=512, DIGITS=11, ITEMS_THR=16`)
//   - `QsaSelectF32T512K64D11Loader`  (L237: `float, TGS=512, K=64,  DIGITS=11, ITEMS_THR=16`)
//   - `QsaSelectHalf128K512D8Loader`  (L308: `half,  TGS=128, K=512, DIGITS=8,  ITEMS_THR=32`)
//   - `QsaSelectHalf512K512D11Loader` (L350: `half,  TGS=512, K=512, DIGITS=11, ITEMS_THR=16`)
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (including odd/non-multiple-of-4
// `nb = 4431` and `vb <= K` fast-exit sentinel padding). Zero direct buffer accesses in core.
// Grid: `(1, seq_len, 1)`, TG: `(kTgs, 1, 1)`, `.mlx_safe`.

#ifndef QS_QSA_SELECT_PACKED_CORE_QKH_HPP
#define QS_QSA_SELECT_PACKED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#endif

namespace qs_qsa_select_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE uint ord_f32(float v) {
    if (metal::isnan(v)) return 0xFFFFFFFFu;
    if (v == 0.0f) return 0x80000000u;
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

static QS_DEVICE QS_FORCEINLINE uint ord_f16_u32(half v) {
    const ushort h = as_type<ushort>(v);
    uint o;
    if ((h & 0x7FFFu) > 0x7C00u) {
        o = 0xFFFFu;
    } else if ((h & 0x7FFFu) == 0u) {
        o = 0x8000u;
    } else {
        o = (h & 0x8000u) ? (uint(~h) & 0xFFFFu) : (uint(h) | 0x8000u);
    }
    return o << 16u;
}

template <typename ElemT>
static QS_DEVICE QS_FORCEINLINE uint ord_val32(ElemT v);

template <>
QS_DEVICE QS_FORCEINLINE uint ord_val32<float>(float v) {
    return ord_f32(v);
}

template <>
QS_DEVICE QS_FORCEINLINE uint ord_val32<half>(half v) {
    return ord_f16_u32(v);
}

static QS_DEVICE QS_FORCEINLINE uint2 scan_packed(
    uint gt, uint eq, uint lane, uint sg, uint nsg, threadgroup uint* sums
) {
    const uint counts = gt | (eq << 16u);
    const uint pre = metal::simd_prefix_exclusive_sum(counts);
    const uint total = metal::simd_sum(counts);
    if (lane == 0u) sums[sg] = total;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint group = (lane < nsg) ? sums[lane] : 0u;
    const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(group), sg);
    return uint2(pre + off, metal::simd_sum(group));
}
#endif

} // namespace qs_qsa_select_detail

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_DEFINE_QSA_SELECT_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, TGS_V, K_V, DIGITS_V, ITEMS_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef ELEM_T ElemT; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
    QS_STATIC_CONSTEXPR qs_u32 kDigits = (DIGITS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kItemsThr = (ITEMS_V); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_scores[(size_t)ctx.col_idx]; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ELEM_T* row_ptr( \
        QS_CONST_REF(Bindings) b, uint row, uint nb \
    ) { \
        return reinterpret_cast<const device ELEM_T*>(b.qs__op_scores) + (ulong)row * (ulong)nb; \
    } \
    static QS_DEVICE QS_FORCEINLINE bool is_vec16_aligned(const device ELEM_T* sc) { \
        return (reinterpret_cast<ulong>(sc) & 15ul) == 0ul; \
    } \
    static QS_DEVICE QS_FORCEINLINE bool is_vec4_aligned(const device ELEM_T* sc) { \
        return (reinterpret_cast<ulong>(sc) & (sizeof(metal::vec<ELEM_T, 4>) - 1ul)) == 0ul; \
    } \
    static QS_DEVICE QS_FORCEINLINE uint4 load_u4(const device ELEM_T* sc, uint idx) { \
        return *reinterpret_cast<const device uint4*>(sc + idx); \
    } \
    static QS_DEVICE QS_FORCEINLINE metal::vec<ELEM_T, 4> load_v4(const device ELEM_T* sc, uint idx) { \
        return *reinterpret_cast<const device metal::vec<ELEM_T, 4>*>(sc + idx); \
    } \
    static QS_DEVICE QS_FORCEINLINE ELEM_T load_scalar(const device ELEM_T* sc, uint idx) { \
        return sc[idx]; \
    } \
}
#else
#define QS_DEFINE_QSA_SELECT_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, TGS_V, K_V, DIGITS_V, ITEMS_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
    QS_STATIC_CONSTEXPR qs_u32 kDigits = (DIGITS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kItemsThr = (ITEMS_V); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_scores[(size_t)ctx.col_idx]; \
    } \
}
#endif

QS_DEFINE_QSA_SELECT_LOADER(QsaSelectHalf512K512D8Loader,  half,  qs_f16, true,  512u, 512u,  8u, 16u);
QS_DEFINE_QSA_SELECT_LOADER(QsaSelectF32T512K512D11Loader, float, float,  false, 512u, 512u, 11u, 16u);
QS_DEFINE_QSA_SELECT_LOADER(QsaSelectF32T512K64D11Loader,  float, float,  false, 512u,  64u, 11u, 16u);
QS_DEFINE_QSA_SELECT_LOADER(QsaSelectHalf128K512D8Loader,  half,  qs_f16, true,  128u, 512u,  8u, 32u);
QS_DEFINE_QSA_SELECT_LOADER(QsaSelectHalf512K512D11Loader, half,  qs_f16, true,  512u, 512u, 11u, 16u);
#undef QS_DEFINE_QSA_SELECT_LOADER

struct QsaSelectIdStore {
    QS_STATIC_CONSTEXPR bool kStripMode = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ids[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* row_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_ids) + (ulong)row * (ulong)ktop;
    }

    static QS_DEVICE QS_FORCEINLINE void write_id(device int* outp, uint pos, int val) {
        outp[pos] = val;
    }
#endif
};

struct QsaSelectStripStore {
    QS_STATIC_CONSTEXPR bool kStripMode = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ids[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* strip_ids_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint num_slots, uint slot_idx, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_ids)
            + ((ulong)row * (ulong)num_slots + (ulong)slot_idx) * (ulong)ktop;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device ushort* strip_ords_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint num_slots, uint slot_idx, uint ktop
    ) {
        return reinterpret_cast<device ushort*>(b.qs__op_strip_ords)
            + ((ulong)row * (ulong)num_slots + (ulong)slot_idx) * (ulong)ktop;
    }

    static QS_DEVICE QS_FORCEINLINE void write_id_ord(
        device int* outp, device ushort* ordp, uint pos, int val, ushort ord
    ) {
        outp[pos] = val;
        ordp[pos] = ord;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaSelectPackedCore {
    template <typename Binding>
    static constexpr qs_u32 hist_bytes() {
        constexpr qs_u32 kDigits = Binding::in_t::kDigits;
        constexpr qs_u32 kTgs = Binding::in_t::kTgs;
        constexpr qs_u32 kBins = (kDigits == 8u) ? 256u : 2048u;
        constexpr qs_u32 kNbanks = (kDigits == 8u) ? 2u : 1u;
        constexpr qs_u32 kHistDb = (kDigits == 8u && kTgs >= 64u) ? 2u : 1u;
        return kHistDb * kNbanks * kBins * 4u;
    }

    template <typename Binding>
    static constexpr qs_u32 sgs_bytes() {
        constexpr qs_u32 kNsimd = Binding::in_t::kTgs / 32u;
        return ((2u * kNsimd * 4u) + 15u) & ~15u;
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return hist_bytes<Binding>() + sgs_bytes<Binding>() + 32u;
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
        typedef typename Loader::ElemT ElemT;

        constexpr uint TGN = Loader::kTgs;
        constexpr uint SIMDW = 32u;
        constexpr uint NSIMD = TGN / SIMDW;
        constexpr bool IS_HALF = Loader::kIsHalf;
        constexpr uint DIGITS = Loader::kDigits;
        constexpr uint BINS = (DIGITS == 8u) ? 256u : 2048u;
        constexpr uint NBANKS = (DIGITS == 8u) ? 2u : 1u;
        constexpr uint HIST_DB = (DIGITS == 8u && TGN >= 64u) ? 2u : 1u;
        constexpr uint NLEV = IS_HALF ? 2u : ((DIGITS == 8u) ? 4u : 3u);
        constexpr uint MAX_BITS = IS_HALF ? 16u : 32u;
        constexpr uint KTOP = Loader::kTopK;
        constexpr int SENTINEL = 2147483647;
        constexpr uint ITEMS_PER_THR = Loader::kItemsThr;
        constexpr uint V4_PASSES = ITEMS_PER_THR / 4u;
        static_assert(NSIMD <= SIMDW, "QsaSelectPackedCore requires NSIMD <= 32");
        static_assert(ITEMS_PER_THR <= 32u && (ITEMS_PER_THR % 4u) == 0u, "ITEMS_PER_THR invalid");

        threadgroup metal::atomic_uint* hist = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        threadgroup uint* sgs_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>());
        threadgroup uint* sh_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>() + sgs_bytes<Binding>());

        const uint row = QS_BLOCK_IDX_Y();
        if (row >= p.qs__op_seq_len) return;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        const uint nb = p.qs__op_nb;
        const int q_pos = p.qs__op_q_offset + int(row);
        const int ratio_v = (int)p.qs__op_ratio;
        uint vb;
        uint blk_off = 0u;
        if constexpr (Store::kStripMode) {
            blk_off = p.qs__op_blk_off;
            const int vbi_glob = (q_pos + 1 > 0) ? ((q_pos + 1) / ratio_v) : 0;
            const uint vb_glob = (vbi_glob > 0) ? uint(vbi_glob) : 0u;
            const uint vb_rem = (vb_glob > blk_off) ? (vb_glob - blk_off) : 0u;
            vb = (vb_rem < nb) ? vb_rem : nb;
        } else {
            const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
            vb = (vbi > 0) ? uint(vbi) : 0u;
        }

        const device ElemT* sc = Loader::row_ptr(b, row, nb);
        device int* outp;
        device ushort* ordp = nullptr;
        if constexpr (Store::kStripMode) {
            outp = Store::strip_ids_ptr(b, row, p.qs__op_num_slots, p.qs__op_slot_idx, KTOP);
            ordp = Store::strip_ords_ptr(b, row, p.qs__op_num_slots, p.qs__op_slot_idx, KTOP);
        } else {
            outp = Store::row_ptr(b, row, KTOP);
        }

        if (vb <= KTOP) {
            for (uint i = tid; i < KTOP; i += TGN) {
                if constexpr (Store::kStripMode) {
                    if (i < vb) {
                        const ushort ord_v = ushort(::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i)) >> 16u);
                        Store::write_id_ord(outp, ordp, i, int(blk_off + i), ord_v);
                    } else {
                        Store::write_id_ord(outp, ordp, i, SENTINEL, 0u);
                    }
                } else {
                    Store::write_id(outp, i, (i < vb) ? int(i) : SENTINEL);
                }
            }
            return;
        }

        uint pref = 0u;
        uint fixed = 0u;
        uint need = KTOP;
        uint T_thresh = 0u;
        uint need_eq = 0u;

        const bool vec16_ok = Loader::is_vec16_aligned(sc);
        const bool vec4_ok = Loader::is_vec4_aligned(sc);

        if (vb <= TGN * ITEMS_PER_THR) {
            if constexpr (Store::kStripMode) {
                static_assert(IS_HALF && ITEMS_PER_THR == 16u && DIGITS == 8u && HIST_DB == 2u, "StripMode requires f16/d8/16-item loader");
                const uint base_t = tid * 16u;
                const bool thr_active = (base_t < vb);
                const uint n_valid = thr_active ? ((vb - base_t < 16u) ? (vb - base_t) : 16u) : 0u;
                ushort4 u0 = ushort4(0u);
                ushort4 u1 = ushort4(0u);
                ushort4 u2 = ushort4(0u);
                ushort4 u3 = ushort4(0u);

                if (thr_active) {
                    if (vec16_ok && base_t + 16u <= vb) {
                        auto ord16 = [](half v) __attribute__((always_inline)) -> ushort {
                            return ushort(::qs_qsa_select_detail::ord_f16_u32(v) >> 16u);
                        };
                        const uint4 w0 = Loader::load_u4(sc, base_t);
                        const half4 lo0 = as_type<half4>(w0.xy);
                        const half4 hi0 = as_type<half4>(w0.zw);
                        u0 = ushort4(ord16(lo0.x), ord16(lo0.y), ord16(lo0.z), ord16(lo0.w));
                        u1 = ushort4(ord16(hi0.x), ord16(hi0.y), ord16(hi0.z), ord16(hi0.w));
                        const uint4 w1 = Loader::load_u4(sc, base_t + 8u);
                        const half4 lo1 = as_type<half4>(w1.xy);
                        const half4 hi1 = as_type<half4>(w1.zw);
                        u2 = ushort4(ord16(lo1.x), ord16(lo1.y), ord16(lo1.z), ord16(lo1.w));
                        u3 = ushort4(ord16(hi1.x), ord16(hi1.y), ord16(hi1.z), ord16(hi1.w));
                    } else {
                        auto ord16 = [](half v) __attribute__((always_inline)) -> ushort {
                            return ushort(::qs_qsa_select_detail::ord_f16_u32(v) >> 16u);
                        };
                        auto load_s4 = [&](uint off) __attribute__((always_inline)) -> ushort4 {
                            return ushort4(
                                (off + 0u < n_valid) ? ord16(Loader::load_scalar(sc, base_t + off + 0u)) : ushort(0u),
                                (off + 1u < n_valid) ? ord16(Loader::load_scalar(sc, base_t + off + 1u)) : ushort(0u),
                                (off + 2u < n_valid) ? ord16(Loader::load_scalar(sc, base_t + off + 2u)) : ushort(0u),
                                (off + 3u < n_valid) ? ord16(Loader::load_scalar(sc, base_t + off + 3u)) : ushort(0u));
                        };
                        u0 = load_s4(0u);
                        u1 = load_s4(4u);
                        u2 = load_s4(8u);
                        u3 = load_s4(12u);
                    }
                }

                const uint my_bank = (sg & (NBANKS - 1u)) * BINS;
                {
                    const uint clr0_n = NBANKS * BINS;
                    for (uint bi = tid; bi < clr0_n; bi += TGN) {
                        metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                    }
                    if (tid == 0u) {
                        sh_flat[0] = 0u; sh_flat[1] = 0u; sh_flat[2] = 0u;
                        sh_flat[4] = 0u; sh_flat[5] = 0u; sh_flat[6] = 0u;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                for (uint lv = 0u; lv < NLEV; ++lv) {
                    const uint width = 8u;
                    const uint nbins = 256u;
                    const uint shift = MAX_BITS - fixed - width;
                    const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
                    const uint sh_b = lv & 1u;
                    const uint sh_off = sh_b * 4u;
                    const uint h_base = sh_b * NBANKS * BINS;

                    uint last_d = 0xFFFFFFFFu;
                    uint run = 0u;
                    if (thr_active) {
                        auto hist_item = [&](uint k, uint u) __attribute__((always_inline)) {
                            if (k < n_valid) {
                                if (fixed == 0u || (u >> hi_b) == pref) {
                                    const uint d_bin = (u >> shift) & (nbins - 1u);
                                    if (d_bin == last_d) {
                                        run += 1u;
                                    } else {
                                        if (run != 0u) {
                                            metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
                                        }
                                        last_d = d_bin;
                                        run = 1u;
                                    }
                                }
                            }
                        };
                        auto hist4 = [&](uint off, ushort4 uv) __attribute__((always_inline)) {
                            hist_item(off + 0u, uint(uv.x));
                            hist_item(off + 1u, uint(uv.y));
                            hist_item(off + 2u, uint(uv.z));
                            hist_item(off + 3u, uint(uv.w));
                        };
                        hist4(0u, u0);
                        hist4(4u, u1);
                        hist4(8u, u2);
                        hist4(12u, u3);
                    }
                    const uint b0 = metal::simd_shuffle(last_d, 0);
                    if (metal::simd_all(run != 0u && last_d == b0)) {
                        const uint sg_sum = metal::simd_sum(run);
                        if (lane == 0u) {
                            metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + b0], sg_sum, metal::memory_order_relaxed);
                        }
                    } else if (run != 0u) {
                        metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    if (sg == 0u) {
                        const uint chunk = nbins / SIMDW;
                        const uint base_b = nbins - (lane + 1u) * chunk;
                        uint tot = 0u;
                        for (uint j = 0u; j < chunk; ++j) {
                            uint c_b = 0u;
                            for (uint bk = 0u; bk < NBANKS; ++bk) {
                                c_b += metal::atomic_load_explicit(&hist[h_base + bk * BINS + base_b + j], metal::memory_order_relaxed);
                            }
                            tot += c_b;
                        }
                        const uint pre = metal::simd_prefix_exclusive_sum(tot);
                        if (pre < need && need <= pre + tot) {
                            uint acc = pre;
                            for (uint jj = chunk; jj > 0u; --jj) {
                                const uint bidx = base_b + jj - 1u;
                                uint c_bin = 0u;
                                for (uint bk = 0u; bk < NBANKS; ++bk) {
                                    c_bin += metal::atomic_load_explicit(&hist[h_base + bk * BINS + bidx], metal::memory_order_relaxed);
                                }
                                if (acc + c_bin >= need) {
                                    sh_flat[sh_off + 0u] = bidx;
                                    sh_flat[sh_off + 1u] = acc;
                                    sh_flat[sh_off + 2u] = c_bin;
                                    break;
                                }
                                acc += c_bin;
                            }
                        }
                    } else if ((lv + 1u) < NLEV) {
                        const uint next_sh = (lv + 1u) & 1u;
                        const uint next_base = next_sh * NBANKS * BINS;
                        const uint clr_n = NBANKS * BINS;
                        const uint clr_tid = tid - 32u;
                        const uint clr_stride = TGN - 32u;
                        for (uint bi = clr_tid; bi < clr_n; bi += clr_stride) {
                            metal::atomic_store_explicit(&hist[next_base + bi], 0u, metal::memory_order_relaxed);
                        }
                        if (tid == 32u) {
                            sh_flat[next_sh * 4u + 0u] = 0u;
                            sh_flat[next_sh * 4u + 1u] = 0u;
                            sh_flat[next_sh * 4u + 2u] = 0u;
                        }
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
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

                const ushort thresh_ord = ushort(T_thresh);
                uint gt_mask = 0u;
                uint eq_mask = 0u;
                if (thr_active) {
                    auto cmp4 = [&](uint off, ushort4 uv) __attribute__((always_inline)) {
                        if (off + 0u < n_valid) { gt_mask |= (uv.x > thresh_ord) ? (1u << (off + 0u)) : 0u; eq_mask |= (uv.x == thresh_ord) ? (1u << (off + 0u)) : 0u; }
                        if (off + 1u < n_valid) { gt_mask |= (uv.y > thresh_ord) ? (1u << (off + 1u)) : 0u; eq_mask |= (uv.y == thresh_ord) ? (1u << (off + 1u)) : 0u; }
                        if (off + 2u < n_valid) { gt_mask |= (uv.z > thresh_ord) ? (1u << (off + 2u)) : 0u; eq_mask |= (uv.z == thresh_ord) ? (1u << (off + 2u)) : 0u; }
                        if (off + 3u < n_valid) { gt_mask |= (uv.w > thresh_ord) ? (1u << (off + 3u)) : 0u; eq_mask |= (uv.w == thresh_ord) ? (1u << (off + 3u)) : 0u; }
                    };
                    cmp4(0u, u0);
                    cmp4(4u, u1);
                    cmp4(8u, u2);
                    cmp4(12u, u3);
                }
                const uint tg_c = metal::popcount(gt_mask);
                const uint te_c = metal::popcount(eq_mask);
                const uint2 scan = ::qs_qsa_select_detail::scan_packed(tg_c, te_c, lane, sg, NSIMD, sgs_flat);
                uint gb = scan.x & 0xffffu;
                uint eb = scan.x >> 16u;

                uint sel_mask = gt_mask | ((eb < need_eq) ? eq_mask : 0u);
                while (sel_mask != 0u) {
                    const uint k = metal::ctz(sel_mask);
                    sel_mask &= (sel_mask - 1u);
                    const uint bit = 1u << k;
                    const int gid = int(blk_off + base_t + k);
                    const ushort4 uv = (k < 8u) ? ((k < 4u) ? u0 : u1) : ((k < 12u) ? u2 : u3);
                    const ushort2 uv2 = ((k & 2u) == 0u) ? uv.xy : uv.zw;
                    const ushort ord_v = ((k & 1u) == 0u) ? uv2.x : uv2.y;
                    if ((gt_mask & bit) != 0u) {
                        const uint pos = gb + ((eb < need_eq) ? eb : need_eq);
                        if (pos < KTOP) Store::write_id_ord(outp, ordp, pos, gid, ord_v);
                        gb += 1u;
                    } else {
                        if (eb < need_eq) {
                            const uint pos = gb + eb;
                            if (pos < KTOP) Store::write_id_ord(outp, ordp, pos, gid, ord_v);
                        }
                        eb += 1u;
                    }
                }
                return;
            } else {
            using OrdT = metal::conditional_t<IS_HALF, ushort, uint>;
            OrdT u_fast[ITEMS_PER_THR];
            const uint base_t = tid * ITEMS_PER_THR;
            const bool thr_active = (base_t < vb);
            const uint n_valid = thr_active ? metal::min(ITEMS_PER_THR, vb - base_t) : 0u;

            auto to_ord = [](ElemT val) __attribute__((always_inline)) -> OrdT {
                const uint o32 = ::qs_qsa_select_detail::ord_val32<ElemT>(val);
                if constexpr (IS_HALF) return ushort(o32 >> 16u);
                else return o32;
            };

            if (thr_active) {
                if constexpr (IS_HALF) {
                    constexpr uint V8_PASSES = ITEMS_PER_THR / 8u;
                    if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
#pragma clang loop unroll(full)
                        for (uint vp = 0u; vp < V8_PASSES; ++vp) {
                            const uint4 w = Loader::load_u4(sc, base_t + vp * 8u);
                            const metal::vec<ElemT, 4> lo = as_type<metal::vec<ElemT, 4>>(w.xy);
                            const metal::vec<ElemT, 4> hi = as_type<metal::vec<ElemT, 4>>(w.zw);
#pragma clang loop unroll(full)
                            for (uint k = 0u; k < 4u; ++k) {
                                u_fast[vp * 8u + k] = to_ord(lo[k]);
                                u_fast[vp * 8u + 4u + k] = to_ord(hi[k]);
                            }
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                            u_fast[k] = (k < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + k)) : OrdT(0);
                        }
                    }
                } else {
                    if (vec16_ok && base_t + ITEMS_PER_THR <= vb) {
#pragma clang loop unroll(full)
                        for (uint vp = 0u; vp < V4_PASSES; ++vp) {
                            const metal::vec<ElemT, 4> v4 = Loader::load_v4(sc, base_t + vp * 4u);
#pragma clang loop unroll(full)
                            for (uint k = 0u; k < 4u; ++k) {
                                u_fast[vp * 4u + k] = to_ord(v4[k]);
                            }
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                            u_fast[k] = (k < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + k)) : OrdT(0);
                        }
                    }
                }
            }

            const uint my_bank = (NBANKS > 1u) ? ((sg & (NBANKS - 1u)) * BINS) : 0u;
            if constexpr (HIST_DB == 2u) {
                const uint clr0_n = NBANKS * BINS;
                for (uint bi = tid; bi < clr0_n; bi += TGN) {
                    metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                }
                if (tid == 0u) {
                    sh_flat[0] = 0u; sh_flat[1] = 0u; sh_flat[2] = 0u;
                    sh_flat[4] = 0u; sh_flat[5] = 0u; sh_flat[6] = 0u;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            for (uint lv = 0u; lv < NLEV; ++lv) {
                const uint width = (DIGITS == 8u) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
                const uint nbins = 1u << width;
                const uint shift = MAX_BITS - fixed - width;
                const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
                const uint sh_b = lv & 1u;
                const uint sh_off = sh_b * 4u;
                const uint h_base = (HIST_DB == 2u) ? (sh_b * NBANKS * BINS) : 0u;

                if constexpr (HIST_DB == 1u) {
                    const uint clr_n = NBANKS * nbins;
                    for (uint bi = tid; bi < clr_n; bi += TGN) {
                        metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                    }
                    if (tid == 0u) {
                        sh_flat[sh_off + 0u] = 0u;
                        sh_flat[sh_off + 1u] = 0u;
                        sh_flat[sh_off + 2u] = 0u;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }

                uint last_d = 0xFFFFFFFFu;
                uint run = 0u;
                if (thr_active) {
#pragma clang loop unroll(full)
                    for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                        if (k < n_valid) {
                            const uint u = uint(u_fast[k]);
                            if (fixed == 0u || (u >> hi_b) == pref) {
                                const uint d_bin = (u >> shift) & (nbins - 1u);
                                if (d_bin == last_d) {
                                    run += 1u;
                                } else {
                                    if (run != 0u) {
                                        metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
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
                        metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + b0], sg_sum, metal::memory_order_relaxed);
                    }
                } else if (run != 0u) {
                    metal::atomic_fetch_add_explicit(&hist[h_base + my_bank + last_d], run, metal::memory_order_relaxed);
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (HIST_DB == 1u && nbins >= TGN) {
                    const uint chunk = nbins / TGN;
                    const uint base_b = nbins - (tid + 1u) * chunk;
                    uint tot = 0u;
                    for (uint j = 0u; j < chunk; ++j) {
                        uint c_b = 0u;
                        for (uint bk = 0u; bk < NBANKS; ++bk) {
                            c_b += metal::atomic_load_explicit(&hist[h_base + bk * BINS + base_b + j], metal::memory_order_relaxed);
                        }
                        tot += c_b;
                    }
                    const uint sg_pre_l = metal::simd_prefix_exclusive_sum(tot);
                    const uint sg_tot = metal::simd_sum(tot);
                    if (lane == 0u) sgs_flat[sg] = sg_tot;
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    const uint a = (lane < NSIMD) ? sgs_flat[lane] : 0u;
                    const uint pa = metal::simd_prefix_exclusive_sum(a);
                    const uint pre = metal::simd_shuffle(pa, sg) + sg_pre_l;
                    if (pre < need && need <= pre + tot) {
                        uint acc = pre;
                        for (uint jj = chunk; jj > 0u; --jj) {
                            const uint bidx = base_b + jj - 1u;
                            uint c_bin = 0u;
                            for (uint bk = 0u; bk < NBANKS; ++bk) {
                                c_bin += metal::atomic_load_explicit(&hist[h_base + bk * BINS + bidx], metal::memory_order_relaxed);
                            }
                            if (acc + c_bin >= need) {
                                sh_flat[sh_off + 0u] = bidx;
                                sh_flat[sh_off + 1u] = acc;
                                sh_flat[sh_off + 2u] = c_bin;
                                break;
                            }
                            acc += c_bin;
                        }
                    }
                } else {
                    if (sg == 0u) {
                        const uint chunk = nbins / SIMDW;
                        const uint base_b = nbins - (lane + 1u) * chunk;
                        uint tot = 0u;
                        for (uint j = 0u; j < chunk; ++j) {
                            uint c_b = 0u;
                            for (uint bk = 0u; bk < NBANKS; ++bk) {
                                c_b += metal::atomic_load_explicit(&hist[h_base + bk * BINS + base_b + j], metal::memory_order_relaxed);
                            }
                            tot += c_b;
                        }
                        const uint pre = metal::simd_prefix_exclusive_sum(tot);
                        if (pre < need && need <= pre + tot) {
                            uint acc = pre;
                            for (uint jj = chunk; jj > 0u; --jj) {
                                const uint bidx = base_b + jj - 1u;
                                uint c_bin = 0u;
                                for (uint bk = 0u; bk < NBANKS; ++bk) {
                                    c_bin += metal::atomic_load_explicit(&hist[h_base + bk * BINS + bidx], metal::memory_order_relaxed);
                                }
                                if (acc + c_bin >= need) {
                                    sh_flat[sh_off + 0u] = bidx;
                                    sh_flat[sh_off + 1u] = acc;
                                    sh_flat[sh_off + 2u] = c_bin;
                                    break;
                                }
                                acc += c_bin;
                            }
                        }
                    } else if (HIST_DB == 2u && (lv + 1u) < NLEV) {
                        const uint next_sh = (lv + 1u) & 1u;
                        const uint next_base = next_sh * NBANKS * BINS;
                        const uint clr_n = NBANKS * BINS;
                        const uint clr_tid = tid - 32u;
                        const uint clr_stride = TGN - 32u;
                        for (uint bi = clr_tid; bi < clr_n; bi += clr_stride) {
                            metal::atomic_store_explicit(&hist[next_base + bi], 0u, metal::memory_order_relaxed);
                        }
                        if (tid == 32u) {
                            sh_flat[next_sh * 4u + 0u] = 0u;
                            sh_flat[next_sh * 4u + 1u] = 0u;
                            sh_flat[next_sh * 4u + 2u] = 0u;
                        }
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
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

            const OrdT thresh_ord = OrdT(T_thresh);
            uint gt_mask = 0u;
            uint eq_mask = 0u;
            if (thr_active) {
#pragma clang loop unroll(full)
                for (uint k = 0u; k < ITEMS_PER_THR; ++k) {
                    if (k < n_valid) {
                        const OrdT u = u_fast[k];
                        gt_mask |= (u > thresh_ord) ? (1u << k) : 0u;
                        eq_mask |= (u == thresh_ord) ? (1u << k) : 0u;
                    }
                }
            }
            const uint tg_c = metal::popcount(gt_mask);
            const uint te_c = metal::popcount(eq_mask);
            const uint2 scan = ::qs_qsa_select_detail::scan_packed(tg_c, te_c, lane, sg, NSIMD, sgs_flat);
            uint gb = scan.x & 0xffffu;
            uint eb = scan.x >> 16u;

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
            return;
            }
        }

        if constexpr (!Store::kStripMode) {
        // Streaming fallback when `vb > TGN * ITEMS_PER_THR` (exact v1 `else` path).
        const uint my_bank_g = (NBANKS > 1u) ? ((sg & (NBANKS - 1u)) * BINS) : 0u;
        if constexpr (HIST_DB == 2u) {
            const uint clr0_n = NBANKS * BINS;
            for (uint bi = tid; bi < clr0_n; bi += TGN) {
                metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
            }
            if (tid == 0u) {
                sh_flat[0] = 0u; sh_flat[1] = 0u; sh_flat[2] = 0u;
                sh_flat[4] = 0u; sh_flat[5] = 0u; sh_flat[6] = 0u;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        for (uint lv = 0u; lv < NLEV; ++lv) {
            const uint width = (DIGITS == 8u) ? 8u : (IS_HALF ? ((lv == 0u) ? 11u : 5u) : ((lv == 2u) ? 10u : 11u));
            const uint nbins = 1u << width;
            const uint shift = 32u - fixed - width;
            const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
            const uint sh_b = lv & 1u;
            const uint sh_off = sh_b * 4u;
            const uint h_base_g = (HIST_DB == 2u) ? (sh_b * NBANKS * BINS) : 0u;

            if constexpr (HIST_DB == 1u) {
                const uint clr_n = NBANKS * nbins;
                for (uint bi = tid; bi < clr_n; bi += TGN) {
                    metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
                }
                if (tid == 0u) {
                    sh_flat[sh_off + 0u] = 0u;
                    sh_flat[sh_off + 1u] = 0u;
                    sh_flat[sh_off + 2u] = 0u;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            uint last_d = 0xFFFFFFFFu;
            uint run = 0u;
            for (uint base = 0u; base < vb; base += TGN * 4u) {
                const uint i0 = base + tid * 4u;
                uint4 u_vec = uint4(0u);
                uint4 ok_vec = uint4(0u);
                if (vec4_ok && i0 + 4u <= vb) {
                    const metal::vec<ElemT, 4> v4 = Loader::load_v4(sc, i0);
                    u_vec = uint4(
                        ::qs_qsa_select_detail::ord_val32<ElemT>(v4.x),
                        ::qs_qsa_select_detail::ord_val32<ElemT>(v4.y),
                        ::qs_qsa_select_detail::ord_val32<ElemT>(v4.z),
                        ::qs_qsa_select_detail::ord_val32<ElemT>(v4.w));
                    ok_vec = uint4(1u);
                } else {
                    if (i0 + 0u < vb) { u_vec.x = ::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 0u)); ok_vec.x = 1u; }
                    if (i0 + 1u < vb) { u_vec.y = ::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 1u)); ok_vec.y = 1u; }
                    if (i0 + 2u < vb) { u_vec.z = ::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 2u)); ok_vec.z = 1u; }
                    if (i0 + 3u < vb) { u_vec.w = ::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 3u)); ok_vec.w = 1u; }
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
                                    metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + last_d], run, metal::memory_order_relaxed);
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
                        metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + b0], sg_sum, metal::memory_order_relaxed);
                    }
                } else if (run != 0u) {
                    metal::atomic_fetch_add_explicit(&hist[h_base_g + my_bank_g + last_d], run, metal::memory_order_relaxed);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg == 0u) {
                const uint chunk = nbins / SIMDW;
                const uint base_b = nbins - (lane + 1u) * chunk;
                uint tot = 0u;
                for (uint j = 0u; j < chunk; ++j) {
                    uint c_b = 0u;
                    for (uint bk = 0u; bk < NBANKS; ++bk) {
                        c_b += metal::atomic_load_explicit(&hist[h_base_g + bk * BINS + base_b + j], metal::memory_order_relaxed);
                    }
                    tot += c_b;
                }
                const uint pre = metal::simd_prefix_exclusive_sum(tot);
                if (pre < need && need <= pre + tot) {
                    uint acc = pre;
                    for (uint jj = chunk; jj > 0u; --jj) {
                        const uint bidx = base_b + jj - 1u;
                        uint c_bin = 0u;
                        for (uint bk = 0u; bk < NBANKS; ++bk) {
                            c_bin += metal::atomic_load_explicit(&hist[h_base_g + bk * BINS + bidx], metal::memory_order_relaxed);
                        }
                        if (acc + c_bin >= need) {
                            sh_flat[sh_off + 0u] = bidx;
                            sh_flat[sh_off + 1u] = acc;
                            sh_flat[sh_off + 2u] = c_bin;
                            break;
                        }
                        acc += c_bin;
                    }
                }
            } else if (HIST_DB == 2u && (lv + 1u) < NLEV) {
                const uint next_sh = (lv + 1u) & 1u;
                const uint next_base = next_sh * NBANKS * BINS;
                const uint clr_n = NBANKS * BINS;
                const uint clr_tid = tid - 32u;
                const uint clr_stride = TGN - 32u;
                for (uint bi = clr_tid; bi < clr_n; bi += clr_stride) {
                    metal::atomic_store_explicit(&hist[next_base + bi], 0u, metal::memory_order_relaxed);
                }
                if (tid == 32u) {
                    sh_flat[next_sh * 4u + 0u] = 0u;
                    sh_flat[next_sh * 4u + 1u] = 0u;
                    sh_flat[next_sh * 4u + 2u] = 0u;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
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
            uint4 gtf = uint4(0u);
            uint4 eq_f = uint4(0u);
            int4 out_idx = int4(SENTINEL);
            uint tg_c = 0u;
            uint te_c = 0u;
            if (vec4_ok && i0 + 4u <= vb) {
                const metal::vec<ElemT, 4> v4 = Loader::load_v4(sc, i0);
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    const uint u = ::qs_qsa_select_detail::ord_val32<ElemT>(v4[k]);
                    out_idx[k] = int(i0 + k);
                    const uint g = (u > T_thresh) ? 1u : 0u;
                    const uint e = (u == T_thresh) ? 1u : 0u;
                    gtf[k] = g; eq_f[k] = e;
                    tg_c += g; te_c += e;
                }
            } else {
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (i0 + k < vb) {
                        const uint u = ::qs_qsa_select_detail::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + k));
                        out_idx[k] = int(i0 + k);
                        const uint g = (u > T_thresh) ? 1u : 0u;
                        const uint e = (u == T_thresh) ? 1u : 0u;
                        gtf[k] = g; eq_f[k] = e;
                        tg_c += g; te_c += e;
                    }
                }
            }
            const uint2 scan = ::qs_qsa_select_detail::scan_packed(tg_c, te_c, lane, sg, NSIMD, sgs_flat + buf * NSIMD);
            uint gb = run_gt + (scan.x & 0xffffu);
            uint eb = run_eq + (scan.x >> 16u);
            const uint tot_g = scan.y & 0xffffu;
            const uint tot_e = scan.y >> 16u;
#pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                if (gtf[k] != 0u) {
                    const uint pos = gb + metal::min(eb, need_eq);
                    if (pos < KTOP) Store::write_id(outp, pos, out_idx[k]);
                    gb += 1u;
                } else if (eq_f[k] != 0u) {
                    if (eb < need_eq) {
                        const uint pos = gb + eb;
                        if (pos < KTOP) Store::write_id(outp, pos, out_idx[k]);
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
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_SELECT_PACKED_CORE_QKH_HPP
