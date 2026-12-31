// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA 16-Way Split MSD-Radix Top-K Selector (`QsaSelectSplitLocalCore` +
// `QsaSelectSplitMergeCore`) and dtype-swappable loader/store hooks.
//
// Ports the plugin's two-stage 16-way split radix select (`QSA_KERNEL == 3` local + `QSA_KERNEL == 4`
// merge, `G = 16`, `K = 512`, `DIGITS = 8`) into two composable KGDAG cores covering BOTH `float32`
// (decode `M=1` and tree/linear verify `M=2..15`) and `float16` (small-M prefill/follow-up chunks)
// with ZERO stack allocas (`allocas = 0`), ZERO unintended outlines, and 0-ULP bit-exact equivalence
// with `QsaSelectPackedCore` (lowest block index wins ties, ascending output order, `0x7fffffff`
// sentinel padding).
//
// Stage 1 (`QsaSelectSplitLocalCore`):
//   - Grid: `(16, seq_len, 1)`, TG: `(512, 1, 1)`, `.mlx_safe`, SMEM = 2,208 B.
//   - Partitions `[0, vb)` into 16 contiguous slices `[lo, hi)`. Uses a zero-alloca 4xvec4 register
//     fast-path for `nsl <= 8192` (all contexts up to 512K) and a 4-item streaming fallback above
//     that (up to 1M `nb = 262,144`).
//
// Stage 2 (`QsaSelectSplitMergeCore`):
//   - Grid: `(1, seq_len, 1)`, TG: `(1024, 1, 1)`, `.mlx_safe`, SMEM = 2,336 B.
//   - Reads all `G * K = 8,192` local candidates ONCE into 2x`int4` + 2x`Ord4` registers (8 items per
//     thread across 1,024 threads, ZERO stack allocas, zero re-reads of `scores` across radix passes)
//     and emits the exact global top-512 block IDs in ascending order.

#ifndef QS_QSA_SELECT_SPLIT_CORE_QKH_HPP
#define QS_QSA_SELECT_SPLIT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#endif

namespace qs_qsa_split_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct Helpers {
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

    template <typename OrdT>
    static QS_DEVICE QS_FORCEINLINE void hist_vec4(
        metal::vec<OrdT, 4> uv,
        uint base_k,
        uint n_valid,
        uint fixed,
        uint hi_b,
        uint pref,
        uint shift,
        uint nbins_mask,
        uint h_base,
        threadgroup metal::atomic_uint* hist,
        thread uint& last_d,
        thread uint& run
    ) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (base_k + k < n_valid) {
                const uint u = uint(uv[k]);
                if (fixed == 0u || (u >> hi_b) == pref) {
                    const uint d_bin = (u >> shift) & nbins_mask;
                    if (d_bin == last_d) {
                        run += 1u;
                    } else {
                        if (run != 0u) {
                            metal::atomic_fetch_add_explicit(&hist[h_base + last_d], run, metal::memory_order_relaxed);
                        }
                        last_d = d_bin;
                        run = 1u;
                    }
                }
            }
        }
    }

    template <typename OrdT>
    static QS_DEVICE QS_FORCEINLINE void hist_vec4_masked(
        metal::vec<OrdT, 4> uv,
        uint vmask4,
        uint fixed,
        uint hi_b,
        uint pref,
        uint shift,
        uint nbins_mask,
        uint h_base,
        threadgroup metal::atomic_uint* hist,
        thread uint& last_d,
        thread uint& run
    ) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if ((vmask4 & (1u << k)) != 0u) {
                const uint u = uint(uv[k]);
                if (fixed == 0u || (u >> hi_b) == pref) {
                    const uint d_bin = (u >> shift) & nbins_mask;
                    if (d_bin == last_d) {
                        run += 1u;
                    } else {
                        if (run != 0u) {
                            metal::atomic_fetch_add_explicit(&hist[h_base + last_d], run, metal::memory_order_relaxed);
                        }
                        last_d = d_bin;
                        run = 1u;
                    }
                }
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE void flush_hist_run(
        uint last_d,
        uint run,
        uint lane,
        uint h_base,
        threadgroup metal::atomic_uint* hist
    ) {
        const uint b0 = metal::simd_shuffle(last_d, 0);
        if (metal::simd_all(run != 0u && last_d == b0)) {
            const uint sg_sum = metal::simd_sum(run);
            if (lane == 0u) {
                metal::atomic_fetch_add_explicit(&hist[h_base + b0], sg_sum, metal::memory_order_relaxed);
            }
        } else if (run != 0u) {
            metal::atomic_fetch_add_explicit(&hist[h_base + last_d], run, metal::memory_order_relaxed);
        }
    }

    template <uint TGN, uint BINS, uint NLEV>
    static QS_DEVICE QS_FORCEINLINE void select_bin_and_clear_next(
        uint lv,
        uint tid,
        uint sg,
        uint lane,
        uint need,
        uint h_base,
        uint sh_off,
        threadgroup metal::atomic_uint* hist,
        threadgroup uint* sh_flat
    ) {
        if (sg == 0u) {
            constexpr uint CHUNK = BINS / 32u;
            const uint base_b = BINS - (lane + 1u) * CHUNK;
            uint tot = 0u;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < CHUNK; ++j) {
                tot += metal::atomic_load_explicit(&hist[h_base + base_b + j], metal::memory_order_relaxed);
            }
            const uint pre = metal::simd_prefix_exclusive_sum(tot);
            if (pre < need && need <= pre + tot) {
                uint acc = pre;
                for (uint jj = CHUNK; jj > 0u; --jj) {
                    const uint bidx = base_b + jj - 1u;
                    const uint c_bin = metal::atomic_load_explicit(&hist[h_base + bidx], metal::memory_order_relaxed);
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
            const uint next_base = next_sh * BINS;
            const uint clr_tid = tid - 32u;
            const uint clr_stride = TGN - 32u;
            for (uint bi = clr_tid; bi < BINS; bi += clr_stride) {
                metal::atomic_store_explicit(&hist[next_base + bi], 0u, metal::memory_order_relaxed);
            }
            if (tid == 32u) {
                sh_flat[next_sh * 4u + 0u] = 0u;
                sh_flat[next_sh * 4u + 1u] = 0u;
                sh_flat[next_sh * 4u + 2u] = 0u;
            }
        }
    }

    template <typename OrdT>
    static QS_DEVICE QS_FORCEINLINE void classify_vec4(
        metal::vec<OrdT, 4> uv,
        uint base_k,
        uint n_valid,
        OrdT thresh_ord,
        thread uint& gt_mask,
        thread uint& eq_mask
    ) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if (base_k + k < n_valid) {
                const OrdT u = uv[k];
                const uint bit = 1u << (base_k + k);
                if (u > thresh_ord) gt_mask |= bit;
                else if (u == thresh_ord) eq_mask |= bit;
            }
        }
    }

    template <typename OrdT>
    static QS_DEVICE QS_FORCEINLINE void classify_vec4_masked(
        metal::vec<OrdT, 4> uv,
        uint base_k,
        uint vmask4,
        OrdT thresh_ord,
        thread uint& gt_mask,
        thread uint& eq_mask
    ) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            if ((vmask4 & (1u << k)) != 0u) {
                const OrdT u = uv[k];
                const uint bit = 1u << (base_k + k);
                if (u > thresh_ord) gt_mask |= bit;
                else if (u == thresh_ord) eq_mask |= bit;
            }
        }
    }
};

template <>
QS_DEVICE QS_FORCEINLINE uint Helpers::ord_val32<float>(float v) {
    return ord_f32(v);
}

template <>
QS_DEVICE QS_FORCEINLINE uint Helpers::ord_val32<half>(half v) {
    return ord_f16_u32(v);
}
#endif

} // namespace qs_qsa_split_detail

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_DEFINE_QSA_SPLIT_LOCAL_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, SPLIT_G_V, TGS_V, K_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef ELEM_T ElemT; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kSplitG = (SPLIT_G_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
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

#define QS_DEFINE_QSA_SPLIT_MERGE_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, SPLIT_G_V, TGS_V, K_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    QS_STATIC_CONSTEXPR bool kDirectOrd = false; \
    typedef ELEM_T ElemT; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kSplitG = (SPLIT_G_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_scores[(size_t)ctx.col_idx]; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ELEM_T* scores_row_ptr( \
        QS_CONST_REF(Bindings) b, uint row, uint nb \
    ) { \
        return reinterpret_cast<const device ELEM_T*>(b.qs__op_scores) + (ulong)row * (ulong)nb; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device int* local_ids_row_ptr( \
        QS_CONST_REF(Bindings) b, uint row, uint nc \
    ) { \
        return reinterpret_cast<const device int*>(b.qs__op_local_ids) + (ulong)row * (ulong)nc; \
    } \
    static QS_DEVICE QS_FORCEINLINE bool is_ids16_aligned(const device int* loc) { \
        return (reinterpret_cast<ulong>(loc) & 15ul) == 0ul; \
    } \
    static QS_DEVICE QS_FORCEINLINE int4 load_ids4(const device int* loc, uint idx) { \
        return *reinterpret_cast<const device int4*>(loc + idx); \
    } \
    static QS_DEVICE QS_FORCEINLINE int load_id_scalar(const device int* loc, uint idx) { \
        return loc[idx]; \
    } \
    static QS_DEVICE QS_FORCEINLINE ELEM_T load_score(const device ELEM_T* sc, uint idx) { \
        return sc[idx]; \
    } \
}
#else
#define QS_DEFINE_QSA_SPLIT_LOCAL_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, SPLIT_G_V, TGS_V, K_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kSplitG = (SPLIT_G_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_scores[(size_t)ctx.col_idx]; \
    } \
}

#define QS_DEFINE_QSA_SPLIT_MERGE_LOADER(NAME, ELEM_T, HOST_T, IS_HALF_V, SPLIT_G_V, TGS_V, K_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    QS_STATIC_CONSTEXPR bool kDirectOrd = false; \
    QS_STATIC_CONSTEXPR bool kIsHalf = (IS_HALF_V); \
    QS_STATIC_CONSTEXPR qs_u32 kSplitG = (SPLIT_G_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTgs = (TGS_V); \
    QS_STATIC_CONSTEXPR qs_u32 kTopK = (K_V); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(QS_CONST_REF(CtxT) ctx) { \
        return ctx.qs__op_scores[(size_t)ctx.col_idx]; \
    } \
}
#endif

QS_DEFINE_QSA_SPLIT_LOCAL_LOADER(QsaSelectSplitLocalF32G16T512K512D8Loader, float, float,  false, 16u, 512u, 512u);
QS_DEFINE_QSA_SPLIT_LOCAL_LOADER(QsaSelectSplitLocalF16G16T512K512D8Loader, half,  qs_f16, true,  16u, 512u, 512u);

QS_DEFINE_QSA_SPLIT_MERGE_LOADER(QsaSelectSplitMergeF32G16T1024K512D8Loader, float, float,  false, 16u, 1024u, 512u);
QS_DEFINE_QSA_SPLIT_MERGE_LOADER(QsaSelectSplitMergeF16G16T1024K512D8Loader, half,  qs_f16, true,  16u, 1024u, 512u);

struct QsaSelectStripMergeF16G16T1024K512D8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kDirectOrd = true;
    QS_STATIC_CONSTEXPR bool kIsHalf = true;
    QS_STATIC_CONSTEXPR qs_u32 kSplitG = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kTgs = 1024u;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = 512u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef half ElemT;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_strip_ords[(size_t)ctx.col_idx];
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* strip_ids_row_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint in_num_slots, uint ktop
    ) {
        return reinterpret_cast<const device int*>(b.qs__op_strip_ids)
            + (ulong)row * (ulong)in_num_slots * (ulong)ktop;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ushort* strip_ords_row_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint in_num_slots, uint ktop
    ) {
        return reinterpret_cast<const device ushort*>(b.qs__op_strip_ords)
            + (ulong)row * (ulong)in_num_slots * (ulong)ktop;
    }
    static QS_DEVICE QS_FORCEINLINE int4 load_ids4(const device int* loc, uint idx) {
        return *reinterpret_cast<const device int4*>(loc + idx);
    }
    static QS_DEVICE QS_FORCEINLINE ushort4 load_ords4(const device ushort* ords, uint idx) {
        return *reinterpret_cast<const device ushort4*>(ords + idx);
    }
#else
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_strip_ords[(size_t)ctx.col_idx];
    }
#endif
};

#undef QS_DEFINE_QSA_SPLIT_LOCAL_LOADER
#undef QS_DEFINE_QSA_SPLIT_MERGE_LOADER

struct QsaSelectSplitLocalStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_local_ids[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* slice_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint g, uint split_g, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_local_ids) + (((ulong)row * (ulong)split_g) + (ulong)g) * (ulong)ktop;
    }

    static QS_DEVICE QS_FORCEINLINE void write_id(device int* outp, uint pos, int val) {
        outp[pos] = val;
    }
#endif
};

struct QsaSelectSplitMergeStore {
    QS_STATIC_CONSTEXPR bool kEmitOrds = false;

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

struct QsaSelectStripCarryStore {
    QS_STATIC_CONSTEXPR bool kEmitOrds = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_carry_ids[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* carry_ids_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint out_num_slots, uint out_slot, uint ktop
    ) {
        return reinterpret_cast<device int*>(b.qs__op_carry_ids)
            + ((ulong)row * (ulong)out_num_slots + (ulong)out_slot) * (ulong)ktop;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device ushort* carry_ords_ptr(
        QS_CONST_REF(Bindings) b, uint row, uint out_num_slots, uint out_slot, uint ktop
    ) {
        return reinterpret_cast<device ushort*>(b.qs__op_carry_ords)
            + ((ulong)row * (ulong)out_num_slots + (ulong)out_slot) * (ulong)ktop;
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

struct QsaSelectSplitLocalCore {
    template <typename Binding>
    static constexpr qs_u32 hist_bytes() {
        return 2u * 256u * 4u; // HIST_DB=2, NBANKS=1, BINS=256 (8-bit radix)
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
        typedef ::qs_qsa_split_detail::Helpers H;

        constexpr uint G = Loader::kSplitG;
        constexpr uint TGN = Loader::kTgs;
        constexpr uint NSIMD = TGN / 32u;
        constexpr bool IS_HALF = Loader::kIsHalf;
        constexpr uint BINS = 256u;
        constexpr uint NLEV = IS_HALF ? 2u : 4u;
        constexpr uint MAX_BITS = IS_HALF ? 16u : 32u;
        constexpr uint KTOP = Loader::kTopK;
        constexpr uint ITEMS_PER_THR = 16u;
        constexpr int SENTINEL = 2147483647;
        static_assert(TGN == 512u && NSIMD == 16u, "QsaSelectSplitLocalCore requires TGS=512");

        threadgroup metal::atomic_uint* hist = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        threadgroup uint* sgs_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>());
        threadgroup uint* sh_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>() + sgs_bytes<Binding>());

        const uint g = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        if (g >= G || row >= p.qs__op_seq_len) return;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        const uint nb = p.qs__op_nb;
        const int q_pos = p.qs__op_q_offset + int(row);
        const int ratio_v = int(p.qs__op_ratio);
        const int vbi = (q_pos + 1 > 0) ? metal::min((q_pos + 1) / ratio_v, int(nb)) : 0;
        const uint vb = (vbi > 0) ? uint(vbi) : 0u;
        const uint lo = uint((ulong(g) * ulong(vb)) / ulong(G));
        const uint hi = uint((ulong(g + 1u) * ulong(vb)) / ulong(G));
        const uint nsl = hi - lo;

        const device ElemT* sc = Loader::row_ptr(b, row, nb);
        device int* outp = Store::slice_ptr(b, row, g, G, KTOP);

        if (nsl <= KTOP) {
            for (uint i = tid; i < KTOP; i += TGN) {
                Store::write_id(outp, i, (i < nsl) ? int(lo + i) : SENTINEL);
            }
            return;
        }

        // Clear initial double-buffer histogram slots.
        for (uint bi = tid; bi < BINS; bi += TGN) {
            metal::atomic_store_explicit(&hist[bi], 0u, metal::memory_order_relaxed);
        }
        if (tid == 0u) {
            sh_flat[0] = 0u; sh_flat[1] = 0u; sh_flat[2] = 0u;
            sh_flat[4] = 0u; sh_flat[5] = 0u; sh_flat[6] = 0u;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint pref = 0u;
        uint fixed = 0u;
        uint need = KTOP;
        uint T_thresh = 0u;
        uint need_eq = 0u;

        // Zero-alloca register fast path for nsl <= 512 * 16 = 8192 (contexts <= 512K).
        if (nsl <= TGN * ITEMS_PER_THR) {
            using OrdT = metal::conditional_t<IS_HALF, ushort, uint>;
            using Ord4 = metal::vec<OrdT, 4>;
            auto to_ord = [](ElemT val) __attribute__((always_inline)) -> OrdT {
                const uint o32 = H::ord_val32<ElemT>(val);
                if constexpr (IS_HALF) return ushort(o32 >> 16u);
                else return o32;
            };

            const uint base_t = lo + tid * ITEMS_PER_THR;
            const bool thr_active = (base_t < hi);
            const uint n_valid = thr_active ? metal::min(ITEMS_PER_THR, hi - base_t) : 0u;
            const bool vec16_ok = Loader::is_vec16_aligned(sc + lo);

            Ord4 u0 = Ord4(0);
            Ord4 u1 = Ord4(0);
            Ord4 u2 = Ord4(0);
            Ord4 u3 = Ord4(0);

            if (thr_active) {
                if constexpr (IS_HALF) {
                    if (vec16_ok && base_t + ITEMS_PER_THR <= hi) {
                        const uint4 w0 = Loader::load_u4(sc, base_t + 0u);
                        const metal::vec<ElemT, 4> a0 = as_type<metal::vec<ElemT, 4>>(w0.xy);
                        const metal::vec<ElemT, 4> a1 = as_type<metal::vec<ElemT, 4>>(w0.zw);
                        const uint4 w1 = Loader::load_u4(sc, base_t + 8u);
                        const metal::vec<ElemT, 4> a2 = as_type<metal::vec<ElemT, 4>>(w1.xy);
                        const metal::vec<ElemT, 4> a3 = as_type<metal::vec<ElemT, 4>>(w1.zw);
                        u0 = Ord4(to_ord(a0.x), to_ord(a0.y), to_ord(a0.z), to_ord(a0.w));
                        u1 = Ord4(to_ord(a1.x), to_ord(a1.y), to_ord(a1.z), to_ord(a1.w));
                        u2 = Ord4(to_ord(a2.x), to_ord(a2.y), to_ord(a2.z), to_ord(a2.w));
                        u3 = Ord4(to_ord(a3.x), to_ord(a3.y), to_ord(a3.z), to_ord(a3.w));
                    } else {
                        u0 = Ord4(
                            (0u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 0u)) : OrdT(0),
                            (1u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 1u)) : OrdT(0),
                            (2u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 2u)) : OrdT(0),
                            (3u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 3u)) : OrdT(0));
                        u1 = Ord4(
                            (4u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 4u)) : OrdT(0),
                            (5u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 5u)) : OrdT(0),
                            (6u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 6u)) : OrdT(0),
                            (7u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 7u)) : OrdT(0));
                        u2 = Ord4(
                            (8u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 8u)) : OrdT(0),
                            (9u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 9u)) : OrdT(0),
                            (10u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 10u)) : OrdT(0),
                            (11u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 11u)) : OrdT(0));
                        u3 = Ord4(
                            (12u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 12u)) : OrdT(0),
                            (13u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 13u)) : OrdT(0),
                            (14u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 14u)) : OrdT(0),
                            (15u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 15u)) : OrdT(0));
                    }
                } else {
                    if (vec16_ok && base_t + ITEMS_PER_THR <= hi) {
                        const metal::vec<ElemT, 4> v0 = Loader::load_v4(sc, base_t + 0u);
                        const metal::vec<ElemT, 4> v1 = Loader::load_v4(sc, base_t + 4u);
                        const metal::vec<ElemT, 4> v2 = Loader::load_v4(sc, base_t + 8u);
                        const metal::vec<ElemT, 4> v3 = Loader::load_v4(sc, base_t + 12u);
                        u0 = Ord4(to_ord(v0.x), to_ord(v0.y), to_ord(v0.z), to_ord(v0.w));
                        u1 = Ord4(to_ord(v1.x), to_ord(v1.y), to_ord(v1.z), to_ord(v1.w));
                        u2 = Ord4(to_ord(v2.x), to_ord(v2.y), to_ord(v2.z), to_ord(v2.w));
                        u3 = Ord4(to_ord(v3.x), to_ord(v3.y), to_ord(v3.z), to_ord(v3.w));
                    } else {
                        u0 = Ord4(
                            (0u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 0u)) : OrdT(0),
                            (1u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 1u)) : OrdT(0),
                            (2u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 2u)) : OrdT(0),
                            (3u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 3u)) : OrdT(0));
                        u1 = Ord4(
                            (4u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 4u)) : OrdT(0),
                            (5u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 5u)) : OrdT(0),
                            (6u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 6u)) : OrdT(0),
                            (7u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 7u)) : OrdT(0));
                        u2 = Ord4(
                            (8u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 8u)) : OrdT(0),
                            (9u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 9u)) : OrdT(0),
                            (10u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 10u)) : OrdT(0),
                            (11u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 11u)) : OrdT(0));
                        u3 = Ord4(
                            (12u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 12u)) : OrdT(0),
                            (13u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 13u)) : OrdT(0),
                            (14u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 14u)) : OrdT(0),
                            (15u < n_valid) ? to_ord(Loader::load_scalar(sc, base_t + 15u)) : OrdT(0));
                    }
                }
            }

            for (uint lv = 0u; lv < NLEV; ++lv) {
                const uint shift = MAX_BITS - fixed - 8u;
                const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
                const uint sh_b = lv & 1u;
                const uint sh_off = sh_b * 4u;
                const uint h_base = sh_b * BINS;

                uint last_d = 0xFFFFFFFFu;
                uint run = 0u;
                if (thr_active) {
                    H::hist_vec4<OrdT>(u0, 0u, n_valid, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
                    H::hist_vec4<OrdT>(u1, 4u, n_valid, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
                    H::hist_vec4<OrdT>(u2, 8u, n_valid, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
                    H::hist_vec4<OrdT>(u3, 12u, n_valid, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
                }
                H::flush_hist_run(last_d, run, lane, h_base, hist);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                H::select_bin_and_clear_next<TGN, BINS, NLEV>(lv, tid, sg, lane, need, h_base, sh_off, hist, sh_flat);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                const uint d_sel = sh_flat[sh_off + 0u];
                const uint above_w = sh_flat[sh_off + 1u];
                const uint cnt_d = sh_flat[sh_off + 2u];
                need = need - above_w;
                pref = (pref << 8u) | d_sel;
                fixed += 8u;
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
                H::classify_vec4<OrdT>(u0, 0u, n_valid, thresh_ord, gt_mask, eq_mask);
                H::classify_vec4<OrdT>(u1, 4u, n_valid, thresh_ord, gt_mask, eq_mask);
                H::classify_vec4<OrdT>(u2, 8u, n_valid, thresh_ord, gt_mask, eq_mask);
                H::classify_vec4<OrdT>(u3, 12u, n_valid, thresh_ord, gt_mask, eq_mask);
            }
            const uint2 scan = H::scan_packed(metal::popcount(gt_mask), metal::popcount(eq_mask), lane, sg, NSIMD, sgs_flat);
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

        // Streaming fallback when nsl > 8192 (contexts > 512K up to 1M nb=262,144).
        const bool vec4_ok = Loader::is_vec4_aligned(sc + lo);
        for (uint lv = 0u; lv < NLEV; ++lv) {
            const uint shift = 32u - fixed - 8u;
            const uint hi_b = (fixed == 0u) ? 31u : (32u - fixed);
            const uint sh_b = lv & 1u;
            const uint sh_off = sh_b * 4u;
            const uint h_base = sh_b * BINS;

            uint last_d = 0xFFFFFFFFu;
            uint run = 0u;
            for (uint base = lo; base < hi; base += TGN * 4u) {
                const uint i0 = base + tid * 4u;
                uint4 u_vec = uint4(0u);
                uint4 ok_vec = uint4(0u);
                if (vec4_ok && i0 + 4u <= hi) {
                    const metal::vec<ElemT, 4> v4 = Loader::load_v4(sc, i0);
                    u_vec = uint4(
                        H::ord_val32<ElemT>(v4.x),
                        H::ord_val32<ElemT>(v4.y),
                        H::ord_val32<ElemT>(v4.z),
                        H::ord_val32<ElemT>(v4.w));
                    ok_vec = uint4(1u);
                } else {
                    if (i0 + 0u < hi) { u_vec.x = H::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 0u)); ok_vec.x = 1u; }
                    if (i0 + 1u < hi) { u_vec.y = H::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 1u)); ok_vec.y = 1u; }
                    if (i0 + 2u < hi) { u_vec.z = H::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 2u)); ok_vec.z = 1u; }
                    if (i0 + 3u < hi) { u_vec.w = H::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + 3u)); ok_vec.w = 1u; }
                }
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (ok_vec[k] != 0u) {
                        const uint u = u_vec[k];
                        if (fixed == 0u || (u >> hi_b) == pref) {
                            const uint d_bin = (u >> shift) & (BINS - 1u);
                            if (d_bin == last_d) {
                                run += 1u;
                            } else {
                                if (run != 0u) {
                                    metal::atomic_fetch_add_explicit(&hist[h_base + last_d], run, metal::memory_order_relaxed);
                                }
                                last_d = d_bin;
                                run = 1u;
                            }
                        }
                    }
                }
            }
            H::flush_hist_run(last_d, run, lane, h_base, hist);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            H::select_bin_and_clear_next<TGN, BINS, NLEV>(lv, tid, sg, lane, need, h_base, sh_off, hist, sh_flat);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint d_sel = sh_flat[sh_off + 0u];
            const uint above_w = sh_flat[sh_off + 1u];
            const uint cnt_d = sh_flat[sh_off + 2u];
            need = need - above_w;
            pref = (pref << 8u) | d_sel;
            fixed += 8u;
            if (cnt_d == need || fixed >= MAX_BITS) {
                T_thresh = (fixed >= 32u) ? pref : (pref << (32u - fixed));
                need_eq = need;
                break;
            }
        }

        uint run_gt = 0u;
        uint run_eq = 0u;
        uint iter_s = 0u;
        for (uint base = lo; base < hi; base += TGN * 4u, ++iter_s) {
            const uint buf = iter_s & 1u;
            const uint i0 = base + tid * 4u;
            uint4 gtf = uint4(0u);
            uint4 eq_f = uint4(0u);
            int4 out_idx = int4(SENTINEL);
            uint tg_c = 0u;
            uint te_c = 0u;
            if (vec4_ok && i0 + 4u <= hi) {
                const metal::vec<ElemT, 4> v4 = Loader::load_v4(sc, i0);
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    const uint u = H::ord_val32<ElemT>(v4[k]);
                    out_idx[k] = int(i0 + k);
                    const uint g_f = (u > T_thresh) ? 1u : 0u;
                    const uint e_f = (u == T_thresh) ? 1u : 0u;
                    gtf[k] = g_f; eq_f[k] = e_f;
                    tg_c += g_f; te_c += e_f;
                }
            } else {
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (i0 + k < hi) {
                        const uint u = H::ord_val32<ElemT>(Loader::load_scalar(sc, i0 + k));
                        out_idx[k] = int(i0 + k);
                        const uint g_f = (u > T_thresh) ? 1u : 0u;
                        const uint e_f = (u == T_thresh) ? 1u : 0u;
                        gtf[k] = g_f; eq_f[k] = e_f;
                        tg_c += g_f; te_c += e_f;
                    }
                }
            }
            const uint2 scan = H::scan_packed(tg_c, te_c, lane, sg, NSIMD, sgs_flat + buf * NSIMD);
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
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

struct QsaSelectSplitMergeCore {
    template <typename Binding>
    static constexpr qs_u32 hist_bytes() {
        return 2u * 256u * 4u; // HIST_DB=2, NBANKS=1, BINS=256 (8-bit radix)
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
        typedef ::qs_qsa_split_detail::Helpers H;

        constexpr uint G = Loader::kSplitG;
        constexpr uint TGN = Loader::kTgs;
        constexpr uint NSIMD = TGN / 32u;
        constexpr bool IS_HALF = Loader::kIsHalf;
        constexpr uint BINS = 256u;
        constexpr uint NLEV = IS_HALF ? 2u : 4u;
        constexpr uint MAX_BITS = IS_HALF ? 16u : 32u;
        constexpr uint KTOP = Loader::kTopK;
        constexpr uint NC = G * KTOP;
        constexpr uint ITEMS_PER_THR = NC / TGN;
        constexpr int SENTINEL = 2147483647;
        static_assert(TGN == 1024u && NSIMD == 32u, "QsaSelectSplitMergeCore requires TGS=1024");
        static_assert(NC == 8192u && ITEMS_PER_THR == 8u, "QsaSelectSplitMergeCore requires G*K == 8192 (8 items/thread)");

        threadgroup metal::atomic_uint* hist = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        threadgroup uint* sgs_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>());
        threadgroup uint* sh_flat = reinterpret_cast<threadgroup uint*>(smem + hist_bytes<Binding>() + sgs_bytes<Binding>());

        const uint row = QS_BLOCK_IDX_Y();
        if (row >= p.qs__op_seq_len) return;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        using OrdT = metal::conditional_t<IS_HALF, ushort, uint>;
        using Ord4 = metal::vec<OrdT, 4>;

        int4 id0;
        int4 id1;
        uint vmask = 0u;
        Ord4 u0 = Ord4(0);
        Ord4 u1 = Ord4(0);
        device int* outp;
        device ushort* out_ordp = nullptr;

        if constexpr (Loader::kDirectOrd) {
            if constexpr (Store::kEmitOrds) {
                outp = Store::carry_ids_ptr(b, row, p.qs__op_out_num_slots, p.qs__op_out_slot, KTOP);
                out_ordp = Store::carry_ords_ptr(b, row, p.qs__op_out_num_slots, p.qs__op_out_slot, KTOP);
            } else {
                outp = Store::row_ptr(b, row, KTOP);
            }
            const uint base_t = tid * ITEMS_PER_THR;
            id0 = int4(SENTINEL);
            id1 = int4(SENTINEL);
            const uint strip_idx = tid >> 6u;
            if (strip_idx < p.qs__op_active_strips) {
                const device int* loc = Loader::strip_ids_row_ptr(b, row, p.qs__op_in_num_slots, KTOP);
                const device ushort* ords = Loader::strip_ords_row_ptr(b, row, p.qs__op_in_num_slots, KTOP);
                id0 = Loader::load_ids4(loc, base_t + 0u);
                id1 = Loader::load_ids4(loc, base_t + 4u);
                u0 = Loader::load_ords4(ords, base_t + 0u);
                u1 = Loader::load_ords4(ords, base_t + 4u);
#pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    if (id0[k] != SENTINEL) vmask |= (1u << k);
                    if (id1[k] != SENTINEL) vmask |= (1u << (4u + k));
                }
            }
        } else {
            const uint nb = p.qs__op_nb;
            const device ElemT* sc = Loader::scores_row_ptr(b, row, nb);
            const device int* loc = Loader::local_ids_row_ptr(b, row, NC);
            outp = Store::row_ptr(b, row, KTOP);
            auto to_ord = [](ElemT val) __attribute__((always_inline)) -> OrdT {
                const uint o32 = H::ord_val32<ElemT>(val);
                if constexpr (IS_HALF) return ushort(o32 >> 16u);
                else return o32;
            };
            const uint base_t = tid * ITEMS_PER_THR;
            if (Loader::is_ids16_aligned(loc)) {
                id0 = Loader::load_ids4(loc, base_t + 0u);
                id1 = Loader::load_ids4(loc, base_t + 4u);
            } else {
                id0 = int4(
                    Loader::load_id_scalar(loc, base_t + 0u),
                    Loader::load_id_scalar(loc, base_t + 1u),
                    Loader::load_id_scalar(loc, base_t + 2u),
                    Loader::load_id_scalar(loc, base_t + 3u));
                id1 = int4(
                    Loader::load_id_scalar(loc, base_t + 4u),
                    Loader::load_id_scalar(loc, base_t + 5u),
                    Loader::load_id_scalar(loc, base_t + 6u),
                    Loader::load_id_scalar(loc, base_t + 7u));
            }
#pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const int lid0 = id0[k];
                if (lid0 != SENTINEL) {
                    vmask |= (1u << k);
                    u0[k] = to_ord(Loader::load_score(sc, uint(lid0)));
                }
                const int lid1 = id1[k];
                if (lid1 != SENTINEL) {
                    vmask |= (1u << (4u + k));
                    u1[k] = to_ord(Loader::load_score(sc, uint(lid1)));
                }
            }
        }

        // Simultaneously clear initial histogram slot and count total valid candidates.
        if (tid < BINS) {
            metal::atomic_store_explicit(&hist[tid], 0u, metal::memory_order_relaxed);
        }
        if (tid == 0u) {
            sh_flat[0] = 0u; sh_flat[1] = 0u; sh_flat[2] = 0u;
            sh_flat[4] = 0u; sh_flat[5] = 0u; sh_flat[6] = 0u;
        }
        const uint local_v = metal::popcount(vmask);
        const uint sg_v = metal::simd_sum(local_v);
        if (lane == 0u) sgs_flat[sg] = sg_v;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint sg_val = sgs_flat[lane];
        const uint nvalid = metal::simd_sum(sg_val);

        if (nvalid <= KTOP) {
            const uint off_v = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(sg_val), sg);
            uint pos = off_v + metal::simd_prefix_exclusive_sum(local_v);
            uint rem = vmask;
            while (rem != 0u) {
                const uint k = metal::ctz(rem);
                rem &= (rem - 1u);
                const int bid = (k < 4u) ? id0[k] : id1[k - 4u];
                if constexpr (Store::kEmitOrds) {
                    const ushort ord_v = ushort((k < 4u) ? u0[k] : u1[k - 4u]);
                    if (pos < KTOP) Store::write_id_ord(outp, out_ordp, pos, bid, ord_v);
                } else {
                    if (pos < KTOP) Store::write_id(outp, pos, bid);
                }
                pos += 1u;
            }
            if (tid >= nvalid && tid < KTOP) {
                if constexpr (Store::kEmitOrds) {
                    Store::write_id_ord(outp, out_ordp, tid, SENTINEL, 0u);
                } else {
                    Store::write_id(outp, tid, SENTINEL);
                }
            }
            return;
        }

        uint pref = 0u;
        uint fixed = 0u;
        uint need = KTOP;
        uint T_thresh = 0u;
        uint need_eq = 0u;

        const uint vmask0 = vmask & 0xFu;
        const uint vmask1 = (vmask >> 4u) & 0xFu;

        for (uint lv = 0u; lv < NLEV; ++lv) {
            const uint shift = MAX_BITS - fixed - 8u;
            const uint hi_b = (fixed == 0u) ? (MAX_BITS - 1u) : (MAX_BITS - fixed);
            const uint sh_b = lv & 1u;
            const uint sh_off = sh_b * 4u;
            const uint h_base = sh_b * BINS;

            uint last_d = 0xFFFFFFFFu;
            uint run = 0u;
            if (vmask != 0u) {
                H::hist_vec4_masked<OrdT>(u0, vmask0, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
                H::hist_vec4_masked<OrdT>(u1, vmask1, fixed, hi_b, pref, shift, BINS - 1u, h_base, hist, last_d, run);
            }
            H::flush_hist_run(last_d, run, lane, h_base, hist);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            H::select_bin_and_clear_next<TGN, BINS, NLEV>(lv, tid, sg, lane, need, h_base, sh_off, hist, sh_flat);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint d_sel = sh_flat[sh_off + 0u];
            const uint above_w = sh_flat[sh_off + 1u];
            const uint cnt_d = sh_flat[sh_off + 2u];
            need = need - above_w;
            pref = (pref << 8u) | d_sel;
            fixed += 8u;
            if (cnt_d == need || fixed >= MAX_BITS) {
                T_thresh = (fixed >= MAX_BITS) ? pref : (pref << (MAX_BITS - fixed));
                need_eq = need;
                break;
            }
        }

        const OrdT thresh_ord = OrdT(T_thresh);
        uint gt_mask = 0u;
        uint eq_mask = 0u;
        if (vmask != 0u) {
            H::classify_vec4_masked<OrdT>(u0, 0u, vmask0, thresh_ord, gt_mask, eq_mask);
            H::classify_vec4_masked<OrdT>(u1, 4u, vmask1, thresh_ord, gt_mask, eq_mask);
        }
        const uint2 scan = H::scan_packed(metal::popcount(gt_mask), metal::popcount(eq_mask), lane, sg, NSIMD, sgs_flat + NSIMD);
        uint gb = scan.x & 0xffffu;
        uint eb = scan.x >> 16u;

        uint sel_mask = gt_mask | ((eb < need_eq) ? eq_mask : 0u);
        if constexpr (Store::kEmitOrds) {
            while (sel_mask != 0u) {
                const uint k = metal::ctz(sel_mask);
                sel_mask &= (sel_mask - 1u);
                const uint bit = 1u << k;
                const int bid = (k < 4u) ? id0[k] : id1[k - 4u];
                const ushort ord_v = ushort((k < 4u) ? u0[k] : u1[k - 4u]);
                if ((gt_mask & bit) != 0u) {
                    const uint pos = gb + ((eb < need_eq) ? eb : need_eq);
                    if (pos < KTOP) Store::write_id_ord(outp, out_ordp, pos, bid, ord_v);
                    gb += 1u;
                } else {
                    if (eb < need_eq) {
                        const uint pos = gb + eb;
                        if (pos < KTOP) Store::write_id_ord(outp, out_ordp, pos, bid, ord_v);
                    }
                    eb += 1u;
                }
            }
            return;
        } else {
        while (sel_mask != 0u) {
            const uint k = metal::ctz(sel_mask);
            sel_mask &= (sel_mask - 1u);
            const uint bit = 1u << k;
            const int bid = (k < 4u) ? id0[k] : id1[k - 4u];
            if ((gt_mask & bit) != 0u) {
                const uint pos = gb + metal::min(eb, need_eq);
                if (pos < KTOP) Store::write_id(outp, pos, bid);
                gb += 1u;
            } else {
                if (eb < need_eq) {
                    const uint pos = gb + eb;
                    if (pos < KTOP) Store::write_id(outp, pos, bid);
                }
                eb += 1u;
            }
        }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_SELECT_SPLIT_CORE_QKH_HPP
