// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX BF16 MatmulCore (`NaxBf16MatmulCore`) and Split-K Accumulator
// (`NaxBf16SplitKAccumCore`) matching Apple MLX `affine_qmm_t_nax` / `affine_qmm_t_nax_splitk`
// bit-for-bit in `.mlx_safe` order with swappable `MlxAffineLoaderImpl<BITS, GROUP_SIZE>`.
//
// Two TGP-staged NAX schedules selected at compile time from `Tile::WM`, `Tile::WN`, `Tile::SPLIT_K`:
//   - Staged double-buffered (`WN == 1`, `WM == 4`, `BM = 64, BN = 64, BK = 64`, `SMEM = 18,432 B`):
//     overlaps `WeightLoader::fetch(step + 1)` and `a_next` loads with `16x32x16` NAX MMA,
//     1 `threadgroup_barrier` per K=64 step. Supports both `SPLIT_K == 1` (`bf16` out) and
//     `SPLIT_K > 1` (`f32` partial out per `tgid.z`).
//   - General TGP (`WN == 2`, `WM == 2`, `BM in {32, 64}, BN = 64, BK = 64`, `SMEM = 9,216 B`):
//     handles arbitrary `N` (`ALIGN_N == false`, e.g. `N = 1, 4, 32`) and unaligned `x` safely.
//
// Both schedules execute Apple Metal 4.0 `mpp::tensor_ops::matmul2d<16, 32, 16, false, true, true>`
// in MLX's exact `k = 0, 16, 32, 48, ...` fragment order so every output bit matches MLX 0.33.0.

#ifndef QS_NAX_BF16_MATMUL_CORE_QKH_HPP
#define QS_NAX_BF16_MATMUL_CORE_QKH_HPP

#include "nax_bf16_mlx_affine_loaders.qkh.hpp"

namespace qs_hooks {

/// BF16 tile store epilogue (`SPLIT_K == 1`: writes `[M, N]` bfloat16).
struct NaxBf16StoreBf16 {
    QS_STATIC_CONSTEXPR bool is_splitk_f32 = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_base(
        QS_CONST_REF(Bindings) b,
        size_t part_elem_offset
    ) {
        (void)part_elem_offset;
        return reinterpret_cast<device bfloat*>(b.qs__op_y_out);
    }
#endif
};

/// F32 partial tile store epilogue (`SPLIT_K > 1`: writes `[split_k, M, N]` f32 partials).
struct NaxBf16StoreSplitKF32 {
    QS_STATIC_CONSTEXPR bool is_splitk_f32 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* out_base(
        QS_CONST_REF(Bindings) b,
        size_t part_elem_offset
    ) {
        return reinterpret_cast<device float*>(b.qs__op_y_out) + part_elem_offset;
    }
#endif
};

/// Split-K accumulator loader (`C_split: [split_k, M, N] f32`).
struct NaxBf16SplitKAccumLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_c_split[ctx.col_idx];
    }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_bf16_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_bf16_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable Metal 4.0 NAX BF16 MatmulCore for MLX affine quantized weights.
/// Grid: `(ceil(N / BN), ceil(M / BM), split_k)`, Threadgroup: `(32, WN, WM)` (or `(128, 1, 1)`).
struct NaxBf16MatmulCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::Tile::WN == 1u ? 2u : 1u) *
            Binding::Tile::BN *
            Binding::weight_t::tgp_stride(Binding::Tile::FG) * 2u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP)
        typedef typename Binding::Tile T;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_nax_bf16_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 BK = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 WM = T::WM;
        constexpr qs_u32 WN = T::WN;
        constexpr bool ALIGN_N = T::ALIGN_N;
        constexpr bool IS_SPLITK = Store::is_splitk_f32;

        QS_STATIC_ASSERT(BK == 64u && BN == 64u, "NaxBf16MatmulCore requires BK=64, BN=64");
        QS_STATIC_ASSERT(NSG == 4u && WM * WN == 4u, "NaxBf16MatmulCore requires 4 simdgroups");
        QS_STATIC_ASSERT(WeightLoader::uses_tgp_staging, "NaxBf16MatmulCore requires TGP-staged WeightLoader");
        QS_STATIC_ASSERT(smem_bytes<Binding>() <= 32768u, "SMEM exceeds 32 KiB limit");

        const int M = static_cast<int>(p.qs__op_m_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const int K = static_cast<int>(p.qs__op_k_dim);
        if (M <= 0 || N <= 0 || K <= 0) return;

        const int y_col = static_cast<int>(QS_BLOCK_IDX_X()) * static_cast<int>(BN);
        const int y_row = static_cast<int>(QS_BLOCK_IDX_Y()) * static_cast<int>(BM);
        if (y_row >= M || y_col >= N) return;

        int k_start = 0;
        int k_end = K;
        size_t part_elem_offset = 0u;
        if constexpr (IS_SPLITK) {
            const int part_z = static_cast<int>(QS_BLOCK_IDX_Z());
            const int k_part = static_cast<int>(p.qs__op_k_partition_size);
            k_start = part_z * k_part;
            const int rem_k = K - k_start;
            k_end = (rem_k < k_part) ? rem_k : k_part;
            if (k_end <= 0) return;
            part_elem_offset = static_cast<size_t>(part_z) * static_cast<size_t>(M) * static_cast<size_t>(N);
        }

        constexpr qs_u32 BK_PADDED = WeightLoader::tgp_stride(BK); // 72
        constexpr qs_u32 TILE_SIZE = BN * BK_PADDED;
        threadgroup bfloat* Ws = reinterpret_cast<threadgroup bfloat*>(smem);

        const ushort simd_gid = static_cast<ushort>(QS_HW_WARP_ID());
        const ushort simd_lid = static_cast<ushort>(QS_HW_LANE_ID());
        const int tid = static_cast<int>(simd_gid) * 32 + static_cast<int>(simd_lid);
        const short2 sc = ::qs_nax_bf16_detail::Nax16x32Ops::frag_coord(simd_lid);

        const device bfloat* x_base = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + k_start;
        auto w_state = WeightLoader::template init<BM, BN, BK, NT>(b, p, y_col, N, K, k_start, tid);

        if constexpr (WN == 1u) {
            // ── Staged Double-Buffered NAX Schedule (WM=4, WN=1, SM=16, BN=64) ──
            // Exact match to MLX `qmm_t_nax_staged_impl` (`quantized_nax.h:925-1085`).
            constexpr int SM = static_cast<int>(BM / WM);
            constexpr int TM = SM / 16;
            QS_STATIC_ASSERT(TM == 1, "Staged schedule requires SM=16 (BM=64, WM=4)");

            const int tile_rows = ((M - y_row) < static_cast<int>(BM)) ? (M - y_row) : static_cast<int>(BM);
            const int sm = SM * static_cast<int>(simd_gid);
            const int rows = ((tile_rows - sm) < SM) ? (tile_rows - sm) : SM;

            const int r0 = ((sm + static_cast<int>(sc.y)) < (tile_rows - 1))
                ? (sm + static_cast<int>(sc.y))
                : (tile_rows - 1);
            const int r1 = ((sm + static_cast<int>(sc.y) + 8) < (tile_rows - 1))
                ? (sm + static_cast<int>(sc.y) + 8)
                : (tile_rows - 1);
            const device bfloat* x0 = x_base + static_cast<size_t>(y_row + r0) * static_cast<size_t>(K) + static_cast<size_t>(sc.x);
            const device bfloat* x1 = x_base + static_cast<size_t>(y_row + r1) * static_cast<size_t>(K) + static_cast<size_t>(sc.x);

            metal::vec<float, 8> d0 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d1 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d2 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d3 = metal::vec<float, 8>(0.0f);

            metal::vec<bfloat, 4> ac0_0 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac0_1 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac0_2 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac0_3 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac1_0 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac1_1 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac1_2 = metal::vec<bfloat, 4>(bfloat(0.0f));
            metal::vec<bfloat, 4> ac1_3 = metal::vec<bfloat, 4>(bfloat(0.0f));

            {
                auto w_reg0 = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, 0);
                WeightLoader::template store_tgp<BM, BN, BK, BK_PADDED, NT>(w_state, w_reg0, Ws);
            }
            if (rows > 0) {
                ac0_0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + 0);
                ac1_0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + 0);
                ac0_1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + 16);
                ac1_1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + 16);
                ac0_2 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + 32);
                ac1_2 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + 32);
                ac0_3 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + 48);
                ac1_3 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + 48);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int n_steps = k_end / static_cast<int>(BK);
            for (int it = 0; it < n_steps; ++it) {
                const bool more = (it + 1) < n_steps;
                auto w_nxt = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, more ? (it + 1) : it);

                if (rows > 0) {
                    const int kn = (more ? (it + 1) : it) * static_cast<int>(BK);
                    const metal::vec<bfloat, 4> an0_0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + kn + 0);
                    const metal::vec<bfloat, 4> an1_0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + kn + 0);
                    const metal::vec<bfloat, 4> an0_1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + kn + 16);
                    const metal::vec<bfloat, 4> an1_1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + kn + 16);
                    const metal::vec<bfloat, 4> an0_2 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + kn + 32);
                    const metal::vec<bfloat, 4> an1_2 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + kn + 32);
                    const metal::vec<bfloat, 4> an0_3 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + kn + 48);
                    const metal::vec<bfloat, 4> an1_3 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + kn + 48);

                    const threadgroup bfloat* ws = Ws + (it & 1) * TILE_SIZE +
                        static_cast<size_t>(sc.y) * BK_PADDED + static_cast<size_t>(sc.x);

                    #define QS_STAGED_MMA_STEP(S_OFF, A0, A1)                                            \
                        do {                                                                             \
                            const metal::vec<bfloat, 8> a_frag(                                          \
                                (A0)[0], (A0)[1], (A0)[2], (A0)[3],                                      \
                                (A1)[0], (A1)[1], (A1)[2], (A1)[3]                                       \
                            );                                                                           \
                            {                                                                            \
                                const threadgroup bfloat* p0 = ws + (S_OFF);                             \
                                const threadgroup bfloat* p1 = p0 + 16 * BK_PADDED;                      \
                                const metal::vec<bfloat, 4> u00 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0); \
                                const metal::vec<bfloat, 4> u01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0 + 8 * BK_PADDED); \
                                const metal::vec<bfloat, 4> u10 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1); \
                                const metal::vec<bfloat, 4> u11 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1 + 8 * BK_PADDED); \
                                const metal::vec<bfloat, 8> b0(u00[0], u00[1], u00[2], u00[3], u01[0], u01[1], u01[2], u01[3]); \
                                const metal::vec<bfloat, 8> b1(u10[0], u10[1], u10[2], u10[3], u11[0], u11[1], u11[2], u11[3]); \
                                ::qs_nax_bf16_detail::Nax16x32Ops::mma_16x32x16_nt(d0, d1, a_frag, b0, b1); \
                            }                                                                            \
                            {                                                                            \
                                const threadgroup bfloat* p0 = ws + 32 * BK_PADDED + (S_OFF);            \
                                const threadgroup bfloat* p1 = p0 + 16 * BK_PADDED;                      \
                                const metal::vec<bfloat, 4> u00 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0); \
                                const metal::vec<bfloat, 4> u01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0 + 8 * BK_PADDED); \
                                const metal::vec<bfloat, 4> u10 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1); \
                                const metal::vec<bfloat, 4> u11 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1 + 8 * BK_PADDED); \
                                const metal::vec<bfloat, 8> b0(u00[0], u00[1], u00[2], u00[3], u01[0], u01[1], u01[2], u01[3]); \
                                const metal::vec<bfloat, 8> b1(u10[0], u10[1], u10[2], u10[3], u11[0], u11[1], u11[2], u11[3]); \
                                ::qs_nax_bf16_detail::Nax16x32Ops::mma_16x32x16_nt(d2, d3, a_frag, b0, b1); \
                            }                                                                            \
                        } while (0)

                    QS_STAGED_MMA_STEP(0, ac0_0, ac1_0);
                    QS_STAGED_MMA_STEP(16, ac0_1, ac1_1);
                    QS_STAGED_MMA_STEP(32, ac0_2, ac1_2);
                    QS_STAGED_MMA_STEP(48, ac0_3, ac1_3);
                    #undef QS_STAGED_MMA_STEP

                    ac0_0 = an0_0; ac1_0 = an1_0;
                    ac0_1 = an0_1; ac1_1 = an1_1;
                    ac0_2 = an0_2; ac1_2 = an1_2;
                    ac0_3 = an0_3; ac1_3 = an1_3;
                }
                if (more) {
                    WeightLoader::template store_tgp<BM, BN, BK, BK_PADDED, NT>(
                        w_state,
                        w_nxt,
                        Ws + ((it + 1) & 1) * TILE_SIZE
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (rows <= 0) return;
            auto y_out = Store::out_base(b, part_elem_offset) +
                static_cast<size_t>(y_row + sm) * static_cast<size_t>(N) + static_cast<size_t>(y_col);
            const int cols = ALIGN_N ? static_cast<int>(BN) : (((N - y_col) < static_cast<int>(BN)) ? (N - y_col) : static_cast<int>(BN));
            if (rows == SM && cols == static_cast<int>(BN)) {
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d0, y_out + 0, N, sc);
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d1, y_out + 16, N, sc);
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d2, y_out + 32, N, sc);
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d3, y_out + 48, N, sc);
            } else {
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d0, y_out + 0, N, sc, rows, cols - 0);
                if (cols > 16) ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d1, y_out + 16, N, sc, rows, cols - 16);
                if (cols > 32) ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d2, y_out + 32, N, sc, rows, cols - 32);
                if (cols > 48) ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d3, y_out + 48, N, sc, rows, cols - 48);
            }
        } else {
            // ── General Single-Buffered TGP NAX Schedule (WM=2, WN=2, BM in {32, 64}, BN=64) ──
            // Exact match to MLX `qmm_t_nax_tgp_impl` (`quantized_nax.h:1100-1235`).
            // Safely handles any `N >= 1` (`N = 1, 4, 32`), any `M >= 1`, and unaligned `x`.
            constexpr int SM = static_cast<int>(BM / WM); // 16 or 32
            constexpr int SN = static_cast<int>(BN / WN); // 32
            constexpr int TM = SM / 16;                   // 1 or 2
            QS_STATIC_ASSERT(SN == 32 && (TM == 1 || TM == 2), "TGP schedule requires SN=32, TM in {1, 2}");

            const int sg_m = static_cast<int>(simd_gid / WN) * SM;
            const int sg_n = static_cast<int>(simd_gid % WN) * SN;
            const int lim_m = M - (y_row + sg_m);
            const int lim_n = ALIGN_N ? SN : (N - (y_col + sg_n));
            const int sgp_sm = (lim_m < SM) ? lim_m : SM;
            const int sgp_sn = (lim_n < SN) ? lim_n : SN;
            const bool aligned_m = (sgp_sm == SM);

            metal::vec<float, 8> d0_0 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d1_0 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d0_1 = metal::vec<float, 8>(0.0f);
            metal::vec<float, 8> d1_1 = metal::vec<float, 8>(0.0f);

            const device bfloat* x_sg = x_base + static_cast<size_t>(y_row + sg_m) * static_cast<size_t>(K);
            const int n_steps = k_end / static_cast<int>(BK);
            for (int it = 0; it < n_steps; ++it) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto w_reg = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, it);
                    WeightLoader::template store_tgp<BM, BN, BK, BK_PADDED, NT>(w_state, w_reg, Ws);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sgp_sm > 0 && sgp_sn > 0) {
                    const device bfloat* xk = x_sg + static_cast<size_t>(it) * static_cast<size_t>(BK);
                    const threadgroup bfloat* ws_sg = Ws +
                        static_cast<size_t>(sg_n + static_cast<int>(sc.y)) * BK_PADDED + static_cast<size_t>(sc.x);
                    #pragma clang loop unroll(full)
                    for (short s = 0; s < 4; ++s) {
                        const threadgroup bfloat* p0 = ws_sg + s * 16;
                        const threadgroup bfloat* p1 = p0 + 16 * BK_PADDED;
                        const metal::vec<bfloat, 4> u00 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0);
                        const metal::vec<bfloat, 4> u01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0 + 8 * BK_PADDED);
                        const metal::vec<bfloat, 4> u10 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1);
                        const metal::vec<bfloat, 4> u11 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1 + 8 * BK_PADDED);
                        const metal::vec<bfloat, 8> b0(u00[0], u00[1], u00[2], u00[3], u01[0], u01[1], u01[2], u01[3]);
                        const metal::vec<bfloat, 8> b1(u10[0], u10[1], u10[2], u10[3], u11[0], u11[1], u11[2], u11[3]);
                        // m = 0
                        {
                            metal::vec<bfloat, 8> a_frag(bfloat(0.0f));
                            const int r0 = static_cast<int>(sc.y);
                            const int r1 = r0 + 8;
                            if (aligned_m) {
                                const device bfloat* xp0 = xk + static_cast<size_t>(r0) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                const device bfloat* xp1 = xk + static_cast<size_t>(r1) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                a_frag = metal::vec<bfloat, 8>(xp0[0], xp0[1], xp0[2], xp0[3], xp1[0], xp1[1], xp1[2], xp1[3]);
                            } else {
                                if (r0 < sgp_sm) {
                                    const device bfloat* xp0 = xk + static_cast<size_t>(r0) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                    a_frag[0] = xp0[0]; a_frag[1] = xp0[1]; a_frag[2] = xp0[2]; a_frag[3] = xp0[3];
                                }
                                if (r1 < sgp_sm) {
                                    const device bfloat* xp1 = xk + static_cast<size_t>(r1) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                    a_frag[4] = xp1[0]; a_frag[5] = xp1[1]; a_frag[6] = xp1[2]; a_frag[7] = xp1[3];
                                }
                            }
                            ::qs_nax_bf16_detail::Nax16x32Ops::mma_16x32x16_nt(d0_0, d1_0, a_frag, b0, b1);
                        }
                        if constexpr (TM == 2) {
                            metal::vec<bfloat, 8> a_frag(bfloat(0.0f));
                            const int r0 = 16 + static_cast<int>(sc.y);
                            const int r1 = r0 + 8;
                            if (aligned_m) {
                                const device bfloat* xp0 = xk + static_cast<size_t>(r0) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                const device bfloat* xp1 = xk + static_cast<size_t>(r1) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                a_frag = metal::vec<bfloat, 8>(xp0[0], xp0[1], xp0[2], xp0[3], xp1[0], xp1[1], xp1[2], xp1[3]);
                            } else {
                                if (r0 < sgp_sm) {
                                    const device bfloat* xp0 = xk + static_cast<size_t>(r0) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                    a_frag[0] = xp0[0]; a_frag[1] = xp0[1]; a_frag[2] = xp0[2]; a_frag[3] = xp0[3];
                                }
                                if (r1 < sgp_sm) {
                                    const device bfloat* xp1 = xk + static_cast<size_t>(r1) * static_cast<size_t>(K) + static_cast<size_t>(s * 16 + sc.x);
                                    a_frag[4] = xp1[0]; a_frag[5] = xp1[1]; a_frag[6] = xp1[2]; a_frag[7] = xp1[3];
                                }
                            }
                            ::qs_nax_bf16_detail::Nax16x32Ops::mma_16x32x16_nt(d0_1, d1_1, a_frag, b0, b1);
                        }
                    }
                }
            }

            if (sgp_sm <= 0 || sgp_sn <= 0) return;
            auto y_sg = Store::out_base(b, part_elem_offset) +
                static_cast<size_t>(y_row + sg_m) * static_cast<size_t>(N) + static_cast<size_t>(y_col + sg_n);
            if (aligned_m && sgp_sn == SN) {
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d0_0, y_sg, N, sc);
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d1_0, y_sg + 16, N, sc);
                if constexpr (TM == 2) {
                    ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d0_1, y_sg + static_cast<size_t>(16) * static_cast<size_t>(N), N, sc);
                    ::qs_nax_bf16_detail::Nax16x32Ops::store_frag(d1_1, y_sg + static_cast<size_t>(16) * static_cast<size_t>(N) + 16, N, sc);
                }
            } else {
                ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d0_0, y_sg, N, sc, sgp_sm, sgp_sn);
                if (sgp_sn > 16) {
                    ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d1_0, y_sg + 16, N, sc, sgp_sm, sgp_sn - 16);
                }
                if constexpr (TM == 2) {
                    const int rm = sgp_sm - 16;
                    if (rm > 0) {
                        ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d0_1, y_sg + static_cast<size_t>(16) * static_cast<size_t>(N), N, sc, rm, sgp_sn);
                        if (sgp_sn > 16) {
                            ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d1_1, y_sg + static_cast<size_t>(16) * static_cast<size_t>(N) + 16, N, sc, rm, sgp_sn - 16);
                        }
                    }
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

/// Composable Split-K F32 -> BF16 reduction core (matches `qs_mlx_gemm_splitk_accum_bf16_f32` 0-ULP).
/// Grid: `(ceil(N / 32), M, 1)` threadgroups, TG: `(32, 1, 1)`.
struct NaxBf16SplitKAccumCore {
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
        const qs_u32 col = QS_BLOCK_IDX_X() * 32u + QS_HW_LANE_ID();
        const qs_u32 row = QS_BLOCK_IDX_Y();
        if (col >= p.qs__op_n_dim || row >= p.qs__op_m_dim) return;

        const size_t base = static_cast<size_t>(row) * static_cast<size_t>(p.qs__op_n_dim) + static_cast<size_t>(col);
        const size_t stride = static_cast<size_t>(p.qs__op_m_dim) * static_cast<size_t>(p.qs__op_n_dim);
        const device float* c_ptr = b.qs__op_c_split + base;

        float acc = 0.0f;
        size_t off = 0u;
        for (qs_u32 k = 0u; k < p.qs__op_k_partitions; ++k) {
            acc += c_ptr[off];
            off += stride;
        }
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[base] = static_cast<bfloat>(acc);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MATMUL_CORE_QKH_HPP
