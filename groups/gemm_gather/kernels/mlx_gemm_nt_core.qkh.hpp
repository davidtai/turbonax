// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2025 Apple Inc.
// From MLX v0.32.3 mlx/backend/metal/kernels/steel/gemm/gemm_nax.h and
// mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h (MIT License, see
// LICENSE-MIT and NOTICE). Changes: specialized for NT without batch/C with separate TA/TB load
// casts, optional BK-blocked K accumulation (`KBLK`), and post-loop `out_round_mode` rounding
// widened to f32, decomposed into a TurboNAX v2 KGDAG core (`groups/gemm_gather/`).

#ifndef QS_MLX_GEMM_NT_CORE_QKH_HPP
#define QS_MLX_GEMM_NT_CORE_QKH_HPP

#include "gemm_gather/gemm_gather_nax_common.qkh.hpp"

namespace qs_hooks {

template <typename TA_T, typename TB_T, typename MMA_T, bool KBLK_V>
struct MlxGemmNtLoaderImpl {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef TA_T TaType;
    typedef TB_T TbType;
    typedef MMA_T MmaType;
#endif
    QS_STATIC_CONSTEXPR bool kBlocked = KBLK_V;
};

#define QS_DEFINE_MLX_GEMM_LOADER(NAME, TA_M, TB_M, MMA_M, BLK_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef MlxGemmNtLoaderImpl<TA_M, TB_M, MMA_M, BLK_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_a[0]) + float(ctx.qs__op_b[0]); \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_MG_BF16 bfloat
#define QS_MG_F16  half
#define QS_MG_F32  float
#else
#define QS_MG_BF16 qs_bf16
#define QS_MG_F16  qs_f16
#define QS_MG_F32  float
#endif

// Same-dtype operand pairs
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16Bf16MmaBf16SingleLoader, QS_MG_BF16, QS_MG_BF16, QS_MG_BF16, false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16Bf16MmaBf16BlkLoader,    QS_MG_BF16, QS_MG_BF16, QS_MG_BF16, true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16Bf16MmaF32SingleLoader,  QS_MG_BF16, QS_MG_BF16, QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16Bf16MmaF32BlkLoader,     QS_MG_BF16, QS_MG_BF16, QS_MG_F32,  true)

QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F16MmaF16SingleLoader,    QS_MG_F16,  QS_MG_F16,  QS_MG_F16,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F16MmaF16BlkLoader,       QS_MG_F16,  QS_MG_F16,  QS_MG_F16,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F16MmaF32SingleLoader,    QS_MG_F16,  QS_MG_F16,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F16MmaF32BlkLoader,       QS_MG_F16,  QS_MG_F16,  QS_MG_F32,  true)

QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32F32MmaF32SingleLoader,    QS_MG_F32,  QS_MG_F32,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32F32MmaF32BlkLoader,       QS_MG_F32,  QS_MG_F32,  QS_MG_F32,  true)

// Mixed-dtype operand pairs
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F32MmaF32SingleLoader,   QS_MG_BF16, QS_MG_F32,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F32MmaF32BlkLoader,      QS_MG_BF16, QS_MG_F32,  QS_MG_F32,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32Bf16MmaF32SingleLoader,   QS_MG_F32,  QS_MG_BF16, QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32Bf16MmaF32BlkLoader,      QS_MG_F32,  QS_MG_BF16, QS_MG_F32,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F32MmaBf16SingleLoader,  QS_MG_BF16, QS_MG_F32,  QS_MG_BF16, false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F32MmaBf16BlkLoader,     QS_MG_BF16, QS_MG_F32,  QS_MG_BF16, true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32Bf16MmaBf16SingleLoader,  QS_MG_F32,  QS_MG_BF16, QS_MG_BF16, false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32Bf16MmaBf16BlkLoader,     QS_MG_F32,  QS_MG_BF16, QS_MG_BF16, true)

QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F32MmaF32SingleLoader,    QS_MG_F16,  QS_MG_F32,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16F32MmaF32BlkLoader,       QS_MG_F16,  QS_MG_F32,  QS_MG_F32,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32F16MmaF32SingleLoader,    QS_MG_F32,  QS_MG_F16,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF32F16MmaF32BlkLoader,       QS_MG_F32,  QS_MG_F16,  QS_MG_F32,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F16MmaF32SingleLoader,   QS_MG_BF16, QS_MG_F16,  QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmBf16F16MmaF32BlkLoader,      QS_MG_BF16, QS_MG_F16,  QS_MG_F32,  true)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16Bf16MmaF32SingleLoader,   QS_MG_F16,  QS_MG_BF16, QS_MG_F32,  false)
QS_DEFINE_MLX_GEMM_LOADER(MlxGemmF16Bf16MmaF32BlkLoader,      QS_MG_F16,  QS_MG_BF16, QS_MG_F32,  true)

#undef QS_MG_BF16
#undef QS_MG_F16
#undef QS_MG_F32
#undef QS_DEFINE_MLX_GEMM_LOADER

struct MlxGemmNtF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <short TM, short TN, short I>
    struct RoundFragsRec {
        typedef ::qs_hooks::GemmGatherNaxTile<float, TM, TN> DTile;
        static QS_DEVICE QS_FORCEINLINE void run_bf16(thread DTile& Dtile) {
            if constexpr (I < DTile::kNumFrags) {
                Dtile.data[I][0] = float(static_cast<bfloat>(Dtile.data[I][0]));
                Dtile.data[I][1] = float(static_cast<bfloat>(Dtile.data[I][1]));
                Dtile.data[I][2] = float(static_cast<bfloat>(Dtile.data[I][2]));
                Dtile.data[I][3] = float(static_cast<bfloat>(Dtile.data[I][3]));
                Dtile.data[I][4] = float(static_cast<bfloat>(Dtile.data[I][4]));
                Dtile.data[I][5] = float(static_cast<bfloat>(Dtile.data[I][5]));
                Dtile.data[I][6] = float(static_cast<bfloat>(Dtile.data[I][6]));
                Dtile.data[I][7] = float(static_cast<bfloat>(Dtile.data[I][7]));
                RoundFragsRec<TM, TN, I + 1>::run_bf16(Dtile);
            }
        }
        static QS_DEVICE QS_FORCEINLINE void run_f16(thread DTile& Dtile) {
            if constexpr (I < DTile::kNumFrags) {
                Dtile.data[I][0] = float(static_cast<half>(Dtile.data[I][0]));
                Dtile.data[I][1] = float(static_cast<half>(Dtile.data[I][1]));
                Dtile.data[I][2] = float(static_cast<half>(Dtile.data[I][2]));
                Dtile.data[I][3] = float(static_cast<half>(Dtile.data[I][3]));
                Dtile.data[I][4] = float(static_cast<half>(Dtile.data[I][4]));
                Dtile.data[I][5] = float(static_cast<half>(Dtile.data[I][5]));
                Dtile.data[I][6] = float(static_cast<half>(Dtile.data[I][6]));
                Dtile.data[I][7] = float(static_cast<half>(Dtile.data[I][7]));
                RoundFragsRec<TM, TN, I + 1>::run_f16(Dtile);
            }
        }
    };

    template <short TM, short TN>
    static QS_DEVICE QS_FORCEINLINE void round_and_store(
        thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& Dtile,
        device float* D,
        int ldd,
        bool aligned_m,
        bool aligned_n,
        short sgp_sm,
        short sgp_sn,
        uint out_round_mode
    ) {
        if (out_round_mode == 1u) {
            RoundFragsRec<TM, TN, 0>::run_bf16(Dtile);
        } else if (out_round_mode == 2u) {
            RoundFragsRec<TM, TN, 0>::run_f16(Dtile);
        }
        if (aligned_m && aligned_n) {
            Dtile.store_dev(D, ldd);
        } else {
            Dtile.store_dev_safe(D, ldd, short2(sgp_sn, sgp_sm));
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable MLX-exact NAX NT GEMM core (`BM=64, BN=128, BK=256, WM=2, WN=4, SWZ=1`, 0 B SMEM).
/// Computes `y[M, N] (f32) = a[M, K] (TA) @ b[N, K]^T (TB)` with MMA dtype `T`, optional BK-block
/// accumulation (`KBLK`), and post-loop rounding to `out_round_mode` (`0=f32, 1=bf16, 2=f16`) widened to f32.
struct MlxGemmNtCore {
    QS_STATIC_CONSTEXPR qs_u32 kBM = 64u;
    QS_STATIC_CONSTEXPR qs_u32 kBN = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kBK = 256u;
    QS_STATIC_CONSTEXPR qs_u32 kWM = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kWN = 4u;
    QS_STATIC_CONSTEXPR qs_u32 kSWZ = 1u;

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename DTile, short I>
    struct AddTilesRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread DTile& dst, const thread DTile& src) {
            if constexpr (I < DTile::kNumFrags) {
                dst.data[I] += src.data[I];
                AddTilesRec<DTile, I + 1>::run(dst, src);
            }
        }
    };

    template <
        typename T,
        typename TA,
        typename TB,
        short SM,
        short SN,
        short SK,
        short BK,
        bool kAlignedM,
        bool kAlignedN,
        bool kAlignedK,
        bool kBlocked>
    static QS_DEVICE QS_FORCEINLINE ::qs_hooks::GemmGatherNaxTile<float, SM / 16, SN / 16>
    gemm_loop(
        const device TA* A,
        const device TB* B,
        int lda,
        int ldb,
        int K,
        int gemm_k_iterations_aligned,
        const short sgp_sm,
        const short sgp_sn
    ) {
        constexpr short TM = SM / 16;
        constexpr short TN = SN / 16;
        constexpr short TK = SK / 16;

        ::qs_hooks::GemmGatherNaxTile<float, TM, TN> Dtile;
        Dtile.clear();
        ::qs_hooks::GemmGatherNaxTile<float, TM, TN> Ctile;

        const bool has_output = (sgp_sm > 0 && sgp_sn > 0);

        #pragma clang loop unroll(disable)
        for (int kk0 = 0; kk0 < gemm_k_iterations_aligned; kk0++) {
            metal::threadgroup_barrier(metal::mem_flags::mem_none);
            if constexpr (!kAlignedM || !kAlignedN) {
                if (!has_output) continue;
            }
            if constexpr (kBlocked) {
                Ctile.clear();
            }

            #pragma clang loop unroll(disable)
            for (int kk1 = 0; kk1 < BK; kk1 += SK) {
                ::qs_hooks::GemmGatherNaxTile<T, TM, TK> Atile;
                ::qs_hooks::GemmGatherNaxTile<T, TN, TK> Btile;

                if constexpr (kAlignedM) {
                    Atile.load_dev(A + kk1, lda);
                } else {
                    Atile.load_dev_safe(A + kk1, lda, short2(SK, sgp_sm));
                }

                if constexpr (kAlignedN) {
                    Btile.load_dev(B + kk1, ldb);
                } else {
                    Btile.load_dev_safe(B + kk1, ldb, short2(SK, sgp_sn));
                }

                if constexpr (kBlocked) {
                    ::qs_hooks::GemmGatherNaxOps::tile_matmad(
                        Ctile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{}
                    );
                } else {
                    ::qs_hooks::GemmGatherNaxOps::tile_matmad(
                        Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{}
                    );
                }
            }
            if constexpr (kBlocked) {
                AddTilesRec<::qs_hooks::GemmGatherNaxTile<float, TM, TN>, 0>::run(Dtile, Ctile);
            }

            A += BK;
            B += BK;
        }

        if constexpr (!kAlignedK) {
            metal::simdgroup_barrier(metal::mem_flags::mem_none);
            if constexpr (!kAlignedM || !kAlignedN) {
                if (!has_output) return Dtile;
            }

            const short rem_bk = short(K - gemm_k_iterations_aligned * BK);

            #pragma clang loop unroll(disable)
            for (int kk1 = 0; kk1 < int(rem_bk); kk1 += SK) {
                ::qs_hooks::GemmGatherNaxTile<T, TM, TK> Atile;
                ::qs_hooks::GemmGatherNaxTile<T, TN, TK> Btile;
                const short psk = metal::max(short(0), short(rem_bk - kk1));

                Atile.load_dev_safe(A + kk1, lda, short2(psk, sgp_sm));
                Btile.load_dev_safe(B + kk1, ldb, short2(psk, sgp_sn));

                ::qs_hooks::GemmGatherNaxOps::tile_matmad(
                    Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{}
                );
            }
        }

        return Dtile;
    }

    template <
        typename T,
        typename TA,
        typename TB,
        short SM,
        short SN,
        short SK,
        short BK,
        bool kAlignedM,
        bool kAlignedN,
        bool kAlignedK,
        bool kBlocked>
    static QS_DEVICE QS_FORCEINLINE void run_aligned(
        const device TA* A,
        const device TB* B,
        device float* D,
        int lda,
        int ldb,
        int ldd,
        int K,
        int gemm_k_iterations_aligned,
        short sgp_sm,
        short sgp_sn,
        uint out_round_mode
    ) {
        auto Dtile = gemm_loop<T, TA, TB, SM, SN, SK, BK, kAlignedM, kAlignedN, kAlignedK, kBlocked>(
            A, B, lda, ldb, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn
        );
        if ((kAlignedM || sgp_sm > 0) && (kAlignedN || sgp_sn > 0)) {
            ::qs_hooks::MlxGemmNtF32Store::round_and_store(
                Dtile, D, ldd, kAlignedM, kAlignedN, sgp_sm, sgp_sn, out_round_mode
            );
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Loader::TaType TA;
        typedef typename Loader::TbType TB;
        typedef typename Loader::MmaType T;
        constexpr bool kBlocked = Loader::kBlocked;

        constexpr int BM = int(kBM);
        constexpr int BN = int(kBN);
        constexpr int BK = int(kBK);
        constexpr int WM = int(kWM);
        constexpr int WN = int(kWN);
        constexpr int SWZ = int(kSWZ);
        constexpr short SM = short(BM / WM);
        constexpr short SN = short(BN / WN);
        constexpr short SK = 32;

        const int M = int(p.qs__op_m_rows);
        const int N = int(p.qs__op_n_cols);
        const int K = int(p.qs__op_k_dim);
        const uint out_round_mode = p.qs__op_out_round_mode;
        const int lda = K;
        const int ldb = K;
        const int ldd = N;
        const int tiles_n = (N + BN - 1) / BN;
        const int tiles_m = (M + BM - 1) / BM;
        const int gemm_k_iterations_aligned = K / BK;
        const bool align_K = (K % BK) == 0;

        const uint tid_x_raw = uint(QS_BLOCK_IDX_X());
        const uint tid_y_raw = uint(QS_BLOCK_IDX_Y());
        const uint simd_group_id = uint(QS_HW_WARP_ID());

        const int tid_y = int((tid_y_raw << SWZ) + (tid_x_raw & ((1u << SWZ) - 1u)));
        const int tid_x = int(tid_x_raw >> SWZ);
        if (tiles_n <= tid_x || tiles_m <= tid_y) return;

        const device TA* A = reinterpret_cast<const device TA*>(b.qs__op_a);
        const device TB* B = reinterpret_cast<const device TB*>(b.qs__op_b);
        device float* D = b.qs__op_y;

        metal::threadgroup_barrier(metal::mem_flags::mem_none);

        const int c_row = tid_y * BM;
        const int c_col = tid_x * BN;
        A += size_t(c_row) * size_t(lda);
        B += size_t(c_col) * size_t(ldb);
        D += size_t(c_row) * size_t(ldd) + size_t(c_col);

        const short tm = short(SM * int(simd_group_id / uint(WN)));
        const short tn = short(SN * int(simd_group_id % uint(WN)));
        const short sgp_sm = short(metal::min(int(SM), M - (c_row + int(tm))));
        const short sgp_sn = short(metal::min(int(SN), N - (c_col + int(tn))));
        const bool aligned_m = (sgp_sm == SM);
        const bool aligned_n = (sgp_sn == SN);

        A += size_t(tm) * size_t(lda);
        B += size_t(tn) * size_t(ldb);
        D += size_t(tm) * size_t(ldd) + size_t(tn);

        if (align_K) {
            if (aligned_m) {
                if (aligned_n) {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, true, true, true, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                } else {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, true, false, true, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                }
            } else {
                if (aligned_n) {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, false, true, true, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                } else {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, false, false, true, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                }
            }
        } else {
            if (aligned_m) {
                if (aligned_n) {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, true, true, false, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                } else {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, true, false, false, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                }
            } else {
                if (aligned_n) {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, false, true, false, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                } else {
                    run_aligned<T, TA, TB, SM, SN, SK, BK, false, false, false, kBlocked>(A, B, D, lda, ldb, ldd, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn, out_round_mode);
                }
            }
        }
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MLX_GEMM_NT_CORE_QKH_HPP
