// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wave-31B 0-ULP ping-pong x_smem Decode GEMV Core for quickgroup-nax-int8.
// - Designed for small-M decode (BM in 1..8) over unquantized pre-rotated BF16 activations
//   `x_in [M, K]` and swappable quantized weight loaders (`Int8B256`, `Hint4lG16`, `Hint4mG32`,
//   `Hint8Packed`, `Mxfp4Int8`).
// - Cooperatively stages ping-pong `threadgroup bfloat x_smem[2 * BM * FG]` (<= 8,192B SRAM),
//   runs 2-block lookahead (`b, b+1` prefetching `b+2, b+3`), accumulates with exact
//   `dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)` + `KFold::fold_gemv`, and reduces
//   across `LPR = FG / 16` lanes via `simd_shuffle_xor` (zero TG weight staging, zero atomics).
// - Uses `QS_METAL_MIN_ATTRS` (only `tgid`, `sgi`, `lane`) matching v1's exact register footprint.
// - Grid: (ceil(N / BN), 1, 1), TG: (32, NSG, 1), where `BN = NSG * (32 / (FG / 16))`
//   (`BN = 8` for `FG = 256`; `BN = 64` for `FG = 32`).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "nax_int8/nax_int8_pkg_e_common.qkh.hpp"

namespace qs_hooks {

template <int kXDt, int kMaxMVal>
struct H8GemvSmemXLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsSmemExt = true;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0 = bf16, 1 = f32
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else return ctx.qs__op_x_rot[ctx.col_idx];
    }
};
#define QS_DEF_H8_SMEMX_LOADER(NAME_, XDT_, MAXM_)                          \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR bool kIsSmemExt = true;                             \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8GemvSmemXLoaderImpl<XDT_, MAXM_>::apply(ctx);              \
    }                                                                       \
};
QS_DEF_H8_SMEMX_LOADER(H8GemvSmemXBf16Bm1Loader, 0, 1)
QS_DEF_H8_SMEMX_LOADER(H8GemvSmemXBf16Bm8Loader, 0, 8)
QS_DEF_H8_SMEMX_LOADER(H8GemvSmemXF32Bm1Loader, 1, 1)
QS_DEF_H8_SMEMX_LOADER(H8GemvSmemXF32Bm8Loader, 1, 8)
#undef QS_DEF_H8_SMEMX_LOADER

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_i8_ggemv_void_t {
    typedef void type;
};

template <typename B, typename = void>
struct qs_i8_ggemv_is_ext {
    QS_STATIC_CONSTEXPR bool value = false;
};

template <typename B>
struct qs_i8_ggemv_is_ext<B, typename qs_i8_ggemv_void_t<typename B::in_t>::type> {
    QS_STATIC_CONSTEXPR bool value = B::in_t::kIsSmemExt;
};

template <typename StoreT>
struct qs_i8_generic_gemv_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_i8_generic_gemv_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV Core.
/// Swappable slots:
/// - `Binding::weight_t`: provides `k_quantum == T::FG`, `load_gemv_16(b, n_safe, blk_idx, lk, N, K)`
///   returning `uint4` (16 decoded `int8_t` bytes), and `load_gemv_scale(b, n_safe, blk_idx, N, nb)`
///   returning `float`.
/// - `Binding::k_fold_t`: provides `fold_gemv(acc, d, ws)` (standard `fma(d, ws, acc)` or FTZ-safe
///   `Mxfp4Int8` E8M0 negative-sentinel fold).
/// - `Binding::store_t`: stores `bfloat(acc[m])` via `store_gemv_elem(b, m, n_row, N, acc_val)`.
struct NaxInt8GenericGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        if constexpr (qs_i8_ggemv_is_ext<Binding>::value) {
            constexpr qs_u32 elem_sz = (Binding::in_t::kXDtCode == 0) ? 2u : 4u;
            return ((2u * (qs_u32)Binding::in_t::kMaxM * 256u * elem_sz + 15u) & ~15u);
        } else {
            return ((2u * Binding::Tile::BM * Binding::Tile::FG * 2u + 15u) & ~15u);
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename OutT, int kMaxM, int B_BLK, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_smem_ext_bblk(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        uint tgid_x,
        uint sgi,
        uint lane,
        thread float (&acc)[kMaxM]
    ) {
        constexpr int NSG = 4;
        constexpr int LPR = B_BLK / 16;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = (kMaxM == 1) ? 1 : metal::min(int(tnx_fc_n8g_m), kMaxM);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const int nb = K / B_BLK;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_row = int(tgid_x) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = metal::min(n_row, N - 1);
        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * size_t(K);
        const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        threadgroup XT* x_smem = reinterpret_cast<threadgroup XT*>(smem);

        auto load_slot = [&](int slot, int blk_idx) __attribute__((always_inline)) {
            const size_t blk_off = size_t(blk_idx) * size_t(B_BLK);
            threadgroup XT* dst_base = x_smem + size_t(slot) * size_t(M * B_BLK);
            for (int m_l = int(sgi); m_l < M; m_l += NSG) {
                const device XT* src = x_rot + size_t(m_l) * size_t(K) + blk_off;
                threadgroup XT* dst = dst_base + size_t(m_l) * size_t(B_BLK);
                if constexpr (B_BLK == 256) {
                    if constexpr (sizeof(XT) == 2) {
                        *reinterpret_cast<threadgroup uint4*>(dst + int(lane) * 8) =
                            *reinterpret_cast<const device uint4*>(src + int(lane) * 8);
                    } else {
                        const device uint4* s4 = reinterpret_cast<const device uint4*>(src) + lane * 2u;
                        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst) + lane * 2u;
                        d4[0] = s4[0]; d4[1] = s4[1];
                    }
                } else if constexpr (B_BLK == 128) {
                    if constexpr (sizeof(XT) == 2) {
                        *reinterpret_cast<threadgroup uint2*>(dst + int(lane) * 4) =
                            *reinterpret_cast<const device uint2*>(src + int(lane) * 4);
                    } else {
                        *reinterpret_cast<threadgroup uint4*>(dst + int(lane) * 4) =
                            *reinterpret_cast<const device uint4*>(src + int(lane) * 4);
                    }
                } else {
                    if constexpr (sizeof(XT) == 2) {
                        *reinterpret_cast<threadgroup uint*>(dst + int(lane) * 2) =
                            *reinterpret_cast<const device uint*>(src + int(lane) * 2);
                    } else {
                        *reinterpret_cast<threadgroup uint2*>(dst + int(lane) * 2) =
                            *reinterpret_cast<const device uint2*>(src + int(lane) * 2);
                    }
                }
            }
        };

        auto accum_slot = [&](const threadgroup XT* x_slot, uint4 w4, float ws) __attribute__((always_inline)) {
            const float4 w0 = float4(as_type<char4>(w4.x));
            const float4 w1 = float4(as_type<char4>(w4.y));
            const float4 w2 = float4(as_type<char4>(w4.z));
            const float4 w3 = float4(as_type<char4>(w4.w));
            for (int m = 0; m < M; ++m) {
                const threadgroup XT* ptr = x_slot + size_t(m) * size_t(B_BLK) + size_t(lk) * 16u;
                float4 x0_f, x1_f, x2_f, x3_f;
                if constexpr (sizeof(XT) == 2) {
                    const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(ptr);
                    const uint4 u0 = xu[0], u1 = xu[1];
                    x0_f = float4(as_type<metal::vec<XT, 4>>(u0.xy));
                    x1_f = float4(as_type<metal::vec<XT, 4>>(u0.zw));
                    x2_f = float4(as_type<metal::vec<XT, 4>>(u1.xy));
                    x3_f = float4(as_type<metal::vec<XT, 4>>(u1.zw));
                } else {
                    const threadgroup metal::vec<XT, 4>* xp = reinterpret_cast<const threadgroup metal::vec<XT, 4>*>(ptr);
                    x0_f = float4(xp[0]); x1_f = float4(xp[1]); x2_f = float4(xp[2]); x3_f = float4(xp[3]);
                }
                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                acc[m] = is_row ? (acc[m] + d) : metal::fma(d, ws, acc[m]);
            }
        };

        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        if (nb > 0) {
            uint4 w4_c0 = *reinterpret_cast<const device uint4*>(w_row + lk * 16);
            float ws_c0 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe)]);
            uint4 w4_c1 = uint4(0u);
            float ws_c1 = 0.0f;
            if (1 < nb) {
                w4_c1 = *reinterpret_cast<const device uint4*>(w_row + B_BLK + lk * 16);
                if (!is_row) ws_c1 = float(b.qs__op_ws[size_t(N) + size_t(n_safe)]);
            }
            load_slot(0, 0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int blk = 0; blk < nb; blk += 2) {
                uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                float ws_n0 = 0.0f, ws_n1 = 0.0f;
                if (blk + 2 < nb) {
                    w4_n0 = *reinterpret_cast<const device uint4*>(w_row + (blk + 2) * B_BLK + lk * 16);
                    if (!is_row) ws_n0 = float(b.qs__op_ws[size_t(blk + 2) * size_t(N) + size_t(n_safe)]);
                }
                if (blk + 3 < nb) {
                    w4_n1 = *reinterpret_cast<const device uint4*>(w_row + (blk + 3) * B_BLK + lk * 16);
                    if (!is_row) ws_n1 = float(b.qs__op_ws[size_t(blk + 3) * size_t(N) + size_t(n_safe)]);
                }
                if (blk + 1 < nb) load_slot(1, blk + 1);
                accum_slot(x_smem, w4_c0, ws_c0);
                if (blk + 1 < nb) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (blk + 2 < nb) load_slot(0, blk + 2);
                    accum_slot(x_smem + size_t(M * B_BLK), w4_c1, ws_c1);
                    if (blk + 2 < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                w4_c0 = w4_n0; w4_c1 = w4_n1;
                ws_c0 = ws_n0; ws_c1 = ws_n1;
            }
        }
        for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                acc[m] += metal::simd_shuffle_xor(acc[m], off);
            }
        }
        if (lk == 0 && live_n) {
            const float ws_row = is_row ? float(b.qs__op_ws[n_row]) : 1.0f;
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            for (int m = 0; m < M; ++m) {
                y[size_t(m) * size_t(N) + size_t(n_row)] = OutT(is_row ? (acc[m] * ws_row) : acc[m]);
            }
        }
    }
    template <qs_u32 BM, qs_u32 FG, qs_u32 NSG>
    static QS_DEVICE QS_FORCEINLINE void load_x_smem(
        const device bfloat* x_rot,
        threadgroup bfloat* x_smem,
        int slot,
        int blk_idx,
        int M,
        int K,
        qs_u32 sgi,
        qs_u32 lane
    ) {
        const size_t blk_off = (size_t)blk_idx * (size_t)FG;
        threadgroup bfloat* dst_base = x_smem + (size_t)slot * (size_t)(BM * FG);
        for (int m_l = (int)sgi; m_l < (int)BM; m_l += (int)NSG) {
            const int m_safe = (m_l < M) ? m_l : (M - 1);
            const device bfloat* src = x_rot + (size_t)m_safe * (size_t)K + blk_off;
            threadgroup bfloat* dst = dst_base + (size_t)m_l * (size_t)FG;
            if constexpr (FG == 256u) {
                *reinterpret_cast<threadgroup uint4*>(dst + (int)lane * 8) =
                    *reinterpret_cast<const device uint4*>(src + (int)lane * 8);
            } else if constexpr (FG == 128u) {
                *reinterpret_cast<threadgroup uint2*>(dst + (int)lane * 4) =
                    *reinterpret_cast<const device uint2*>(src + (int)lane * 4);
            } else if constexpr (FG == 64u) {
                *reinterpret_cast<threadgroup uint*>(dst + (int)lane * 2) =
                    *reinterpret_cast<const device uint*>(src + (int)lane * 2);
            } else {
                // FG == 32u: 32 bfloat elements = 64 bytes -> 1 element per lane
                dst[lane] = src[lane];
            }
        }
    }

    template <qs_u32 BM, qs_u32 FG, typename KFold>
    static QS_DEVICE QS_FORCEINLINE void accum_block(
        thread float (&acc)[BM],
        const threadgroup bfloat* x_slot,
        uint4 w4,
        float ws,
        int lk
    ) {
        const float4 w0 = float4(as_type<char4>(w4.x));
        const float4 w1 = float4(as_type<char4>(w4.y));
        const float4 w2 = float4(as_type<char4>(w4.z));
        const float4 w3 = float4(as_type<char4>(w4.w));
#pragma clang loop unroll(full)
        for (int m = 0; m < (int)BM; ++m) {
            const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(
                x_slot + (size_t)m * (size_t)FG + (size_t)lk * 16u
            );
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            const float4 x0_f = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const float4 x1_f = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            const float4 x2_f = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const float4 x3_f = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
            const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                            metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
            acc[m] = KFold::fold_gemv(acc[m], d, ws);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        if constexpr (qs_i8_ggemv_is_ext<Binding>::value) {
            typedef typename Binding::store_t::OutT OutT;
            constexpr int kXDt = Binding::in_t::kXDtCode;
            constexpr int kMaxM = Binding::in_t::kMaxM;
            float acc[kMaxM];
            const uint tgid_x = uint(QS_BLOCK_IDX_X());
            const uint sgi = uint(QS_HW_WARP_ID());
            const uint lane = uint(QS_HW_LANE_ID());
            if constexpr (kXDt == 0) {
                if (tnx_fc_n8g_bblk == 64u) {
                    run_smem_ext_bblk<bfloat, OutT, kMaxM, 64>(b, smem, tgid_x, sgi, lane, acc);
                } else if (tnx_fc_n8g_bblk == 128u) {
                    run_smem_ext_bblk<bfloat, OutT, kMaxM, 128>(b, smem, tgid_x, sgi, lane, acc);
                } else {
                    run_smem_ext_bblk<bfloat, OutT, kMaxM, 256>(b, smem, tgid_x, sgi, lane, acc);
                }
            } else {
                if (tnx_fc_n8g_bblk == 64u) {
                    run_smem_ext_bblk<float, OutT, kMaxM, 64>(b, smem, tgid_x, sgi, lane, acc);
                } else if (tnx_fc_n8g_bblk == 128u) {
                    run_smem_ext_bblk<float, OutT, kMaxM, 128>(b, smem, tgid_x, sgi, lane, acc);
                } else {
                    run_smem_ext_bblk<float, OutT, kMaxM, 256>(b, smem, tgid_x, sgi, lane, acc);
                }
            }
            (void)p;
            return;
        } else {
        typedef typename Binding::Tile T;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_i8_generic_gemv_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 LPR = FG / 16u;
        constexpr qs_u32 ROWS_SG = 32u / LPR;
        constexpr qs_u32 BN = NSG * ROWS_SG;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;

        QS_STATIC_ASSERT(NSG == 4u, "NaxInt8GenericGemvCore requires NSG == 4");
        QS_STATIC_ASSERT(BM >= 1u && BM <= 8u, "NaxInt8GenericGemvCore requires BM in 1..8");
        QS_STATIC_ASSERT(FG == 32u || FG == 64u || FG == 128u || FG == 256u,
                         "NaxInt8GenericGemvCore requires FG in {32, 64, 128, 256}");
        QS_STATIC_ASSERT(WeightLoader::k_quantum == FG,
                         "NaxInt8GenericGemvCore requires WeightLoader::k_quantum == FG");
        QS_STATIC_ASSERT(T::BN == BN,
                         "NaxInt8GenericGemvCore requires Tile::BN == NSG * (32 / (FG / 16))");
        QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u,
                         "NaxInt8GenericGemvCore static threadgroup memory must not exceed 16384 bytes");

        const int M = (int)p.qs__op_m_dim;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;
        if ((K % (int)FG) != 0) return;

        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const int row_in_sg = (int)(lane / LPR);
        const int lk = (int)(lane & (LPR - 1u));
        const int n_tg = (int)QS_BLOCK_IDX_X() * (int)BN;
        const int n_row = n_tg + (int)sgi * (int)ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = live_n ? n_row : (N - 1);
        const int nb = (int)((qs_u32)K / FG);
        const device bfloat* x_rot = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        threadgroup bfloat* x_smem = reinterpret_cast<threadgroup bfloat*>(smem);

        float acc[BM];
#pragma clang loop unroll(full)
        for (qs_u32 m = 0u; m < BM; ++m) acc[m] = 0.0f;

        if (nb > 0) {
            uint4 w4_c0 = WeightLoader::load_gemv_16(b, n_safe, 0, lk, N, K);
            float ws_c0 = WeightLoader::load_gemv_scale(b, n_safe, 0, N, nb);
            uint4 w4_c1 = uint4(0u);
            float ws_c1 = 0.0f;
            if (1 < nb) {
                w4_c1 = WeightLoader::load_gemv_16(b, n_safe, 1, lk, N, K);
                ws_c1 = WeightLoader::load_gemv_scale(b, n_safe, 1, N, nb);
            }

            load_x_smem<BM, FG, NSG>(x_rot, x_smem, 0, 0, M, K, sgi, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int blk = 0; blk < nb; blk += 2) {
                uint4 w4_n0 = uint4(0u);
                uint4 w4_n1 = uint4(0u);
                float ws_n0 = 0.0f;
                float ws_n1 = 0.0f;
                if (blk + 2 < nb) {
                    w4_n0 = WeightLoader::load_gemv_16(b, n_safe, blk + 2, lk, N, K);
                    ws_n0 = WeightLoader::load_gemv_scale(b, n_safe, blk + 2, N, nb);
                }
                if (blk + 3 < nb) {
                    w4_n1 = WeightLoader::load_gemv_16(b, n_safe, blk + 3, lk, N, K);
                    ws_n1 = WeightLoader::load_gemv_scale(b, n_safe, blk + 3, N, nb);
                }
                if (blk + 1 < nb) {
                    load_x_smem<BM, FG, NSG>(x_rot, x_smem, 1, blk + 1, M, K, sgi, lane);
                }

                accum_block<BM, FG, KFold>(acc, x_smem, w4_c0, ws_c0, lk);

                if (blk + 1 < nb) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (blk + 2 < nb) {
                        load_x_smem<BM, FG, NSG>(x_rot, x_smem, 0, blk + 2, M, K, sgi, lane);
                    }
                    accum_block<BM, FG, KFold>(acc, x_smem + (size_t)(BM * FG), w4_c1, ws_c1, lk);
                    if (blk + 2 < nb) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                w4_c0 = w4_n0;
                w4_c1 = w4_n1;
                ws_c0 = ws_n0;
                ws_c1 = ws_n1;
            }
        }

#pragma clang loop unroll(full)
        for (qs_u32 m = 0u; m < BM; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
                acc[m] += metal::simd_shuffle_xor(acc[m], off);
            }
        }

        if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
            for (int m = 0; m < (int)BM; ++m) {
                if (m < M) {
                    Store::store_gemv_elem(b, m, n_row, N, acc[m]);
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

} // namespace qs_cores
