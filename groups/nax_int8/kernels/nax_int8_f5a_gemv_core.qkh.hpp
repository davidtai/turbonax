// SPDX-License-Identifier: Apache-2.0
// Single-owner F5a/F5b HINT8 Decode GEMV Core (`Hint8F5aGemvCore`) for `groups/nax_int8/`.
//
// Isolated from served `nax_int8_gemv_core.qkh.hpp` and `nax_int8_generic_gemv_core.qkh.hpp`
// so all served GEMV / Generic GEMV shaders remain byte-for-byte AIR-identical to `main` and
// declare zero new function constants.
//
// Single-body block-GEMV primitives (`accum_w4_block`, `reduce_lpr`, `store_rows`,
// `compute_rpt1_accum`, `compute_rpt2_accum`) shared across:
//   1. F5a STEP 2 (`GEMV_RPT=2`, `GEMV_PAIR=1`, plain, `{bf16,f32} x {bf16,f32}`)
//   2. F5a STEP 5 Multi3 (`x0`/`x1`/`x2` split by `n0`/`n01`, `bf16 -> bf16`)
//   3. F5a `GEMV_SMEM_X` (ping-pong `threadgroup bfloat` staging, `bf16 -> f32`, `BM=1, BM<=8`)
//   4. F5a STEP 3 `Hint8FusedRotGemvCore` (via `H8SmemF32ActSrc`)
//   5. F5a STEP 11 `Hint8SwigluRotGemvCore` (via `H8SmemBf16ActSrc`)
//   6. F5b STEP 6 `Hint8BlockArgmaxCore` (calls `compute_rpt{1,2}_accum`)

#ifndef QS_NAX_INT8_F5A_GEMV_CORE_QKH_HPP
#define QS_NAX_INT8_F5A_GEMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "nax_int8/nax_int8_f5a_common.qkh.hpp"

namespace qs_hooks {

template <int kXDt, int kMaxMVal, bool kMulti3Val, bool kSmemXVal>
struct H8F5aGemvLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0 = bf16, 1 = f32
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    QS_STATIC_CONSTEXPR bool kMulti3 = kMulti3Val;
    QS_STATIC_CONSTEXPR bool kSmemX = kSmemXVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kMulti3Val) {
            if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x0[ctx.col_idx]);
            else return ctx.qs__op_x0[ctx.col_idx];
        } else {
            if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
            else return ctx.qs__op_x_rot[ctx.col_idx];
        }
    }
};

#define QS_DEF_H8_F5A_GEMV_LOADER(NAME_, XDT_, MAXM_, M3_, SX_)             \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    QS_STATIC_CONSTEXPR bool kMulti3 = M3_;                                 \
    QS_STATIC_CONSTEXPR bool kSmemX = SX_;                                  \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8F5aGemvLoaderImpl<XDT_, MAXM_, M3_, SX_>::apply(ctx);      \
    }                                                                       \
};
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvExtBf16Bm1Loader, 0, 1, false, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvExtBf16Bm16Loader, 0, 16, false, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvExtF32Bm1Loader, 1, 1, false, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvExtF32Bm16Loader, 1, 16, false, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvM3Bf16Bm1Loader, 0, 1, true, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvM3Bf16Bm16Loader, 0, 16, true, false)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvSmemXBf16Bm1Loader, 0, 1, false, true)
QS_DEF_H8_F5A_GEMV_LOADER(H8GemvSmemXBf16Bm8Loader, 0, 8, false, true)
#undef QS_DEF_H8_F5A_GEMV_LOADER

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Device-memory activation source (`bfloat` or `float`) for STEP 2 / Multi3 / F5b STEP 6.
template <typename XT>
struct H8DeviceActSrc {
    const device XT* base;
    int row_stride;
    int col_off;

    QS_DEVICE QS_FORCEINLINE void load16(
        int m,
        thread float4& x0,
        thread float4& x1,
        thread float4& x2,
        thread float4& x3
    ) const {
        tnx_h8_load_x16<XT>(base + size_t(m) * size_t(row_stride) + size_t(col_off), x0, x1, x2, x3);
    }
};

/// Threadgroup `float` activation source for STEP 3 (`Hint8FusedRotGemvCore`).
struct H8SmemF32ActSrc {
    const threadgroup float* base;
    int row_stride;
    int col_off;

    QS_DEVICE QS_FORCEINLINE void load16(
        int m,
        thread float4& x0,
        thread float4& x1,
        thread float4& x2,
        thread float4& x3
    ) const {
        const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(
            base + size_t(m) * size_t(row_stride) + size_t(col_off)
        );
        x0 = xp[0];
        x1 = xp[1];
        x2 = xp[2];
        x3 = xp[3];
    }
};

/// Threadgroup `bfloat` activation source for `GEMV_SMEM_X` and STEP 11 (`Hint8SwigluRotGemvCore`).
struct H8SmemBf16ActSrc {
    const threadgroup bfloat* base;
    int row_stride;
    int col_off;

    QS_DEVICE QS_FORCEINLINE void load16(
        int m,
        thread float4& x0,
        thread float4& x1,
        thread float4& x2,
        thread float4& x3
    ) const {
        const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(
            base + size_t(m) * size_t(row_stride) + size_t(col_off)
        );
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }
};
#endif

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int kCode> struct qs_f5a_xt { typedef bfloat type; };
template <> struct qs_f5a_xt<1> { typedef float type; };
#endif

struct Hint8F5aGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        if constexpr (Binding::in_t::kSmemX) {
            return ((2u * (qs_u32)Binding::in_t::kMaxM * 256u * 2u + 15u) & ~15u);
        } else {
            return 0u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single-owner 16-element int8 block dot + row/block scale fold shared by STEP 2, Multi3,
    /// `GEMV_SMEM_X`, STEP 3 (`Hint8FusedRotGemvCore`), STEP 11 (`Hint8SwigluRotGemvCore`), and STEP 6.
    template <typename ActSrc, typename AccBank>
    static QS_DEVICE QS_FORCEINLINE void accum_w4_block(
        thread AccBank& acc,
        const thread ActSrc& act,
        uint4 w4,
        float ws,
        bool is_row,
        int M
    ) {
        const float4 w0 = float4(as_type<char4>(w4.x));
        const float4 w1 = float4(as_type<char4>(w4.y));
        const float4 w2 = float4(as_type<char4>(w4.z));
        const float4 w3 = float4(as_type<char4>(w4.w));
        acc.for_each(M, [&](int m, thread float* a) __attribute__((always_inline)) {
            float4 x0, x1, x2, x3;
            act.load16(m, x0, x1, x2, x3);
            const float d = metal::dot(x0, w0) + metal::dot(x1, w1) +
                            metal::dot(x2, w2) + metal::dot(x3, w3);
            *a = is_row ? (*a + d) : metal::fma(d, ws, *a);
        });
    }

    /// Single-owner LPR butterfly reduction across lanes (`LPR in {4, 8, 16}`).
    template <int LPR, typename AccBank>
    static QS_DEVICE QS_FORCEINLINE void reduce_lpr(thread AccBank& acc, int M) {
        acc.for_each(M, [&](int, thread float* a) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                *a += metal::simd_shuffle_xor(*a, off);
            }
        });
    }

    /// Single-owner row/block final scale + output store shared by STEP 2, Multi3, SMEM_X, S3, S11.
    template <typename OutT, typename AccBank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rows(
        QS_CONST_REF(Bindings) b,
        thread AccBank& acc,
        int M,
        int n_row,
        int N,
        bool is_row
    ) {
        const float ws_r = is_row ? float(b.qs__op_ws[n_row]) : 1.0f;
        device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
        acc.for_each(M, [&](int m, thread float* a) __attribute__((always_inline)) {
            y[size_t(m) * size_t(N) + size_t(n_row)] = OutT(is_row ? (*a * ws_r) : *a);
        });
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_w16(QS_CONST_REF(Bindings) b, int n_safe, int k_off, int K) {
        return *reinterpret_cast<const device uint4*>(b.qs__op_wq + size_t(n_safe) * size_t(K) + size_t(k_off));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws(QS_CONST_REF(Bindings) b, int n_safe, int blk, int N, bool is_row) {
        return is_row ? 1.0f : float(b.qs__op_ws[size_t(blk) * size_t(N) + size_t(n_safe)]);
    }

    /// Single-owner RPT=2 dual-row K-loop + LPR reduction (shared by F5a STEP 2 fast1/2 and F5b STEP 6).
    template <typename XT, int kMaxM, int FG, typename AccBank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void compute_rpt2_accum(
        QS_CONST_REF(Bindings) b,
        const device XT* x_rot,
        thread AccBank& acc0,
        thread AccBank& acc1,
        int M,
        int N_BOUND,
        int N_SCALE_STRIDE,
        int K,
        int NSG,
        bool is_row,
        uint tgid_x,
        uint sgi,
        uint lane,
        thread int& n0_out,
        thread int& n1_out,
        thread bool& live0_out,
        thread bool& live1_out
    ) {
        constexpr int LPR = FG / 16;
        constexpr int BASE_ROWS = 32 / LPR;
        constexpr int ROWS_SG = BASE_ROWS * 2;
        const int nb = K / FG;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_row0 = int(tgid_x) * (NSG * ROWS_SG) + int(sgi) * ROWS_SG + row_in_sg;
        const int n_row1 = n_row0 + BASE_ROWS;
        const bool live0 = (n_row0 < N_BOUND);
        const bool live1 = (n_row1 < N_BOUND);
        const int n_safe0 = live0 ? n_row0 : (N_BOUND - 1);
        const int n_safe1 = live1 ? n_row1 : (N_BOUND - 1);
        n0_out = n_row0;
        n1_out = n_row1;
        live0_out = live0;
        live1_out = live1;

        acc0.zero(M);
        acc1.zero(M);

        if (nb > 0) {
            const int k_init = lk * 16;
            uint4 w4_c0 = load_w16(b, n_safe0, k_init, K);
            uint4 w4_c1 = load_w16(b, n_safe1, k_init, K);
            float ws_c0 = load_ws(b, n_safe0, 0, N_SCALE_STRIDE, is_row);
            float ws_c1 = load_ws(b, n_safe1, 0, N_SCALE_STRIDE, is_row);

            for (int blk = 0; blk < nb; ++blk) {
                uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                float ws_n0 = 0.0f, ws_n1 = 0.0f;
                if (blk + 1 < nb) {
                    const int k_nxt = (blk + 1) * FG + lk * 16;
                    w4_n0 = load_w16(b, n_safe0, k_nxt, K);
                    w4_n1 = load_w16(b, n_safe1, k_nxt, K);
                    ws_n0 = load_ws(b, n_safe0, blk + 1, N_SCALE_STRIDE, is_row);
                    ws_n1 = load_ws(b, n_safe1, blk + 1, N_SCALE_STRIDE, is_row);
                }
                const qs_hooks::H8DeviceActSrc<XT> act{ x_rot, K, blk * FG + lk * 16 };
                accum_w4_block(acc0, act, w4_c0, ws_c0, is_row, M);
                accum_w4_block(acc1, act, w4_c1, ws_c1, is_row, M);
                w4_c0 = w4_n0;
                w4_c1 = w4_n1;
                ws_c0 = ws_n0;
                ws_c1 = ws_n1;
            }
        }

        reduce_lpr<LPR>(acc0, M);
        reduce_lpr<LPR>(acc1, M);
    }

    /// Single-owner RPT=1 (`PAIR` lookahead + plain) K-loop + LPR reduction (shared by STEP 2, Multi3, STEP 6).
    template <typename XT, int FG, typename AccBank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void compute_rpt1_accum(
        QS_CONST_REF(Bindings) b,
        const device XT* x_src,
        thread AccBank& acc,
        int M,
        int N_BOUND,
        int N_SCALE_STRIDE,
        int K,
        int NSG,
        bool is_row,
        bool use_pair,
        uint tgid_x,
        uint sgi,
        uint lane,
        thread int& n_row_out,
        thread bool& live_out
    ) {
        constexpr int LPR = FG / 16;
        constexpr int ROWS_SG = 32 / LPR;
        const int nb = K / FG;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_row = int(tgid_x) * (NSG * ROWS_SG) + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N_BOUND);
        const int n_safe = live_n ? n_row : (N_BOUND - 1);
        n_row_out = n_row;
        live_out = live_n;

        acc.zero(M);

        if (use_pair) {
            if (nb > 0) {
                uint4 w4_c0 = load_w16(b, n_safe, lk * 16, K);
                float ws_c0 = load_ws(b, n_safe, 0, N_SCALE_STRIDE, is_row);
                uint4 w4_c1 = uint4(0u);
                float ws_c1 = 0.0f;
                if (1 < nb) {
                    w4_c1 = load_w16(b, n_safe, FG + lk * 16, K);
                    ws_c1 = load_ws(b, n_safe, 1, N_SCALE_STRIDE, is_row);
                }
                for (int blk = 0; blk < nb; blk += 2) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 2 < nb) {
                        w4_n0 = load_w16(b, n_safe, (blk + 2) * FG + lk * 16, K);
                        ws_n0 = load_ws(b, n_safe, blk + 2, N_SCALE_STRIDE, is_row);
                    }
                    if (blk + 3 < nb) {
                        w4_n1 = load_w16(b, n_safe, (blk + 3) * FG + lk * 16, K);
                        ws_n1 = load_ws(b, n_safe, blk + 3, N_SCALE_STRIDE, is_row);
                    }
                    {
                        const qs_hooks::H8DeviceActSrc<XT> act0{ x_src, K, blk * FG + lk * 16 };
                        accum_w4_block(acc, act0, w4_c0, ws_c0, is_row, M);
                    }
                    if (blk + 1 < nb) {
                        const qs_hooks::H8DeviceActSrc<XT> act1{ x_src, K, (blk + 1) * FG + lk * 16 };
                        accum_w4_block(acc, act1, w4_c1, ws_c1, is_row, M);
                    }
                    w4_c0 = w4_n0;
                    w4_c1 = w4_n1;
                    ws_c0 = ws_n0;
                    ws_c1 = ws_n1;
                }
            }
        } else {
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * FG + lk * 16;
                const uint4 w4 = load_w16(b, n_safe, k, K);
                const float ws = load_ws(b, n_safe, blk, N_SCALE_STRIDE, is_row);
                const qs_hooks::H8DeviceActSrc<XT> act{ x_src, K, k };
                accum_w4_block(acc, act, w4, ws, is_row, M);
            }
        }

        reduce_lpr<LPR>(acc, M);
    }

    /// Ping-pong `x_smem` staging helper for `GEMV_SMEM_X` (reuses `accum_w4_block`/`reduce_lpr`/`store_rows`).
    template <int FG, int NSG>
    static QS_DEVICE QS_FORCEINLINE void load_x_smem(
        const device bfloat* x_rot,
        threadgroup bfloat* x_smem,
        int slot,
        int blk_idx,
        int M,
        int K,
        uint sgi,
        uint lane
    ) {
        const size_t blk_off = size_t(blk_idx) * size_t(FG);
        threadgroup bfloat* dst_base = x_smem + size_t(slot) * size_t(M * FG);
        for (int m_l = int(sgi); m_l < M; m_l += NSG) {
            const device bfloat* src = x_rot + size_t(m_l) * size_t(K) + blk_off;
            threadgroup bfloat* dst = dst_base + size_t(m_l) * size_t(FG);
            if constexpr (FG == 256) {
                *reinterpret_cast<threadgroup uint4*>(dst + int(lane) * 8) =
                    *reinterpret_cast<const device uint4*>(src + int(lane) * 8);
            } else if constexpr (FG == 128) {
                *reinterpret_cast<threadgroup uint2*>(dst + int(lane) * 4) =
                    *reinterpret_cast<const device uint2*>(src + int(lane) * 4);
            } else {
                *reinterpret_cast<threadgroup uint*>(dst + int(lane) * 2) =
                    *reinterpret_cast<const device uint*>(src + int(lane) * 2);
            }
        }
    }

    template <typename OutT, int kMaxM, int FG, typename AccBank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_smemx_bblk(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        thread AccBank& acc,
        uint tgid_x,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 4;
        constexpr int LPR = FG / 16;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;

        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        int m_fc = 1;
        if constexpr (kMaxM > 1) m_fc = int(tnx_fc_n8g_m);
        const int M = (m_fc < kMaxM) ? m_fc : kMaxM;
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const int nb = K / FG;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_row = int(tgid_x) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = live_n ? n_row : (N - 1);
        const int slot_elems = M * FG;
        const device bfloat* x_rot = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        threadgroup bfloat* x_smem = reinterpret_cast<threadgroup bfloat*>(smem);

        acc.zero(M);

        if (nb > 0) {
            uint4 w4_c0 = load_w16(b, n_safe, lk * 16, K);
            float ws_c0 = load_ws(b, n_safe, 0, N, is_row);
            uint4 w4_c1 = uint4(0u);
            float ws_c1 = 0.0f;
            if (1 < nb) {
                w4_c1 = load_w16(b, n_safe, FG + lk * 16, K);
                ws_c1 = load_ws(b, n_safe, 1, N, is_row);
            }

            load_x_smem<FG, NSG>(x_rot, x_smem, 0, 0, M, K, sgi, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int blk = 0; blk < nb; blk += 2) {
                uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                float ws_n0 = 0.0f, ws_n1 = 0.0f;
                if (blk + 2 < nb) {
                    w4_n0 = load_w16(b, n_safe, (blk + 2) * FG + lk * 16, K);
                    ws_n0 = load_ws(b, n_safe, blk + 2, N, is_row);
                }
                if (blk + 3 < nb) {
                    w4_n1 = load_w16(b, n_safe, (blk + 3) * FG + lk * 16, K);
                    ws_n1 = load_ws(b, n_safe, blk + 3, N, is_row);
                }
                if (blk + 1 < nb) {
                    load_x_smem<FG, NSG>(x_rot, x_smem, 1, blk + 1, M, K, sgi, lane);
                }

                {
                    const qs_hooks::H8SmemBf16ActSrc act0{ x_smem, FG, lk * 16 };
                    accum_w4_block(acc, act0, w4_c0, ws_c0, is_row, M);
                }

                if (blk + 1 < nb) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (blk + 2 < nb) {
                        load_x_smem<FG, NSG>(x_rot, x_smem, 0, blk + 2, M, K, sgi, lane);
                    }
                    const qs_hooks::H8SmemBf16ActSrc act1{ x_smem + size_t(slot_elems), FG, lk * 16 };
                    accum_w4_block(acc, act1, w4_c1, ws_c1, is_row, M);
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

        reduce_lpr<LPR>(acc, M);
        if (lk == 0 && live_n) {
            store_rows<OutT>(b, acc, M, n_row, N, is_row);
        }
    }

    template <typename XT, typename OutT, int kMaxM, bool kMulti3, int B_BLK, typename Acc0Bank, typename Acc1Bank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_step2_bblk(
        QS_CONST_REF(Bindings) b,
        thread Acc0Bank& acc0,
        thread Acc1Bank& acc1,
        uint tgid_x,
        uint sgi,
        uint lane
    ) {
        constexpr int LPR = B_BLK / 16;
        constexpr int ROWS_SG = 32 / LPR;
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        int m_fc = 1;
        if constexpr (kMaxM > 1) m_fc = int(tnx_fc_n8g_m);
        const int M = (m_fc < kMaxM) ? m_fc : kMaxM;
        const int NSG = int(tnx_fc_n8g_nsg);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        uint fast = 0u;
        if constexpr (!kMulti3) fast = tnx_fc_n8g_fast;
        const int lk = int(lane) & (LPR - 1);

        if constexpr (!kMulti3) {
            if (fast == 1u) {
                const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
                int n0 = 0, n1 = 0;
                bool live0 = false, live1 = false;
                compute_rpt2_accum<XT, kMaxM, B_BLK>(
                    b, x_rot, acc0, acc1, M, N, N, K, NSG, is_row, tgid_x, sgi, lane, n0, n1, live0, live1
                );
                if (lk == 0) {
                    if (live0) store_rows<OutT>(b, acc0, M, n0, N, is_row);
                    if (live1) store_rows<OutT>(b, acc1, M, n1, N, is_row);
                }
                return;
            }
        }

        const int n_row_est = int(tgid_x) * (NSG * ROWS_SG) + int(sgi) * ROWS_SG + (int(lane) / LPR);
        const int n_safe_est = (n_row_est < N) ? n_row_est : (N - 1);
        const device XT* x_src;
        if constexpr (kMulti3) {
            const int n0_split = int(tnx_fc_n8g_n0);
            const int n01_split = int(tnx_fc_n8g_n01);
            x_src = (n_safe_est < n0_split)
                ? reinterpret_cast<const device XT*>(b.qs__op_x0)
                : ((n_safe_est < n01_split)
                    ? reinterpret_cast<const device XT*>(b.qs__op_x1)
                    : reinterpret_cast<const device XT*>(b.qs__op_x2));
        } else {
            x_src = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        }

        int n_row = 0;
        bool live_n = false;
        compute_rpt1_accum<XT, B_BLK>(
            b, x_src, acc0, M, N, N, K, NSG, is_row, (!kMulti3 && fast == 2u), tgid_x, sgi, lane, n_row, live_n
        );
        if (lk == 0 && live_n) {
            store_rows<OutT>(b, acc0, M, n_row, N, is_row);
        }
    }
#endif

    // Entry point for non-SMEM graphs (STEP 2 & Multi3).
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::OutT OutT;
        typedef typename qs_f5a_xt<Loader::kXDtCode>::type XT;
        constexpr int kMaxM = Loader::kMaxM;
        constexpr bool kMulti3 = Loader::kMulti3;
        const uint tgid_x = uint(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        auto go = [&](thread auto& acc0, thread auto& acc1) __attribute__((always_inline)) {
            if (tnx_fc_n8g_bblk == 64u) run_step2_bblk<XT, OutT, kMaxM, kMulti3, 64>(b, acc0, acc1, tgid_x, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_step2_bblk<XT, OutT, kMaxM, kMulti3, 128>(b, acc0, acc1, tgid_x, sgi, lane);
            else run_step2_bblk<XT, OutT, kMaxM, kMulti3, 256>(b, acc0, acc1, tgid_x, sgi, lane);
        };
        if constexpr (kMaxM == 1) {
            qs_gemv_ssa_bank<1> acc0, acc1;
            go(acc0, acc1);
        } else {
            float buf0[kMaxM];
            qs_gemv_arr_view<kMaxM> acc0{ buf0 };
            if constexpr (kMulti3) {
                qs_gemv_ssa_bank<1> dummy;
                go(acc0, dummy);
            } else {
                float buf1[kMaxM];
                qs_gemv_arr_view<kMaxM> acc1{ buf1 };
                go(acc0, acc1);
            }
        }
        (void)p;
#else
        (void)b; (void)p;
#endif
    }

    // Entry point for SMEM graphs (`GEMV_SMEM_X`).
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t::OutT OutT;
        constexpr int kMaxM = Loader::kMaxM;
        const uint tgid_x = uint(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        auto go = [&](thread auto& acc) __attribute__((always_inline)) {
            if (tnx_fc_n8g_bblk == 64u) run_smemx_bblk<OutT, kMaxM, 64>(b, smem, acc, tgid_x, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_smemx_bblk<OutT, kMaxM, 128>(b, smem, acc, tgid_x, sgi, lane);
            else run_smemx_bblk<OutT, kMaxM, 256>(b, smem, acc, tgid_x, sgi, lane);
        };
        if constexpr (kMaxM == 1) {
            qs_gemv_ssa_bank<1> acc;
            go(acc);
        } else {
            float buf[kMaxM];
            qs_gemv_arr_view<kMaxM> acc{ buf };
            go(acc);
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_F5A_GEMV_CORE_QKH_HPP
