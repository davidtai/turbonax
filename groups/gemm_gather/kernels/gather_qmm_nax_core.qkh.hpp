// SPDX-License-Identifier: Apache-2.0 AND MIT
// Copyright © 2025-2026 Apple Inc.
// From MLX mlx/backend/metal/kernels/steel/gemm/nax.h and
// mlx/backend/metal/kernels/fp_quantized_nax.h (MIT License, see LICENSE-MIT and NOTICE),
// ported via oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92 and decomposed
// into TurboNAX v2 KGDAG cores (`groups/gemm_gather/`).
//
// Composable Apple Metal 4.0 Gathered MoE Quantized Matmul NAX Cores (zero AIR stack allocas):
//   1. `GatherQmmTileScanCore` — single-TG parallel expert-run -> (row_start, expert, rows, 0) tile scanner.
//   2. `GatherQmmSegDbCore`    — segmented (`seg`) and double-buffered (`db`) sorted/row-mapped gather
//                                across affine 2/3/4/8-bit (g=32/64/128), MXFP4 (g=32), NVFP4 (g=16),
//                                plain or paired gate+up with SwiGLU / clamped / scaled / weighted / routed epilogues.
//   3. `GatherQmmStagedCore`   — register-staged and TG-A-staged FP4 (MXFP4/NVFP4) sorted/row-mapped gather
//                                across all 22 staged/wide tile configs, plain (with optional token-order
//                                scatter `scat_k in 1..8`) or paired gate+up with epilogues.

#ifndef QS_GATHER_QMM_NAX_CORE_QKH_HPP
#define QS_GATHER_QMM_NAX_CORE_QKH_HPP

#include "gemm_gather/gemm_gather_nax_common.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Fail-closed Metal function constants (zero runtime fallback):
//   SegDb plain:   indices 0..2
//   SegDb paired:  indices 0..5
//   Staged plain:  indices 6..10
//   Staged paired: indices 6..9, 11..13
constant uint tnx_fc_segdb_gx        [[function_constant(0)]];
constant uint tnx_fc_segdb_g_shift   [[function_constant(1)]];
constant bool tnx_fc_segdb_has_rmap  [[function_constant(2)]];
constant uint tnx_fc_segdb_epi_mode  [[function_constant(3)]];
constant uint tnx_fc_segdb_esc_mask  [[function_constant(4)]];
constant bool tnx_fc_segdb_weighted  [[function_constant(5)]];

constant int  tnx_fc_staged_nw       [[function_constant(6)]];
constant int  tnx_fc_staged_kd       [[function_constant(7)]];
constant uint tnx_fc_staged_gx       [[function_constant(8)]];
constant bool tnx_fc_staged_has_rmap [[function_constant(9)]];
constant uint tnx_fc_staged_scat_k   [[function_constant(10)]];
constant uint tnx_fc_staged_epi_mode [[function_constant(11)]];
constant uint tnx_fc_staged_esc_mask [[function_constant(12)]];
constant bool tnx_fc_staged_weighted [[function_constant(13)]];
#endif

namespace qs_hooks {

// ── Shared Quantization & Zero-Alloca TileLoader Helpers ──

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct GatherQmmAffineQ {
    const device bfloat* scales;
    const device bfloat* biases;
    uint g_shift;

    struct P {
        float s;
        float b;
    };

    QS_DEVICE QS_FORCEINLINE void advance(const size_t n) thread {
        scales += n;
        biases += n;
    }

    QS_DEVICE QS_FORCEINLINE P params(const int k_elem) const thread {
        const int g = k_elem >> int(g_shift);
        return P{ float(scales[g]), float(biases[g]) };
    }

    static QS_DEVICE QS_FORCEINLINE bfloat dq(thread const P& p, const uint32_t q) {
        return static_cast<bfloat>(p.s * float(q) + p.b);
    }
};

template <int GS>
struct GatherQmmFp4Q {
    const device uint8_t* scales;

    struct P {
        float s;
    };

    QS_DEVICE QS_FORCEINLINE void advance(const size_t n) thread {
        scales += n;
    }

    QS_DEVICE QS_FORCEINLINE P params(const int k_elem) const thread {
        constexpr int kShift = (GS == 16) ? 4 : 5;
        return P{ GemmGatherFp4::scale_of<GS>(uint(scales[k_elem >> kShift])) };
    }

    static QS_DEVICE QS_FORCEINLINE bfloat dq(thread const P& p, const uint32_t q) {
        return static_cast<bfloat>(p.s * GemmGatherFp4::e2m1_value(q));
    }
};

template <bool IS_FP4, int BITS, int FP4_GS, int BN, int BK, int LT, bool PAIR>
struct GatherQmmTileLoader {
    typedef metal::conditional_t<IS_FP4, GatherQmmFp4Q<FP4_GS>, GatherQmmAffineQ> Q;
    typedef typename Q::P P;

    static constant constexpr const int kBits = IS_FP4 ? 4 : BITS;
    static constant constexpr const int kMinGroup = IS_FP4 ? FP4_GS : 32;
    static constant constexpr const int kVPT = (BN * BK) / LT;
    static constant constexpr const int kTPR = BK / kVPT;
    static constant constexpr const int kWords = (kVPT * kBits) / 32;
    static constant constexpr const int kPer = 32 / kBits;
    static constant constexpr const uint32_t kMask = (1u << kBits) - 1u;
    static constant constexpr const int kGV = (kVPT < kMinGroup) ? kVPT : kMinGroup;
    static constant constexpr const int kNG = kVPT / kGV;
    static constant constexpr const int kWPG = (kGV * kBits) / 32;
    static constant constexpr const int kBKP = BK + 8;

    static_assert(kTPR >= 1 && kTPR * kVPT == BK, "GatherQmmTileLoader: bad loader split");
    static_assert(kWords * 32 == kVPT * kBits, "GatherQmmTileLoader: whole words per thread");
    static_assert(kBits >= 4 || (kVPT % 32) == 0, "GatherQmmTileLoader: 2/3-bit needs 32-value units");
    static_assert(kWPG >= 1 && kNG * kWPG == kWords, "GatherQmmTileLoader: bad group split");

    const device uint32_t* src;
    Q q;
    const short row;
    const short col;
    uint32_t raw[kWords];
    P p[kNG];

    QS_DEVICE QS_FORCEINLINE GatherQmmTileLoader(
        const device uint8_t* gate_tile,
        const device uint8_t* up_tile,
        const int K,
        const int K_g,
        thread const Q& gate_q,
        thread const Q& up_q,
        const uint lid
    ) thread
        : q(gate_q),
          row(short(lid / uint(kTPR))),
          col(short((lid % uint(kTPR)) * uint(kVPT))) {
        const size_t w_off = PAIR ? size_t(((row >> 5) << 4) + (row & 15)) : size_t(row);
        const bool use_up = PAIR && (((row >> 4) & 1) != 0);
        q = use_up ? up_q : gate_q;
        src = reinterpret_cast<const device uint32_t*>(
            (use_up ? up_tile : gate_tile) + w_off * size_t((K * kBits) / 8) + size_t((col * kBits) / 8)
        );
        q.advance(w_off * size_t(K_g));
    }

    template <int I>
    struct FetchWordsRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread uint32_t (&r)[kWords], const device uint32_t* ptr) {
            if constexpr (I < kWords) {
                r[I] = ptr[I];
                FetchWordsRec<I + 1>::run(r, ptr);
            }
        }
    };

    template <int G>
    struct FetchGroupsRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread P (&pp)[kNG], thread const Q& qq, int base_k) {
            if constexpr (G < kNG) {
                pp[G] = qq.params(base_k + G * kGV);
                FetchGroupsRec<G + 1>::run(pp, qq, base_k);
            }
        }
    };

    QS_DEVICE QS_FORCEINLINE void fetch(const int kb) thread {
        const device uint32_t* ptr = src + kb * ((BK * kBits) / 32);
        if constexpr (kWords == 4 && kBits >= 4 && ((BK * kBits) % 128 == 0)) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(ptr);
            raw[0] = w4.x;
            raw[1] = w4.y;
            raw[2] = w4.z;
            raw[3] = w4.w;
        } else {
            FetchWordsRec<0>::run(raw, ptr);
        }
        FetchGroupsRec<0>::run(p, q, kb * BK + int(col));
    }

    static constexpr int word_col_const(int i) {
        return (kBits < 4) ? ((i / kBits) * 32) : (i * kPer);
    }

    template <int I>
    struct FetchTailWordsRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread uint32_t (&r)[kWords], const device uint32_t* ptr, int col_v, int k_valid) {
            if constexpr (I < kWords) {
                if (col_v + word_col_const(I) < k_valid) {
                    r[I] = ptr[I];
                }
                FetchTailWordsRec<I + 1>::run(r, ptr, col_v, k_valid);
            }
        }
    };

    template <int G>
    struct FetchTailGroupsRec {
        static QS_DEVICE QS_FORCEINLINE void run(thread P (&pp)[kNG], thread const Q& qq, int kb, int col_v, int k_valid) {
            if constexpr (G < kNG) {
                if (col_v + G * kGV < k_valid) {
                    pp[G] = qq.params(kb * BK + col_v + G * kGV);
                }
                FetchTailGroupsRec<G + 1>::run(pp, qq, kb, col_v, k_valid);
            }
        }
    };

    QS_DEVICE QS_FORCEINLINE void fetch_tail(const int kb, const int k_valid) thread {
        const device uint32_t* ptr = src + size_t(kb) * size_t((BK * kBits) / 32);
        FetchTailWordsRec<0>::run(raw, ptr, int(col), k_valid);
        FetchTailGroupsRec<0>::run(p, q, kb, int(col), k_valid);
    }

    template <int U, int J>
    struct StoreSub4InnerRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            const thread uint32_t (&r)[kWords],
            const thread P (&pp)[kNG],
            threadgroup bfloat* dst
        ) {
            if constexpr (J < 32) {
                metal::vec<bfloat, 4> v;
                constexpr int b0 = (J + 0) * kBits;
                constexpr int w0 = U * kBits + (b0 >> 5);
                constexpr int s0 = b0 & 31;
                uint32_t q0 = r[w0] >> s0;
                if constexpr (s0 + kBits > 32) q0 |= r[w0 + 1] << (32 - s0);
                v[0] = Q::dq(pp[(U * 32) / kGV], q0 & kMask);

                constexpr int b1 = (J + 1) * kBits;
                constexpr int w1 = U * kBits + (b1 >> 5);
                constexpr int s1 = b1 & 31;
                uint32_t q1 = r[w1] >> s1;
                if constexpr (s1 + kBits > 32) q1 |= r[w1 + 1] << (32 - s1);
                v[1] = Q::dq(pp[(U * 32) / kGV], q1 & kMask);

                constexpr int b2 = (J + 2) * kBits;
                constexpr int w2 = U * kBits + (b2 >> 5);
                constexpr int s2 = b2 & 31;
                uint32_t q2 = r[w2] >> s2;
                if constexpr (s2 + kBits > 32) q2 |= r[w2 + 1] << (32 - s2);
                v[2] = Q::dq(pp[(U * 32) / kGV], q2 & kMask);

                constexpr int b3 = (J + 3) * kBits;
                constexpr int w3 = U * kBits + (b3 >> 5);
                constexpr int s3 = b3 & 31;
                uint32_t q3 = r[w3] >> s3;
                if constexpr (s3 + kBits > 32) q3 |= r[w3 + 1] << (32 - s3);
                v[3] = Q::dq(pp[(U * 32) / kGV], q3 & kMask);

                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + U * 32 + J) = v;
                StoreSub4InnerRec<U, J + 4>::run(r, pp, dst);
            }
        }
    };

    template <int U>
    struct StoreSub4UnitsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            const thread uint32_t (&r)[kWords],
            const thread P (&pp)[kNG],
            threadgroup bfloat* dst,
            int col_v,
            int k_valid
        ) {
            if constexpr (U < kVPT / 32) {
                if (col_v + U * 32 < k_valid) {
                    StoreSub4InnerRec<U, 0>::run(r, pp, dst);
                }
                StoreSub4UnitsRec<U + 1>::run(r, pp, dst, col_v, k_valid);
            }
        }
    };

    template <int I, bool kCheckValid>
    struct StoreWordsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            const thread uint32_t (&r)[kWords],
            const thread P (&pp)[kNG],
            threadgroup bfloat* dst,
            int col_v,
            int k_valid
        ) {
            if constexpr (I < kWords) {
                if (!kCheckValid || (col_v + I * kPer < k_valid)) {
                    if constexpr (kPer == 8) {
                        metal::vec<bfloat, 8> v;
                        const uint32_t wv = r[I];
                        v[0] = Q::dq(pp[I / kWPG], (wv >> (kBits * 0)) & kMask);
                        v[1] = Q::dq(pp[I / kWPG], (wv >> (kBits * 1)) & kMask);
                        v[2] = Q::dq(pp[I / kWPG], (wv >> (kBits * 2)) & kMask);
                        v[3] = Q::dq(pp[I / kWPG], (wv >> (kBits * 3)) & kMask);
                        v[4] = Q::dq(pp[I / kWPG], (wv >> (kBits * 4)) & kMask);
                        v[5] = Q::dq(pp[I / kWPG], (wv >> (kBits * 5)) & kMask);
                        v[6] = Q::dq(pp[I / kWPG], (wv >> (kBits * 6)) & kMask);
                        v[7] = Q::dq(pp[I / kWPG], (wv >> (kBits * 7)) & kMask);
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 8>*>(dst + I * kPer) = v;
                    } else {
                        metal::vec<bfloat, 4> v;
                        const uint32_t wv = r[I];
                        v[0] = Q::dq(pp[I / kWPG], (wv >> (kBits * 0)) & kMask);
                        v[1] = Q::dq(pp[I / kWPG], (wv >> (kBits * 1)) & kMask);
                        v[2] = Q::dq(pp[I / kWPG], (wv >> (kBits * 2)) & kMask);
                        v[3] = Q::dq(pp[I / kWPG], (wv >> (kBits * 3)) & kMask);
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + I * kPer) = v;
                    }
                }
                StoreWordsRec<I + 1, kCheckValid>::run(r, pp, dst, col_v, k_valid);
            }
        }
    };

    QS_DEVICE QS_FORCEINLINE void store_words(threadgroup bfloat* Ws, const int k_valid) const thread {
        threadgroup bfloat* dst = Ws + int(row) * kBKP + int(col);
        if constexpr (kBits < 4) {
            StoreSub4UnitsRec<0>::run(raw, p, dst, int(col), k_valid);
        } else {
            StoreWordsRec<0, true>::run(raw, p, dst, int(col), k_valid);
        }
    }

    QS_DEVICE QS_FORCEINLINE void store(threadgroup bfloat* Ws) const thread {
        threadgroup bfloat* dst = Ws + int(row) * kBKP + int(col);
        if constexpr (kBits < 4) {
            StoreSub4UnitsRec<0>::run(raw, p, dst, int(col), BK);
        } else {
            StoreWordsRec<0, false>::run(raw, p, dst, int(col), BK);
        }
    }

    QS_DEVICE QS_FORCEINLINE void zero(threadgroup bfloat* Ws) const thread {
        threadgroup bfloat* dst = Ws + int(row) * kBKP + int(col);
        #pragma clang loop unroll(full)
        for (int i = 0; i < kVPT; i++) {
            dst[i] = bfloat(0);
        }
    }
};

struct GatherQmmShared {
    template <int BN>
    static QS_DEVICE QS_FORCEINLINE bool tile_of(
        const device uint32_t* tiles,
        const uint tile_count,
        const uint tid_x,
        const uint tid_y,
        const int N,
        const uint gx,
        thread uint4& desc,
        thread int& y_col
    ) {
        uint t;
        uint c;
        if (gx > 0u) {
            const uint n_cols = (uint(N) + uint(BN - 1)) / uint(BN);
            t = (tid_y / n_cols) * gx + tid_x;
            c = tid_y % n_cols;
        } else {
            t = tid_y;
            c = tid_x;
        }
        if (t >= tile_count) return false;
        desc = *(reinterpret_cast<const device uint4*>(tiles) + t);
        y_col = int(c) * BN;
        return true;
    }

    template <bool kRouted>
    static QS_DEVICE QS_FORCEINLINE bfloat eval_act_elem(
        bfloat g,
        bfloat u,
        bfloat gs,
        bfloat us,
        float rw_r,
        float wt,
        const device bfloat* sigtab,
        uint epi_mode,
        uint esc_mask,
        uint weighted,
        float lim_f,
        bfloat lim_hi,
        bfloat lim_lo
    ) {
        if ((esc_mask & 1u) != 0u) g = bfloat(g * gs);
        if ((esc_mask & 2u) != 0u) u = bfloat(u * us);

        if constexpr (kRouted) {
            (void)sigtab; (void)epi_mode; (void)weighted; (void)wt; (void)lim_hi; (void)lim_lo;
            float gf = float(g);
            float uf = float(u);
            if (lim_f > 0.0f) {
                gf = metal::min(gf, lim_f);
                uf = metal::clamp(uf, -lim_f, lim_f);
            }
            const float hh = metal::precise::exp(-0.5f * metal::abs(gf));
            const float qq = hh * hh;
            const float uw = uf * rw_r;
            return bfloat(gf < 0.0f ? (gf * hh) * uw * hh / (1.0f + qq) : gf * uw / (1.0f + qq));
        } else {
            (void)rw_r; (void)lim_f;
            if (epi_mode == 1u) {
                g = (g > lim_hi) ? lim_hi : g;
                u = (u < lim_lo) ? lim_lo : u;
                u = (u > lim_hi) ? lim_hi : u;
            }
            const bfloat a = bfloat(g * sigtab[as_type<ushort>(g)]);
            if (weighted != 0u) {
                return bfloat(float(bfloat(a * u)) * wt);
            }
            return bfloat(a * u);
        }
    }

    template <typename DTile, short P_PAIR, bool kRouted, short I>
    struct StoreActRowsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread const DTile& D,
            device bfloat* y,
            int ld,
            int rows,
            short2 sc,
            const device bfloat* sigtab,
            bfloat gs,
            bfloat us,
            const device float* rw,
            const device float* row_wt,
            uint epi_mode,
            uint esc_mask,
            uint weighted,
            float lim_f,
            bfloat lim_hi,
            bfloat lim_lo
        ) {
            if constexpr (I < DTile::kTileRows) {
                const thread metal::vec<float, 8>& dg = D.template frag<I, 2 * P_PAIR>();
                const thread metal::vec<float, 8>& du = D.template frag<I, 2 * P_PAIR + 1>();
                #pragma clang loop unroll(full)
                for (short h = 0; h < 2; ++h) {
                    const int r = int(I) * 16 + int(h) * 8 + int(sc.y);
                    if (r < rows) {
                        const float wt = (!kRouted && weighted != 0u) ? row_wt[r] : 1.0f;
                        const float rw_r = kRouted ? rw[r] : 1.0f;
                        const metal::vec<float, 4> dg4 = (h == 0) ? dg.lo : dg.hi;
                        const metal::vec<float, 4> du4 = (h == 0) ? du.lo : du.hi;
                        metal::vec<bfloat, 4> v;
                        #pragma clang loop unroll(full)
                        for (short c = 0; c < 4; ++c) {
                            v[c] = eval_act_elem<kRouted>(
                                bfloat(dg4[c]), bfloat(du4[c]), gs, us, rw_r, wt, sigtab,
                                epi_mode, esc_mask, weighted, lim_f, lim_hi, lim_lo
                            );
                        }
                        *reinterpret_cast<device metal::vec<bfloat, 4>*>(y + r * ld + int(sc.x)) = v;
                    }
                }
                StoreActRowsRec<DTile, P_PAIR, kRouted, I + 1>::run(
                    D, y, ld, rows, sc, sigtab, gs, us, rw, row_wt, epi_mode, esc_mask, weighted, lim_f, lim_hi, lim_lo
                );
            }
        }
    };

    template <typename DTile, short P_PAIR>
    static QS_DEVICE QS_FORCEINLINE void store_act(
        thread const DTile& D,
        device bfloat* y,
        const int ld,
        const int rows,
        const device bfloat* sigtab,
        const device bfloat* gsc,
        const device bfloat* usc,
        const uint expert,
        const device float* rw,
        const device float* row_wt,
        const uint epi_mode,
        const uint esc_mask,
        const uint weighted,
        const uint limit_u32
    ) {
        const bfloat gs = ((esc_mask & 1u) != 0u) ? gsc[expert] : bfloat(1.0f);
        const bfloat us = ((esc_mask & 2u) != 0u) ? usc[expert] : bfloat(1.0f);
        const float lim_f = as_type<float>(limit_u32);
        const bfloat lim_hi = bfloat(int(limit_u32));
        const bfloat lim_lo = bfloat(-int(limit_u32));
        const short2 sc = GemmGatherBaseNaxFrag::get_coord();
        if (epi_mode == 2u) {
            StoreActRowsRec<DTile, P_PAIR, true, 0>::run(
                D, y, ld, rows, sc, sigtab, gs, us, rw, row_wt, epi_mode, esc_mask, weighted, lim_f, lim_hi, lim_lo
            );
        } else {
            StoreActRowsRec<DTile, P_PAIR, false, 0>::run(
                D, y, ld, rows, sc, sigtab, gs, us, rw, row_wt, epi_mode, esc_mask, weighted, lim_f, lim_hi, lim_lo
            );
        }
    }

    template <short TM, short TN, short I, short C, short H>
    struct ScatColsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread const GemmGatherNaxTile<float, TM, TN>& D,
            device bfloat* yr
        ) {
            if constexpr (C < TN) {
                const thread metal::vec<float, 8>& df = D.template frag<I, C>();
                metal::vec<bfloat, 4> v;
                v[0] = bfloat(df[H * 4 + 0]);
                v[1] = bfloat(df[H * 4 + 1]);
                v[2] = bfloat(df[H * 4 + 2]);
                v[3] = bfloat(df[H * 4 + 3]);
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(yr + int(C) * 16) = v;
                ScatColsRec<TM, TN, I, C + 1, H>::run(D, yr);
            }
        }
    };

    template <short TM, short TN, short I>
    struct ScatRowsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread const GemmGatherNaxTile<float, TM, TN>& D,
            device bfloat* y,
            const device uint32_t* rmap,
            const device uint32_t* ridx,
            uint expert,
            int base,
            int rows,
            int nw,
            int col0,
            uint scat_k,
            short2 xy
        ) {
            if constexpr (I < TM) {
                // Half 0
                {
                    const int r = int(I) * 16 + int(xy.y);
                    if (r < rows) {
                        const uint tok = rmap[base + r];
                        uint j = 0u;
                        for (uint kk = 0u; kk < scat_k; kk++) {
                            if (ridx[tok * scat_k + kk] == expert) j = kk;
                        }
                        device bfloat* yr = y + size_t(tok * scat_k + j) * size_t(nw) + size_t(col0 + int(xy.x));
                        ScatColsRec<TM, TN, I, 0, 0>::run(D, yr);
                    }
                }
                // Half 1
                {
                    const int r = int(I) * 16 + 8 + int(xy.y);
                    if (r < rows) {
                        const uint tok = rmap[base + r];
                        uint j = 0u;
                        for (uint kk = 0u; kk < scat_k; kk++) {
                            if (ridx[tok * scat_k + kk] == expert) j = kk;
                        }
                        device bfloat* yr = y + size_t(tok * scat_k + j) * size_t(nw) + size_t(col0 + int(xy.x));
                        ScatColsRec<TM, TN, I, 0, 1>::run(D, yr);
                    }
                }
                ScatRowsRec<TM, TN, I + 1>::run(D, y, rmap, ridx, expert, base, rows, nw, col0, scat_k, xy);
            }
        }
    };

    template <short TM, short TN>
    static QS_DEVICE QS_FORCEINLINE void scat_store(
        thread const GemmGatherNaxTile<float, TM, TN>& D,
        device bfloat* y,
        const device uint32_t* rmap,
        const device uint32_t* ridx,
        const uint expert,
        const int base,
        const int rows,
        const int nw,
        const int col0,
        const uint scat_k
    ) {
        ScatRowsRec<TM, TN, 0>::run(
            D, y, rmap, ridx, expert, base, rows, nw, col0, scat_k, GemmGatherBaseNaxFrag::get_coord()
        );
    }
};
#endif

// ── 1. Tile Scan Hooks ──

struct GatherQmmTileScanLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_idx[0];
    }
};

struct GatherQmmTileScanStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_tiles[0] = v;
        ctx.qs__op_tile_count[0] = v;
        return v;
    }
};

// ── 2. Seg / Db Loader & Store Hooks ──

template <int SCHED_V, int BM_V, int BK_V, int PAD_V, bool IS_FP4_V, int BITS_V, int FP4_GS_V>
struct GatherQmmSegDbLoaderImpl {
    QS_STATIC_CONSTEXPR int kSched = SCHED_V;
    QS_STATIC_CONSTEXPR int kBM = BM_V;
    QS_STATIC_CONSTEXPR int kBN = 64;
    QS_STATIC_CONSTEXPR int kBK = BK_V;
    QS_STATIC_CONSTEXPR int kPad = PAD_V;
    QS_STATIC_CONSTEXPR bool kIsFp4 = IS_FP4_V;
    QS_STATIC_CONSTEXPR int kBits = BITS_V;
    QS_STATIC_CONSTEXPR int kFp4Gs = FP4_GS_V;
    QS_STATIC_CONSTEXPR int kWN = 2;
    QS_STATIC_CONSTEXPR int kWM = BM_V / 32;
    QS_STATIC_CONSTEXPR int kThreads = (BM_V / 32) * 2 * 32;
    QS_STATIC_CONSTEXPR int kLT = ((kThreads & (kThreads - 1)) == 0)
        ? kThreads
        : ((kThreads > 256) ? 256 : ((kThreads > 128) ? 128 : 64));
};

#define QS_DEFINE_SEGDB_LOADER(NAME, SCHED_V, BM_V, BK_V, PAD_V, IS_FP4_V, BITS_V, FP4_GS_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef GatherQmmSegDbLoaderImpl<SCHED_V, BM_V, BK_V, PAD_V, IS_FP4_V, BITS_V, FP4_GS_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_x[0]); \
    } \
};

#define QS_DEFINE_SEGDB_FAMILY(TAG, IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Db32Loader,     1, 32,  64,  0,    IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Db64Loader,     1, 64,  64,  0,    IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Db96Loader,     1, 96,  64,  0,    IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Seg64Loader,    0, 64,  64,  0,    IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Seg96K128Loader,  0, 96,  128, 0,    IS_FP4_V, BITS_V, FP4_GS_V) \
QS_DEFINE_SEGDB_LOADER(GatherQmm##TAG##Seg128K128Loader, 0, 128, 128, 8192, IS_FP4_V, BITS_V, FP4_GS_V)

QS_DEFINE_SEGDB_FAMILY(Affine2, false, 2, 32)
QS_DEFINE_SEGDB_FAMILY(Affine3, false, 3, 32)
QS_DEFINE_SEGDB_FAMILY(Affine4, false, 4, 32)
QS_DEFINE_SEGDB_FAMILY(Affine8, false, 8, 32)
QS_DEFINE_SEGDB_FAMILY(Mxfp4,   true,  4, 32)
QS_DEFINE_SEGDB_FAMILY(Nvfp4,   true,  4, 16)

#undef QS_DEFINE_SEGDB_FAMILY
#undef QS_DEFINE_SEGDB_LOADER

// ── 3. Staged FP4 Loader Hooks (all 22 unique tiles from staged_variants + wide_tiles) ──

template <int BM_V, int WM_V, int WN_V, int BN_V, int BK_V, bool TGA_V, int FP4_GS_V>
struct GatherQmmStagedLoaderImpl {
    QS_STATIC_CONSTEXPR int kBM = BM_V;
    QS_STATIC_CONSTEXPR int kWM = WM_V;
    QS_STATIC_CONSTEXPR int kWN = WN_V;
    QS_STATIC_CONSTEXPR int kBN = BN_V;
    QS_STATIC_CONSTEXPR int kBK = BK_V;
    QS_STATIC_CONSTEXPR bool kTgA = TGA_V;
    QS_STATIC_CONSTEXPR int kFp4Gs = FP4_GS_V;
    QS_STATIC_CONSTEXPR int kThreads = WM_V * WN_V * 32;
    QS_STATIC_CONSTEXPR int kSM = BM_V / WM_V;
    QS_STATIC_CONSTEXPR int kSN = BN_V / WN_V;
    QS_STATIC_CONSTEXPR int kKS = BK_V / 16;
};

#define QS_DEFINE_STAGED_LOADER(NAME, BM_V, WM_V, WN_V, BN_V, BK_V, TGA_V, FP4_GS_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef GatherQmmStagedLoaderImpl<BM_V, WM_V, WN_V, BN_V, BK_V, TGA_V, FP4_GS_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_x[0]); \
    } \
};

#define QS_DEFINE_STAGED_FAMILY(TAG, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B16W1x2N64K64Loader,    16,  1,  2, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B32W1x2N64K64Loader,    32,  1,  2, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B32W2x1N64K64Loader,    32,  2,  1, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B32W2x2N64K64Loader,    32,  2,  2, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W4x1N64K64Loader,    64,  4,  1, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W8x1N64K64Loader,   128, 8,  1, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B256W16x1N64K64Loader,  256, 16, 1, 64,  64, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W4x1N64K64TgaLoader, 64,  4,  1, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W2x1N64K64TgaLoader, 64,  2,  1, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W2x2N64K64TgaLoader, 64,  2,  2, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W8x1N64K64TgaLoader,128, 8,  1, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W4x1N64K64TgaLoader,128, 4,  1, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W4x2N64K64TgaLoader,128, 4,  2, 64,  64, true,  GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W4x1N64K32Loader,    64,  4,  1, 64,  32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W4x2N128K32Loader,   64,  4,  2, 128, 32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W8x2N128K32Loader,  128, 8,  2, 128, 32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W4x2N64K32Loader,   128, 4,  2, 64,  32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B128W4x4N128K32Loader,  128, 4,  4, 128, 32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W2x2N64K32Loader,    64,  2,  2, 64,  32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W2x4N128K32Loader,   64,  2,  4, 128, 32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B32W2x4N128K32Loader,   32,  2,  4, 128, 32, false, GS_V) \
QS_DEFINE_STAGED_LOADER(GatherStaged##TAG##B64W4x4N256K16Loader,   64,  4,  4, 256, 16, false, GS_V)

QS_DEFINE_STAGED_FAMILY(Mxfp4, 32)
QS_DEFINE_STAGED_FAMILY(Nvfp4, 16)

#undef QS_DEFINE_STAGED_FAMILY
#undef QS_DEFINE_STAGED_LOADER

// ── 4. Store Hooks (Plain vs Paired Gate+Up Epilogue) ──

struct GatherQmmPlainStore {
    QS_STATIC_CONSTEXPR bool kPair = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = qs_f32_to_bf16_rne(v);
        return qs_f32_to_bf16_rne(v);
    }
};

struct GatherQmmPairedActStore {
    QS_STATIC_CONSTEXPR bool kPair = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[0] = qs_f32_to_bf16_rne(v);
        return qs_f32_to_bf16_rne(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── Core 1: GatherQmmTileScanCore ──

struct GatherQmmTileScanCore {
    QS_STATIC_CONSTEXPR qs_u32 kMaxExperts = 2048u;
    QS_STATIC_CONSTEXPR qs_u32 kTgThreads = 1024u;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = (kMaxExperts + kMaxExperts + 32u) * 4u; // 16,512 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return kSmemBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint lid = sg * 32u + lane;
        const uint tg_size = kTgThreads;

        const int M = int(p.qs__op_m_rows);
        const int E = int(p.qs__op_n_experts);
        const uint32_t max_tiles = p.qs__op_max_tiles;
        const uint32_t BM = p.qs__op_bm;

        threadgroup uint32_t* run_start = reinterpret_cast<threadgroup uint32_t*>(smem_raw);
        threadgroup uint32_t* run_end = run_start + kMaxExperts;
        threadgroup uint32_t* simd_tot = run_end + kMaxExperts;

        const device uint32_t* idx = b.qs__op_idx;
        device uint32_t* tiles = b.qs__op_tiles;
        device uint32_t* tile_count = b.qs__op_tile_count;

        for (int e = int(lid); e < E; e += int(tg_size)) {
            run_start[e] = 0u;
            run_end[e] = 0u;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
            const int cnt = metal::min(4, M - g0);
            const uint32_t v0 = (g0 > 0) ? idx[g0 - 1] : 0xffffffffu;
            const uint32_t v1 = (0 < cnt) ? idx[g0 + 0] : 0xffffffffu;
            const uint32_t v2 = (1 < cnt) ? idx[g0 + 1] : 0xffffffffu;
            const uint32_t v3 = (2 < cnt) ? idx[g0 + 2] : 0xffffffffu;
            const uint32_t v4 = (3 < cnt) ? idx[g0 + 3] : 0xffffffffu;
            const uint32_t v5 = (g0 + 4 < M) ? idx[g0 + 4] : 0xffffffffu;

            if (0 < cnt && v1 < uint32_t(E)) {
                if (v0 != v1) run_start[v1] = uint32_t(g0 + 0);
                if (v2 != v1) run_end[v1] = uint32_t(g0 + 1);
            }
            if (1 < cnt && v2 < uint32_t(E)) {
                if (v1 != v2) run_start[v2] = uint32_t(g0 + 1);
                if (v3 != v2) run_end[v2] = uint32_t(g0 + 2);
            }
            if (2 < cnt && v3 < uint32_t(E)) {
                if (v2 != v3) run_start[v3] = uint32_t(g0 + 2);
                if (v4 != v3) run_end[v3] = uint32_t(g0 + 3);
            }
            if (3 < cnt && v4 < uint32_t(E)) {
                if (v3 != v4) run_start[v4] = uint32_t(g0 + 3);
                if (v5 != v4) run_end[v4] = uint32_t(g0 + 4);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint n_simd = (tg_size + 31u) / 32u;
        uint32_t running = 0u;
        for (int base = 0; base < E; base += int(tg_size)) {
            const int e = base + int(lid);
            uint32_t start = 0u;
            uint32_t cnt = 0u;
            if (e < E) {
                start = run_start[e];
                const uint32_t end = run_end[e];
                cnt = (end > start) ? (end - start) : 0u;
            }
            const uint32_t nt = (cnt + BM - 1u) / BM;
            const uint32_t local = metal::simd_prefix_exclusive_sum(nt);
            const uint32_t stot = metal::simd_sum(nt);
            if (lane == 0u) simd_tot[sg] = stot;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            uint32_t prefix = 0u;
            uint32_t total = 0u;
            for (uint s = 0u; s < n_simd; s++) {
                const uint32_t v = simd_tot[s];
                prefix += (s < sg) ? v : 0u;
                total += v;
            }
            const uint32_t off = running + prefix + local;
            for (uint32_t j = 0u; j < nt && off + j < max_tiles; j++) {
                const uint32_t r = start + j * BM;
                *(reinterpret_cast<device uint4*>(tiles) + off + j) =
                    uint4(r, uint32_t(e), metal::min(BM, start + cnt - r), 0u);
            }
            running += total;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            tile_count[0] = metal::min(running, max_tiles);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

// ── Core 2: GatherQmmSegDbCore (zero allocas, zero lambdas) ──

struct GatherQmmSegDbCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_u32(((Binding::in_t::Impl::kSched == 1) ? 2 : 1) * 64 * (Binding::in_t::Impl::kBK + 8) * 2 + Binding::in_t::Impl::kPad);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load_row_pair_from_off(
        thread metal::vec<bfloat, 8>& f0,
        thread metal::vec<bfloat, 8>& f1,
        const device bfloat* base,
        uint off_h0,
        uint off_h1
    ) {
        const device bfloat* p0 = base + off_h0;
        const device bfloat* p1 = base + off_h1;
        const metal::vec<bfloat, 4> a00 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(p0);
        const metal::vec<bfloat, 4> a01 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(p0 + 16);
        const metal::vec<bfloat, 4> a10 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(p1);
        const metal::vec<bfloat, 4> a11 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(p1 + 16);
        f0[0] = a00[0]; f0[1] = a00[1]; f0[2] = a00[2]; f0[3] = a00[3];
        f0[4] = a10[0]; f0[5] = a10[1]; f0[6] = a10[2]; f0[7] = a10[3];
        f1[0] = a01[0]; f1[1] = a01[1]; f1[2] = a01[2]; f1[3] = a01[3];
        f1[4] = a11[0]; f1[5] = a11[1]; f1[6] = a11[2]; f1[7] = a11[3];
    }

    template <int BKP, bool FULL>
    static QS_DEVICE QS_FORCEINLINE void sub_step_seq(
        thread ::qs_hooks::GemmGatherNaxTile<float, 2, 2>& Dtile,
        const device bfloat* xn,
        const threadgroup bfloat* ws,
        const int K,
        const short sgp_sm
    ) {
        ::qs_hooks::GemmGatherNaxTile<bfloat, 2, 2> Btile;
        if constexpr (FULL) {
            ::qs_hooks::GemmGatherNaxTile<bfloat, 2, 2> Atile;
            Atile.load_dev(xn, K);
            Btile.template load_tgp<bfloat, BKP, 1>(ws);
            ::qs_hooks::GemmGatherNaxOps::tile_matmad(
                Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{}
            );
        } else {
            Btile.template load_tgp<bfloat, BKP, 1>(ws);
            if (0 < sgp_sm) {
                ::qs_hooks::GemmGatherNaxTile<bfloat, 1, 2> Arow;
                Arow.load_dev_safe(xn, K, short2(32, sgp_sm));
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<0, 0>(), Dtile.template frag<0, 1>(), Arow.template frag<0, 0>(), metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<0, 0>(), Dtile.template frag<0, 1>(), Arow.template frag<0, 1>(), metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
            }
            if (16 < sgp_sm) {
                ::qs_hooks::GemmGatherNaxTile<bfloat, 1, 2> Arow;
                Arow.load_dev_safe(xn + size_t(16) * size_t(K), K, short2(32, sgp_sm - 16));
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<1, 0>(), Dtile.template frag<1, 1>(), Arow.template frag<0, 0>(), metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<1, 0>(), Dtile.template frag<1, 1>(), Arow.template frag<0, 1>(), metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
            }
        }
    }

    template <int BKP, bool FULL>
    static QS_DEVICE QS_FORCEINLINE void sub_step_map(
        thread ::qs_hooks::GemmGatherNaxTile<float, 2, 2>& Dtile,
        const device bfloat* xk,
        uint a00, uint a01, uint a10, uint a11,
        const threadgroup bfloat* ws,
        const short sgp_sm
    ) {
        ::qs_hooks::GemmGatherNaxTile<bfloat, 2, 2> Btile;
        if constexpr (FULL) {
            ::qs_hooks::GemmGatherNaxTile<bfloat, 2, 2> Atile;
            load_row_pair_from_off(Atile.template frag<0, 0>(), Atile.template frag<0, 1>(), xk, a00, a01);
            load_row_pair_from_off(Atile.template frag<1, 0>(), Atile.template frag<1, 1>(), xk, a10, a11);
            Btile.template load_tgp<bfloat, BKP, 1>(ws);
            ::qs_hooks::GemmGatherNaxOps::tile_matmad(
                Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{}
            );
        } else {
            const short2 sc = ::qs_hooks::GemmGatherBaseNaxFrag::get_coord();
            Btile.template load_tgp<bfloat, BKP, 1>(ws);
            if (0 < sgp_sm) {
                metal::vec<bfloat, 8> ar0, ar1;
                load_row_pair_from_off(ar0, ar1, xk, a00, a01);
                if (sc.y >= sgp_sm) {
                    ar0[0] = bfloat(0); ar0[1] = bfloat(0); ar0[2] = bfloat(0); ar0[3] = bfloat(0);
                    ar1[0] = bfloat(0); ar1[1] = bfloat(0); ar1[2] = bfloat(0); ar1[3] = bfloat(0);
                }
                if (8 + sc.y >= sgp_sm) {
                    ar0[4] = bfloat(0); ar0[5] = bfloat(0); ar0[6] = bfloat(0); ar0[7] = bfloat(0);
                    ar1[4] = bfloat(0); ar1[5] = bfloat(0); ar1[6] = bfloat(0); ar1[7] = bfloat(0);
                }
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<0, 0>(), Dtile.template frag<0, 1>(), ar0, metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<0, 0>(), Dtile.template frag<0, 1>(), ar1, metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
            }
            if (16 < sgp_sm) {
                metal::vec<bfloat, 8> ar0, ar1;
                load_row_pair_from_off(ar0, ar1, xk, a10, a11);
                if (16 + sc.y >= sgp_sm) {
                    ar0[0] = bfloat(0); ar0[1] = bfloat(0); ar0[2] = bfloat(0); ar0[3] = bfloat(0);
                    ar1[0] = bfloat(0); ar1[1] = bfloat(0); ar1[2] = bfloat(0); ar1[3] = bfloat(0);
                }
                if (24 + sc.y >= sgp_sm) {
                    ar0[4] = bfloat(0); ar0[5] = bfloat(0); ar0[6] = bfloat(0); ar0[7] = bfloat(0);
                    ar1[4] = bfloat(0); ar1[5] = bfloat(0); ar1[6] = bfloat(0); ar1[7] = bfloat(0);
                }
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<1, 0>(), Dtile.template frag<1, 1>(), ar0, metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
                ::qs_hooks::GemmGatherBaseNaxFrag::mma(Dtile.template frag<1, 0>(), Dtile.template frag<1, 1>(), ar1, metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
            }
        }
    }

    template <int BKP>
    static QS_DEVICE QS_FORCEINLINE void db_sub_step(
        thread ::qs_hooks::GemmGatherNaxTile<float, 2, 2>& D,
        const device bfloat* xs,
        const threadgroup bfloat* wb_kk,
        int k,
        short m_frags,
        uint x00, uint x01, uint x10, uint x11
    ) {
        ::qs_hooks::GemmGatherNaxTile<bfloat, 2, 2> Btile;
        Btile.template load_tgp<bfloat, BKP, 1>(wb_kk);
        if (0 < m_frags) {
            metal::vec<bfloat, 8> ar0, ar1;
            load_row_pair_from_off(ar0, ar1, xs + k, x00, x01);
            ::qs_hooks::GemmGatherBaseNaxFrag::mma(D.template frag<0, 0>(), D.template frag<0, 1>(), ar0, metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
            ::qs_hooks::GemmGatherBaseNaxFrag::mma(D.template frag<0, 0>(), D.template frag<0, 1>(), ar1, metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
        }
        if (1 < m_frags) {
            metal::vec<bfloat, 8> ar0, ar1;
            load_row_pair_from_off(ar0, ar1, xs + k, x10, x11);
            ::qs_hooks::GemmGatherBaseNaxFrag::mma(D.template frag<1, 0>(), D.template frag<1, 1>(), ar0, metal::bool_constant<false>{}, Btile.template frag<0, 0>(), Btile.template frag<1, 0>(), metal::bool_constant<true>{});
            ::qs_hooks::GemmGatherBaseNaxFrag::mma(D.template frag<1, 0>(), D.template frag<1, 1>(), ar1, metal::bool_constant<false>{}, Btile.template frag<0, 1>(), Btile.template frag<1, 1>(), metal::bool_constant<true>{});
        }
    }

    template <int kBK, int BKP, bool kPair, bool kAlignedM, typename LoaderT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_seg(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        thread LoaderT& loader,
        threadgroup bfloat* Ws,
        const threadgroup bfloat* ws,
        const device bfloat* xn,
        device bfloat* y_base,
        bool loads,
        bool row_live,
        bool sg_active,
        bool use_map,
        int K,
        int K_it,
        int k_remain,
        int N,
        int ldy,
        int row_start,
        uint32_t expert,
        short tm,
        short tn,
        short sgp_sm,
        short sgp_sn,
        uint a00, uint a01, uint a10, uint a11
    ) {
        ::qs_hooks::GemmGatherNaxTile<float, 2, 2> Dtile;
        Dtile.clear();

        for (int k = 0; k < K_it; k++) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (loads) {
                if (row_live) {
                    loader.fetch(k);
                    loader.store(Ws);
                } else {
                    loader.zero(Ws);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(disable)
            for (int kk1 = 0; kk1 < kBK; kk1 += 32) {
                if (sg_active) {
                    if (use_map) {
                        sub_step_map<BKP, kAlignedM>(Dtile, xn + kk1, a00, a01, a10, a11, ws + kk1, sgp_sm);
                    } else {
                        sub_step_seq<BKP, kAlignedM>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
                    }
                }
            }
            xn += kBK;
        }

        if (k_remain > 0) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (loads) {
                if (row_live) {
                    loader.fetch_tail(K_it, k_remain);
                    loader.store_words(Ws, k_remain);
                } else {
                    loader.zero(Ws);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            #pragma clang loop unroll(disable)
            for (int kk1 = 0; kk1 < k_remain; kk1 += 32) {
                if (sg_active) {
                    if (use_map) {
                        sub_step_map<BKP, kAlignedM>(Dtile, xn + kk1, a00, a01, a10, a11, ws + kk1, sgp_sm);
                    } else {
                        sub_step_seq<BKP, kAlignedM>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
                    }
                }
            }
        }

        if constexpr (kPair) {
            if (sg_active) {
                ::qs_hooks::GatherQmmShared::store_act<::qs_hooks::GemmGatherNaxTile<float, 2, 2>, 0>(
                    Dtile,
                    y_base + size_t(tm) * size_t(ldy) + size_t(tn / 2),
                    ldy,
                    int(sgp_sm),
                    reinterpret_cast<const device bfloat*>(b.qs__op_sigtab),
                    reinterpret_cast<const device bfloat*>(b.qs__op_gsc),
                    reinterpret_cast<const device bfloat*>(b.qs__op_usc),
                    expert,
                    b.qs__op_rw + row_start + int(tm),
                    b.qs__op_row_wt + row_start + int(tm),
                    tnx_fc_segdb_epi_mode,
                    tnx_fc_segdb_esc_mask,
                    uint(tnx_fc_segdb_weighted),
                    p.qs__op_limit_u32
                );
            }
        } else if (kAlignedM && sgp_sn == 32) {
            Dtile.store_dev(y_base + size_t(tm) * size_t(N) + size_t(tn), N);
        } else if (sg_active) {
            Dtile.store_dev_safe(y_base + size_t(tm) * size_t(N) + size_t(tn), N, short2(sgp_sn, sgp_sm));
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl L;
        constexpr int kSched = L::kSched;
        constexpr int kBK = L::kBK;
        constexpr int kBN = 64;
        constexpr int kWN = 2;
        constexpr short kSM = 32;
        constexpr short kSN = 32;
        constexpr int BKP = kBK + 8;
        constexpr int kTile = kBN * BKP;
        constexpr bool kPair = Binding::store_t::kPair;
        constexpr bool kIsFp4 = L::kIsFp4;
        constexpr int kBits = L::kBits;
        constexpr int kFp4Gs = L::kFp4Gs;
        constexpr int kLT = L::kLT;
        constexpr int kThreads = L::kThreads;

        uint4 desc;
        int y_col;
        const int N = int(p.qs__op_nw);
        const int K = int(p.qs__op_k_dim);
        if (!::qs_hooks::GatherQmmShared::tile_of<kBN>(
                b.qs__op_tiles, b.qs__op_tile_count[0],
                uint(QS_BLOCK_IDX_X()), uint(QS_BLOCK_IDX_Y()),
                N, tnx_fc_segdb_gx, desc, y_col))
        {
            return;
        }

        const uint sgid = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint lid = sgid * 32u + lane;
        const int row_start = int(desc.x);
        const uint32_t expert = desc.y;
        const int tile_rows = int(desc.z);

        const int K_w = (K * kBits) / 8;
        const int K_g = K >> int(tnx_fc_segdb_g_shift);
        const int K_it = K / kBK;
        const int half_n = N / 2;
        const int w_col = kPair ? (y_col / 2) : y_col;
        const int ldy = kPair ? half_n : N;
        int up_off = 0;
        if constexpr (kPair) {
            up_off = int(p.qs__op_up_off);
        }
        const size_t w_row = size_t(expert) * size_t(kPair ? (half_n + up_off) : N) + size_t(w_col);

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const device uint32_t* rmap = b.qs__op_rmap;
        const device uint8_t* w = reinterpret_cast<const device uint8_t*>(b.qs__op_w);
        const device uint8_t* up_w = w;
        if constexpr (kPair) {
            up_w = reinterpret_cast<const device uint8_t*>(b.qs__op_up_w);
        }
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        threadgroup bfloat* Ws = reinterpret_cast<threadgroup bfloat*>(smem_raw);

        typedef ::qs_hooks::GatherQmmTileLoader<kIsFp4, kBits, kFp4Gs, kBN, kBK, kLT, kPair> LoaderT;
        typename LoaderT::Q q_gate;
        typename LoaderT::Q q_up;
        if constexpr (kIsFp4) {
            q_gate = typename LoaderT::Q{ b.qs__op_scales };
            if constexpr (kPair) {
                q_up = typename LoaderT::Q{ b.qs__op_up_scales };
            } else {
                q_up = q_gate;
            }
        } else {
            q_gate = typename LoaderT::Q{
                reinterpret_cast<const device bfloat*>(b.qs__op_scales),
                reinterpret_cast<const device bfloat*>(b.qs__op_biases),
                tnx_fc_segdb_g_shift
            };
            if constexpr (kPair) {
                q_up = typename LoaderT::Q{
                    reinterpret_cast<const device bfloat*>(b.qs__op_up_scales),
                    reinterpret_cast<const device bfloat*>(b.qs__op_up_biases),
                    tnx_fc_segdb_g_shift
                };
            } else {
                q_up = q_gate;
            }
        }
        q_gate.advance(w_row * size_t(K_g));
        q_up.advance((w_row + size_t(up_off)) * size_t(K_g));
        LoaderT loader(w + w_row * size_t(K_w), up_w + (w_row + size_t(up_off)) * size_t(K_w), K, K_g, q_gate, q_up, lid);
        const bool loads = (kLT == kThreads) || (lid < uint(kLT));
        const bool use_map = tnx_fc_segdb_has_rmap;

        if constexpr (kSched == 1) {
            static_assert(kBK == 64, "db requires BK == 64");
            const int m0 = int(kSM) * int(sgid / uint(kWN));
            const int rows = metal::min(int(kSM), tile_rows - m0);
            const device bfloat* xs = use_map
                ? x
                : (x + size_t(row_start + metal::max(0, metal::min(m0, tile_rows - 1))) * size_t(K));

            const short2 sc = ::qs_hooks::GemmGatherBaseNaxFrag::get_coord();
            const int r_lim = metal::max(rows, 1) - 1;
            const int r00 = metal::min(int(sc.y), r_lim);
            const int r01 = metal::min(int(sc.y) + 8, r_lim);
            const int r10 = metal::min(16 + int(sc.y), r_lim);
            const int r11 = metal::min(24 + int(sc.y), r_lim);
            const uint x00 = use_map ? (rmap[row_start + metal::min(m0 + r00, tile_rows - 1)] * uint(K) + uint(sc.x)) : uint(r00 * K + int(sc.x));
            const uint x01 = use_map ? (rmap[row_start + metal::min(m0 + r01, tile_rows - 1)] * uint(K) + uint(sc.x)) : uint(r01 * K + int(sc.x));
            const uint x10 = use_map ? (rmap[row_start + metal::min(m0 + r10, tile_rows - 1)] * uint(K) + uint(sc.x)) : uint(r10 * K + int(sc.x));
            const uint x11 = use_map ? (rmap[row_start + metal::min(m0 + r11, tile_rows - 1)] * uint(K) + uint(sc.x)) : uint(r11 * K + int(sc.x));

            const short m_frags = (rows > 0) ? short((rows + 15) / 16) : short(0);
            const threadgroup bfloat* wsg = Ws + int(sgid % uint(kWN)) * int(kSN) * BKP;

            ::qs_hooks::GemmGatherNaxTile<float, 2, 2> D;
            D.clear();

            if (loads) {
                loader.fetch(0);
                loader.store(Ws);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int kb = 0; kb < K_it; kb++) {
                const bool more = (kb + 1 < K_it);
                if (more && loads) {
                    loader.fetch(kb + 1);
                }
                const threadgroup bfloat* wb = wsg + (kb & 1) * kTile;
                #pragma clang loop unroll(disable)
                for (int kk1 = 0; kk1 < kBK; kk1 += 32) {
                    db_sub_step<BKP>(D, xs, wb + kk1, kb * kBK + kk1, m_frags, x00, x01, x10, x11);
                }
                if (more && loads) {
                    loader.store(Ws + ((kb + 1) & 1) * kTile);
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            if constexpr (kPair) {
                if (rows > 0) {
                    ::qs_hooks::GatherQmmShared::store_act<::qs_hooks::GemmGatherNaxTile<float, 2, 2>, 0>(
                        D,
                        y + size_t(row_start + m0) * size_t(half_n) + size_t(w_col) + size_t((kSN / 2) * int(sgid % uint(kWN))),
                        half_n,
                        rows,
                        reinterpret_cast<const device bfloat*>(b.qs__op_sigtab),
                        reinterpret_cast<const device bfloat*>(b.qs__op_gsc),
                        reinterpret_cast<const device bfloat*>(b.qs__op_usc),
                        expert,
                        b.qs__op_rw + row_start + m0,
                        b.qs__op_row_wt + row_start + m0,
                        tnx_fc_segdb_epi_mode,
                        tnx_fc_segdb_esc_mask,
                        uint(tnx_fc_segdb_weighted),
                        p.qs__op_limit_u32
                    );
                }
            } else {
                device bfloat* yb = y + size_t(row_start + m0) * size_t(N) + size_t(y_col) + size_t(kSN * int(sgid % uint(kWN)));
                if (rows >= int(kSM)) {
                    D.store_dev_vec4(yb, N);
                } else if (rows > 0) {
                    D.store_dev_safe_vec4(yb, N, short2(kSN, short(rows)));
                }
            }
        } else {
            const short tgp_bn = short(metal::min(kBN, N - y_col));
            const int k_remain = K - K_it * kBK;
            const bool row_live = (loader.row < tgp_bn);

            const short tm = short(kSM * short(sgid / uint(kWN)));
            const short tn = short(kSN * short(sgid % uint(kWN)));
            const short sgp_sm = short(metal::min(int(kSM), metal::max(0, tile_rows - int(tm))));
            const short sgp_sn = short(metal::min(int(kSN), metal::max(0, N - (y_col + int(tn)))));
            const bool sg_active = (sgp_sm > 0);

            uint a00 = 0u, a01 = 0u, a10 = 0u, a11 = 0u;
            if (use_map) {
                const short2 sc = ::qs_hooks::GemmGatherBaseNaxFrag::get_coord();
                a00 = rmap[row_start + metal::min(int(tm) + int(sc.y), tile_rows - 1)] * uint(K) + uint(sc.x);
                a01 = rmap[row_start + metal::min(int(tm) + 8 + int(sc.y), tile_rows - 1)] * uint(K) + uint(sc.x);
                a10 = rmap[row_start + metal::min(int(tm) + 16 + int(sc.y), tile_rows - 1)] * uint(K) + uint(sc.x);
                a11 = rmap[row_start + metal::min(int(tm) + 24 + int(sc.y), tile_rows - 1)] * uint(K) + uint(sc.x);
            }

            const device bfloat* xn = use_map ? x : (x + size_t(row_start + int(tm)) * size_t(K));
            device bfloat* y_base = y + size_t(row_start) * size_t(ldy) + size_t(w_col);
            const threadgroup bfloat* ws = Ws + int(tn) * BKP;

            if (sgp_sm == kSM) {
                run_seg<kBK, BKP, kPair, true>(
                    b, p, loader, Ws, ws, xn, y_base, loads, row_live, sg_active, use_map,
                    K, K_it, k_remain, N, ldy, row_start, expert, tm, tn, sgp_sm, sgp_sn, a00, a01, a10, a11
                );
            } else {
                run_seg<kBK, BKP, kPair, false>(
                    b, p, loader, Ws, ws, xn, y_base, loads, row_live, sg_active, use_map,
                    K, K_it, k_remain, N, ldy, row_start, expert, tm, tn, sgp_sm, sgp_sn, a00, a01, a10, a11
                );
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

// ── Core 3: GatherQmmStagedCore (zero allocas, zero lambdas) ──

struct GatherQmmStagedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::Impl::kTgA
            ? qs_u32((Binding::in_t::Impl::kBN * (Binding::in_t::Impl::kBK + 8) +
                      Binding::in_t::Impl::kBM * (Binding::in_t::Impl::kBK + 8)) * 2)
            : qs_u32(2 * Binding::in_t::Impl::kBN * (Binding::in_t::Impl::kBK + 8) * 2);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int kAL, int kThreads, int AKP, int C>
    struct AlRec {
        static QS_DEVICE QS_FORCEINLINE void init(
            thread uint (&a_src)[kAL],
            uint lid, int tile_rows, int row_start, int KD, bool use_map, const device uint32_t* rmap
        ) {
            if constexpr (C < kAL) {
                const uint idx_a = lid + uint(C * kThreads);
                const int r = metal::min(int(idx_a >> 3), tile_rows - 1);
                a_src[C] = (use_map ? rmap[row_start + r] : uint(row_start + r)) * uint(KD) + ((idx_a & 7u) << 3);
                AlRec<kAL, kThreads, AKP, C + 1>::init(a_src, lid, tile_rows, row_start, KD, use_map, rmap);
            }
        }

        static QS_DEVICE QS_FORCEINLINE void fetch(
            thread metal::vec<bfloat, 8> (&a_raw)[kAL],
            const thread uint (&a_src)[kAL],
            const device bfloat* x,
            int k_off
        ) {
            if constexpr (C < kAL) {
                a_raw[C] = *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + a_src[C] + k_off);
                AlRec<kAL, kThreads, AKP, C + 1>::fetch(a_raw, a_src, x, k_off);
            }
        }

        static QS_DEVICE QS_FORCEINLINE void store(
            const thread metal::vec<bfloat, 8> (&a_raw)[kAL],
            threadgroup bfloat* As,
            uint lid
        ) {
            if constexpr (C < kAL) {
                const uint idx_a = lid + uint(C * kThreads);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 8>*>(As + int(idx_a >> 3) * AKP + int((idx_a & 7u) << 3)) = a_raw[C];
                AlRec<kAL, kThreads, AKP, C + 1>::store(a_raw, As, lid);
            }
        }
    };

    template <short TM, int AKP, short I>
    struct TgaLoadARec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread metal::vec<bfloat, 8> (&a_fr)[TM],
            const threadgroup bfloat* asg_s
        ) {
            if constexpr (I < TM) {
                const threadgroup bfloat* pa = asg_s + (int(I) * 16) * AKP;
                const metal::vec<bfloat, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(pa);
                const metal::vec<bfloat, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(pa + 8 * AKP);
                a_fr[I][0] = v0[0]; a_fr[I][1] = v0[1]; a_fr[I][2] = v0[2]; a_fr[I][3] = v0[3];
                a_fr[I][4] = v1[0]; a_fr[I][5] = v1[1]; a_fr[I][6] = v1[2]; a_fr[I][7] = v1[3];
                TgaLoadARec<TM, AKP, I + 1>::run(a_fr, asg_s);
            }
        }
    };

    template <short TM, short TN, short J, short I>
    struct TgaMmaRowsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& D,
            const thread metal::vec<bfloat, 8> (&a_fr)[TM],
            const thread metal::vec<bfloat, 8>& b0,
            const thread metal::vec<bfloat, 8>& b1,
            short m_frags
        ) {
            if constexpr (I < TM) {
                if (I < m_frags) {
                    ::qs_hooks::GemmGatherBaseNaxFrag::mma(
                        D.template frag<I, J>(),
                        D.template frag<I, J + 1>(),
                        a_fr[I],
                        metal::bool_constant<false>{},
                        b0,
                        b1,
                        metal::bool_constant<true>{}
                    );
                }
                TgaMmaRowsRec<TM, TN, J, I + 1>::run(D, a_fr, b0, b1, m_frags);
            }
        }
    };

    template <short TM, short TN, int BKP, short J>
    struct TgaStepNRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& D,
            const thread metal::vec<bfloat, 8> (&a_fr)[TM],
            const threadgroup bfloat* wsg_s,
            short m_frags
        ) {
            if constexpr (J < TN) {
                const threadgroup bfloat* p0 = wsg_s + (int(J) * 16) * BKP;
                const threadgroup bfloat* p1 = p0 + 16 * BKP;
                const metal::vec<bfloat, 4> u00 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0);
                const metal::vec<bfloat, 4> u01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0 + 8 * BKP);
                const metal::vec<bfloat, 4> u10 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1);
                const metal::vec<bfloat, 4> u11 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1 + 8 * BKP);
                metal::vec<bfloat, 8> b0;
                metal::vec<bfloat, 8> b1;
                b0[0] = u00[0]; b0[1] = u00[1]; b0[2] = u00[2]; b0[3] = u00[3];
                b0[4] = u01[0]; b0[5] = u01[1]; b0[6] = u01[2]; b0[7] = u01[3];
                b1[0] = u10[0]; b1[1] = u10[1]; b1[2] = u10[2]; b1[3] = u10[3];
                b1[4] = u11[0]; b1[5] = u11[1]; b1[6] = u11[2]; b1[7] = u11[3];
                TgaMmaRowsRec<TM, TN, J, 0>::run(D, a_fr, b0, b1, m_frags);
                TgaStepNRec<TM, TN, BKP, J + 2>::run(D, a_fr, wsg_s, m_frags);
            }
        }
    };

    template <short TM, short I>
    struct InitAOffRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread uint (&a_off)[TM * 2],
            int m0, int tile_rows, int row_start, int KD, bool use_map, const device uint32_t* rmap, short2 sc
        ) {
            if constexpr (I < TM) {
                const int r0 = metal::min(m0 + int(I) * 16 + int(sc.y), tile_rows - 1);
                const int r1 = metal::min(m0 + int(I) * 16 + 8 + int(sc.y), tile_rows - 1);
                a_off[I * 2 + 0] = (use_map ? rmap[row_start + r0] : uint(row_start + r0)) * uint(KD) + uint(sc.x);
                a_off[I * 2 + 1] = (use_map ? rmap[row_start + r1] : uint(row_start + r1)) * uint(KD) + uint(sc.x);
                InitAOffRec<TM, I + 1>::run(a_off, m0, tile_rows, row_start, KD, use_map, rmap, sc);
            }
        }
    };

    template <short TM, short KS, short I, short S>
    struct LoadAStagedRowRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread metal::vec<bfloat, 4> (&a)[KS * TM * 2],
            const device bfloat* x,
            const thread uint (&off)[TM * 2],
            int k
        ) {
            if constexpr (S < KS) {
                a[(S * TM + I) * 2 + 0] = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off[I * 2 + 0] + k + int(S) * 16);
                a[(S * TM + I) * 2 + 1] = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off[I * 2 + 1] + k + int(S) * 16);
                LoadAStagedRowRec<TM, KS, I, S + 1>::run(a, x, off, k);
            }
        }
    };

    template <short TM, short KS, short I, short S>
    struct LoadAStagedRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread metal::vec<bfloat, 4> (&a)[KS * TM * 2],
            const device bfloat* x,
            const thread uint (&off)[TM * 2],
            int k,
            short m_frags
        ) {
            if constexpr (I < TM) {
                if (I < m_frags) {
                    LoadAStagedRowRec<TM, KS, I, 0>::run(a, x, off, k);
                }
                LoadAStagedRec<TM, KS, I + 1, 0>::run(a, x, off, k, m_frags);
            }
        }
    };

    template <short N, short IDX>
    struct CopyVec4Rec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread metal::vec<bfloat, 4> (&dst)[N],
            const thread metal::vec<bfloat, 4> (&src)[N]
        ) {
            if constexpr (IDX < N) {
                dst[IDX] = src[IDX];
                CopyVec4Rec<N, IDX + 1>::run(dst, src);
            }
        }
    };

    template <short TM, short TN, short KS, short S, short J, short I>
    struct RegMmaRowsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& D,
            const thread metal::vec<bfloat, 4> (&a_cur)[KS * TM * 2],
            const thread metal::vec<bfloat, 8>& b0,
            const thread metal::vec<bfloat, 8>& b1,
            short m_frags
        ) {
            if constexpr (I < TM) {
                if (I < m_frags) {
                    const metal::vec<bfloat, 4> v0 = a_cur[(S * TM + I) * 2 + 0];
                    const metal::vec<bfloat, 4> v1 = a_cur[(S * TM + I) * 2 + 1];
                    metal::vec<bfloat, 8> a_vec;
                    a_vec[0] = v0[0]; a_vec[1] = v0[1]; a_vec[2] = v0[2]; a_vec[3] = v0[3];
                    a_vec[4] = v1[0]; a_vec[5] = v1[1]; a_vec[6] = v1[2]; a_vec[7] = v1[3];
                    ::qs_hooks::GemmGatherBaseNaxFrag::mma(
                        D.template frag<I, J>(),
                        D.template frag<I, J + 1>(),
                        a_vec,
                        metal::bool_constant<false>{},
                        b0,
                        b1,
                        metal::bool_constant<true>{}
                    );
                }
                RegMmaRowsRec<TM, TN, KS, S, J, I + 1>::run(D, a_cur, b0, b1, m_frags);
            }
        }
    };

    template <short TM, short TN, short KS, int BKP, short S, short J>
    struct RegStepNRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& D,
            const thread metal::vec<bfloat, 4> (&a_cur)[KS * TM * 2],
            const threadgroup bfloat* ws,
            short m_frags
        ) {
            if constexpr (J < TN) {
                const threadgroup bfloat* p0 = ws + (int(J) * 16) * BKP + int(S) * 16;
                const threadgroup bfloat* p1 = p0 + 16 * BKP;
                const metal::vec<bfloat, 4> u00 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0);
                const metal::vec<bfloat, 4> u01 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p0 + 8 * BKP);
                const metal::vec<bfloat, 4> u10 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1);
                const metal::vec<bfloat, 4> u11 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(p1 + 8 * BKP);
                metal::vec<bfloat, 8> b0;
                metal::vec<bfloat, 8> b1;
                b0[0] = u00[0]; b0[1] = u00[1]; b0[2] = u00[2]; b0[3] = u00[3];
                b0[4] = u01[0]; b0[5] = u01[1]; b0[6] = u01[2]; b0[7] = u01[3];
                b1[0] = u10[0]; b1[1] = u10[1]; b1[2] = u10[2]; b1[3] = u10[3];
                b1[4] = u11[0]; b1[5] = u11[1]; b1[6] = u11[2]; b1[7] = u11[3];
                RegMmaRowsRec<TM, TN, KS, S, J, 0>::run(D, a_cur, b0, b1, m_frags);
                RegStepNRec<TM, TN, KS, BKP, S, J + 2>::run(D, a_cur, ws, m_frags);
            }
        }
    };

    template <short TM, short TN, short KS, int BKP, short S>
    struct RegStepKRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread ::qs_hooks::GemmGatherNaxTile<float, TM, TN>& D,
            const thread metal::vec<bfloat, 4> (&a_cur)[KS * TM * 2],
            const threadgroup bfloat* ws,
            short m_frags
        ) {
            if constexpr (S < KS) {
                RegStepNRec<TM, TN, KS, BKP, S, 0>::run(D, a_cur, ws, m_frags);
                RegStepKRec<TM, TN, KS, BKP, S + 1>::run(D, a_cur, ws, m_frags);
            }
        }
    };

    template <typename DTile, short N_PAIRS, short P_PAIR>
    struct StoreActPairsRec {
        static QS_DEVICE QS_FORCEINLINE void run(
            thread const DTile& D,
            device bfloat* yb,
            int half_n,
            int rows,
            const device bfloat* sigtab,
            const device bfloat* gsc,
            const device bfloat* usc,
            uint expert,
            const device float* rw,
            const device float* row_wt,
            uint epi_mode,
            uint esc_mask,
            uint weighted,
            uint limit_u32
        ) {
            if constexpr (P_PAIR < N_PAIRS) {
                ::qs_hooks::GatherQmmShared::store_act<DTile, P_PAIR>(
                    D, yb + 16 * int(P_PAIR), half_n, rows, sigtab, gsc, usc, expert, rw, row_wt,
                    epi_mode, esc_mask, weighted, limit_u32
                );
                StoreActPairsRec<DTile, N_PAIRS, P_PAIR + 1>::run(
                    D, yb, half_n, rows, sigtab, gsc, usc, expert, rw, row_wt,
                    epi_mode, esc_mask, weighted, limit_u32
                );
            }
        }
    };
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl L;
        constexpr int BM = L::kBM;
        constexpr int WN = L::kWN;
        constexpr int BN = L::kBN;
        constexpr int BK = L::kBK;
        constexpr bool kTgA = L::kTgA;
        constexpr int kFp4Gs = L::kFp4Gs;
        constexpr int kThreads = L::kThreads;
        constexpr int SM = L::kSM;
        constexpr int SN = L::kSN;
        constexpr short TM = short(SM / 16);
        constexpr short TN = short(SN / 16);
        constexpr short KS = short(L::kKS);
        constexpr int BKP = BK + 8;
        constexpr int kTile = BN * BKP;
        constexpr bool kPair = Binding::store_t::kPair;

        const int NW = tnx_fc_staged_nw;
        const int KD = tnx_fc_staged_kd;
        uint4 desc;
        int y_col;
        if (!::qs_hooks::GatherQmmShared::tile_of<BN>(
                b.qs__op_tiles, b.qs__op_tile_count[0],
                uint(QS_BLOCK_IDX_X()), uint(QS_BLOCK_IDX_Y()),
                NW, tnx_fc_staged_gx, desc, y_col))
        {
            return;
        }

        const uint sgid = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint lid = sgid * 32u + lane;
        const int row_start = int(desc.x);
        const uint32_t expert = desc.y;
        const int tile_rows = int(desc.z);

        const int K_it = int(uint(KD) / uint(BK));
        const int K_w = int(uint(KD) >> 1);
        const int K_g = int(uint(KD) / uint(kFp4Gs));
        const int half_n = int(uint(NW) >> 1);
        const int w_col = kPair ? int(uint(y_col) >> 1) : y_col;
        int up_off = 0;
        if constexpr (kPair) {
            up_off = int(p.qs__op_up_off);
        }
        const size_t w_row = size_t(expert) * size_t(kPair ? (half_n + up_off) : NW) + size_t(w_col);

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const device uint32_t* rmap = b.qs__op_rmap;
        const device uint8_t* w = reinterpret_cast<const device uint8_t*>(b.qs__op_w);
        const device uint8_t* up_w = w;
        if constexpr (kPair) {
            up_w = reinterpret_cast<const device uint8_t*>(b.qs__op_up_w);
        }
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        threadgroup bfloat* Ws = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        const bool use_map = tnx_fc_staged_has_rmap;

        typedef ::qs_hooks::GatherQmmTileLoader<true, 4, kFp4Gs, BN, BK, kThreads, kPair> LoaderT;
        ::qs_hooks::GatherQmmFp4Q<kFp4Gs> q_gate{ b.qs__op_scales };
        ::qs_hooks::GatherQmmFp4Q<kFp4Gs> q_up{ b.qs__op_scales };
        if constexpr (kPair) {
            q_up = ::qs_hooks::GatherQmmFp4Q<kFp4Gs>{ b.qs__op_up_scales };
        }
        q_gate.advance(w_row * size_t(K_g));
        q_up.advance((w_row + size_t(up_off)) * size_t(K_g));
        LoaderT loader(w + w_row * size_t(K_w), up_w + (w_row + size_t(up_off)) * size_t(K_w), KD, K_g, q_gate, q_up, lid);

        const int m0 = SM * int(sgid / uint(WN));
        const int tn = SN * int(sgid % uint(WN));
        const int rows = metal::min(SM, tile_rows - m0);
        const short m_frags = (rows > 0) ? short((rows + 15) / 16) : short(0);
        const short2 sc = ::qs_hooks::GemmGatherBaseNaxFrag::get_coord();

        ::qs_hooks::GemmGatherNaxTile<float, TM, TN> D;
        D.clear();

        if constexpr (kTgA) {
            static_assert(BK == 64, "GatherQmmStagedCore tg_a requires BK == 64");
            constexpr int AKP = BK + 8;
            constexpr int kAL = (BM * (BK / 8)) / kThreads;
            static_assert(kAL >= 1 && kAL * kThreads == BM * (BK / 8), "whole activation chunks per thread");

            threadgroup bfloat* As = Ws + kTile;
            uint a_src[kAL];
            AlRec<kAL, kThreads, AKP, 0>::init(a_src, lid, tile_rows, row_start, KD, use_map, rmap);
            metal::vec<bfloat, 8> a_raw[kAL];

            loader.fetch(0);
            AlRec<kAL, kThreads, AKP, 0>::fetch(a_raw, a_src, x, 0);
            loader.store(Ws);
            AlRec<kAL, kThreads, AKP, 0>::store(a_raw, As, lid);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const threadgroup bfloat* wsg = Ws + (tn + int(sc.y)) * BKP + int(sc.x);
            const threadgroup bfloat* asg = As + (m0 + int(sc.y)) * AKP + int(sc.x);

            for (int kb = 0; kb < K_it; kb++) {
                const bool more = (kb + 1 < K_it);
                if (more) {
                    loader.fetch(kb + 1);
                    AlRec<kAL, kThreads, AKP, 0>::fetch(a_raw, a_src, x, (kb + 1) * BK);
                }
                if (m_frags > 0) {
                    #pragma clang loop unroll(disable)
                    for (short s = 0; s < KS; ++s) {
                        metal::vec<bfloat, 8> a_fr[TM];
                        TgaLoadARec<TM, AKP, 0>::run(a_fr, asg + int(s) * 16);
                        TgaStepNRec<TM, TN, BKP, 0>::run(D, a_fr, wsg + int(s) * 16, m_frags);
                    }
                }
                if (more) {
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    loader.store(Ws);
                    AlRec<kAL, kThreads, AKP, 0>::store(a_raw, As, lid);
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
        } else {
            uint a_off[TM * 2];
            InitAOffRec<TM, 0>::run(a_off, m0, tile_rows, row_start, KD, use_map, rmap, sc);

            metal::vec<bfloat, 4> a_cur[KS * TM * 2];
            loader.fetch(0);
            loader.store(Ws);
            LoadAStagedRec<TM, KS, 0, 0>::run(a_cur, x, a_off, 0, m_frags);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const threadgroup bfloat* wsg = Ws + (tn + int(sc.y)) * BKP + int(sc.x);

            for (int kb = 0; kb < K_it; kb++) {
                const bool more = (kb + 1 < K_it);
                if (more) {
                    loader.fetch(kb + 1);
                }
                metal::vec<bfloat, 4> a_next[KS * TM * 2];
                if (more) {
                    LoadAStagedRec<TM, KS, 0, 0>::run(a_next, x, a_off, (kb + 1) * BK, m_frags);
                }
                if (m_frags > 0) {
                    const threadgroup bfloat* ws = wsg + (kb & 1) * kTile;
                    RegStepKRec<TM, TN, KS, BKP, 0>::run(D, a_cur, ws, m_frags);
                }
                if (more) {
                    CopyVec4Rec<KS * TM * 2, 0>::run(a_cur, a_next);
                    loader.store(Ws + ((kb + 1) & 1) * kTile);
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
        }

        if (rows <= 0) return;

        if constexpr (kPair) {
            device bfloat* yb = y + size_t(row_start + m0) * size_t(half_n) + size_t(w_col) + size_t(tn / 2);
            StoreActPairsRec<::qs_hooks::GemmGatherNaxTile<float, TM, TN>, TN / 2, 0>::run(
                D, yb, half_n, rows,
                reinterpret_cast<const device bfloat*>(b.qs__op_sigtab),
                reinterpret_cast<const device bfloat*>(b.qs__op_gsc),
                reinterpret_cast<const device bfloat*>(b.qs__op_usc),
                expert,
                b.qs__op_rw + row_start + m0,
                b.qs__op_row_wt + row_start + m0,
                tnx_fc_staged_epi_mode,
                tnx_fc_staged_esc_mask,
                uint(tnx_fc_staged_weighted),
                p.qs__op_limit_u32
            );
        } else {
            (void)p;
            if (tnx_fc_staged_scat_k > 0u) {
                ::qs_hooks::GatherQmmShared::scat_store(
                    D, y, rmap, b.qs__op_ridx, expert, row_start + m0, rows, NW, y_col + tn, tnx_fc_staged_scat_k
                );
            } else {
                device bfloat* yb = y + size_t(row_start + m0) * size_t(NW) + size_t(y_col + tn);
                if (rows >= SM) {
                    D.store_dev_vec4(yb, NW);
                } else {
                    D.store_dev_safe_vec4(yb, NW, short2(SN, short(rows)));
                }
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GATHER_QMM_NAX_CORE_QKH_HPP
