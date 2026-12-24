// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Coop B256 HINT8 MoE Stage-2 DET5 Row-Checked Core
// (`FUSED_MOE_MODE == 2, DET_I32_MODE == 5, DET5_ROWCHECK == 1`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal`:
//   - `L187`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=32, BM_IN=64, SUB_N=2`, `Stage2Bm32PolicyHook`)
//   - `L213`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=64, BM_IN=64, SUB_N=1`, `Stage2Bm64PolicyHook`)
//   Shared served config: `K_IN=512, N_OUT=2048, TOPK=8, SC_T=bf16, ORD_T=u32, BN_T=128, NSG_T=8,
//   OT_ROWS_T=32, OT_F16_T=0, TILE_X=1, EXPERT_PERSIST=0, COALESCE_TILES=0, TILE_PAIR_T=1,
//   DIRECT_SCATTER_T=0, N_REP_T=1, COMPACT_SMEM_T=0, KG2_OVERLAP_T=1`.
//
// SMEM layout (`OT_BYTES = 32 * 129 * 4 = 16,512 B`, non-overlapping `EP_META = BM * 8 B`):
//   Phase 1 (GEMM): `[0, BM*KG*4)` `xs_t`, `[BM*KG*4, (BM+BN)*KG*4)` `ws_t`, `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Phase 2 (Scatter): `[0, 16512)` `ot` (`32 x 129` f32), `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Total SMEM: `16,768 B` (`BM=32`) / `17,024 B` (`BM=64`), both `<= 32,768 B`.

#ifndef QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#endif

#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif
#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_TOPK
#error "TNX_SUPPORTED_TOPK must be defined by turbonax-fusion-gen from graphs.SUPPORTED_TOPK"
#endif
#ifndef TNX_COOP_S2_BM_IN
#error "TNX_COOP_S2_BM_IN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BM_IN"
#endif
#ifndef TNX_COOP_S2_BN
#error "TNX_COOP_S2_BN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BN"
#endif
#ifndef TNX_COOP_S2_NSG
#error "TNX_COOP_S2_NSG must be defined by turbonax-fusion-gen from graphs.COOP_S2_NSG"
#endif
#ifndef TNX_COOP_S2_OT_ROWS
#error "TNX_COOP_S2_OT_ROWS must be defined by turbonax-fusion-gen from graphs.COOP_S2_OT_ROWS"
#endif
#ifndef TNX_COOP_S2_FG
#error "TNX_COOP_S2_FG must be defined by turbonax-fusion-gen from graphs.COOP_S2_FG"
#endif
#ifndef TNX_COOP_S2_MAX_OVF
#error "TNX_COOP_S2_MAX_OVF must be defined by turbonax-fusion-gen from graphs.COOP_S2_MAX_OVF"
#endif

static_assert(TNX_COOP_S2_FG == 256, "Coop Stage-2 B256 requires FG == 256");
static_assert(TNX_SUPPORTED_INTER == 512, "Served Coop Stage-2 B256 KG2_OVERLAP requires K_IN == 512 (KG == 2)");
static_assert((TNX_SUPPORTED_K_OUT % TNX_COOP_S2_BN) == 0, "Served Coop Stage-2 B256 requires N_OUT % BN == 0");
static_assert(TNX_COOP_S2_BN == 128 && TNX_COOP_S2_NSG == 8 && TNX_COOP_S2_OT_ROWS == 32, "Served Coop Stage-2 B256 requires BN=128, NSG=8, OT_ROWS=32");
static_assert(TNX_COOP_S2_BM_IN == 64, "Served Coop Stage-2 B256 requires BM_IN=64");
static_assert(TNX_COOP_S2_MAX_OVF == 262144, "DET5 overflow log cap must be 262144");

namespace qs_hooks {

/// Swappable Stage-2 tile-height policy hooks (`L187` BM=32 / SUB_N=2, `L213` BM=64 / SUB_N=1).
struct Stage2Bm32PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
};

struct Stage2Bm64PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
};

/// Input loader for Coop Stage-2 DET5 B256 (`act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores`).
struct MoeCoopStage2Det5Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kKIn = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kNOut = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S2_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S2_NSG;
    QS_STATIC_CONSTEXPR int kOtRows = TNX_COOP_S2_OT_ROWS;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S2_FG;
};

/// Output store for Coop Stage-2 DET5 (`y [M, N_OUT] i32`, `ovf_idx [262144] u32`, `ovf_val [262144] i32`, `ovf_cnt [1] u32`).
struct MoeCoopStage2Det5Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device metal::atomic_int* y_atomic_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device metal::atomic_int*>(b.qs__op_y);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void det5_atomic_scatter(
        QS_CONST_REF(Bindings) b,
        device metal::atomic_int* y_ptr,
        float fv,
        bool hover
    ) {
        // Bit-level overflow/NaN check: |fv| >= 32.0f (0x42000000), ±Inf (0x7F800000), or NaN (> 0x7F800000).
        // Immune to -fmetal-math-mode=fast / -ffinite-math-only folding of metal::isnan().
        const uint fv_abs_bits = as_type<uint>(fv) & 0x7FFFFFFFu;
        const bool is_nan = fv_abs_bits > 0x7F800000u;
        const bool is_ovf = hover || (fv_abs_bits >= 0x42000000u);
        if (!metal::simd_any(is_ovf)) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (!is_ovf) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (hover || is_nan) {
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            metal::atomic_fetch_or_explicit(&ovf_cnt[0], 0x80000000u, metal::memory_order_relaxed);
        } else {
            const size_t idx = size_t(reinterpret_cast<const device int*>(y_ptr) - reinterpret_cast<const device int*>(b.qs__op_y));
            const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
            const int hi = int(metal::trunc(fc * 0.03125f));
            const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
            metal::atomic_fetch_add_explicit(y_ptr, lo, metal::memory_order_relaxed);
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            const uint pos = metal::atomic_fetch_add_explicit(&ovf_cnt[0], 1u, metal::memory_order_relaxed);
            if (pos < uint(TNX_COOP_S2_MAX_OVF)) {
                device metal::atomic_uint* ovf_idx = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_idx);
                device metal::atomic_int* ovf_val = reinterpret_cast<device metal::atomic_int*>(b.qs__op_ovf_val);
                metal::atomic_store_explicit(&ovf_idx[pos], uint(idx), metal::memory_order_relaxed);
                metal::atomic_store_explicit(&ovf_val[pos], hi, metal::memory_order_relaxed);
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_coop_s2_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage2Bm64PolicyHook bm_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_coop_s2_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi bm_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without unintended outlining).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_coop_s2_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

#endif // __METAL_VERSION__ >= 400

/// Composable Prefill Coop B256 Stage-2 DET5 Row-Checked Core (`L187` BM=32, `L213` BM=64).
struct MoeCoopStage2Det5B256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr int BM = qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t::kBM;
        constexpr int OTP = TNX_COOP_S2_BN + 1;
        constexpr int OT_BYTES = TNX_COOP_S2_OT_ROWS * OTP * 4;
        return qs_u32(OT_BYTES + BM * 8);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t BmHook;
        typedef typename Binding::store_t Store;

        constexpr int K_IN = Loader::kKIn;
        constexpr int N_OUT = Loader::kNOut;
        constexpr int TOPK = Loader::kTopK;
        constexpr int BM = BmHook::kBM;
        constexpr int SUB_N = BmHook::kSubN;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int KG = K_IN / FG;
        constexpr int CAP = (BM * BN) / NT;
        constexpr int OT_ROWS = Loader::kOtRows;
        constexpr int OTP = BN + 1;
        constexpr int OT_BYTES = OT_ROWS * OTP * 4;
        constexpr int META_OFF = OT_BYTES;
        constexpr int SMEM = OT_BYTES + BM * 8;
        constexpr int C_SC = (BM + BN) * KG * 4;
        constexpr int ROWS_PER_SG = OT_ROWS / NSG;

        static_assert(KG == 2 && BM <= NT && BN <= NT, "Served Coop Stage-2 B256 requires KG=2, BM<=NT, BN<=NT");
        static_assert(OT_BYTES >= C_SC && SMEM <= 32768, "Invalid Coop Stage-2 B256 SMEM layout");
        static_assert(NSG < OT_ROWS && (OT_ROWS % NSG) == 0 && (BN % 32) == 0, "Invalid Coop Stage-2 scatter geometry");
        static_assert(BM == 32 || BM == 64, "Served Coop Stage-2 B256 supports BM in {32, 64}");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;
        const uint tc = b.qs__op_tcount[0];
        const uint tile_raw = qs_tgid3.x;
        const int n_blk = int(qs_tgid3.y);
        if (n_blk * BN >= N_OUT) return;
        const uint r_hi = tc * uint(SUB_N);
        if (tile_raw >= r_hi) return;

        const int m_rows = int(p.qs__op_total_pairs / uint(TOPK));
        const size_t xs_rows = size_t(p.qs__op_total_pairs);

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* ws_t = xs_t + BM * KG;
        threadgroup int* tok_t = reinterpret_cast<threadgroup int*>(smem + META_OFF);
        threadgroup float* wt_t = reinterpret_cast<threadgroup float*>(smem + META_OFF + BM * 4);

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;

        bool hover = false;
        auto cT = op_m.template get_destination_cooperative_tensor<
            decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_act_q), metal::dextents<int32_t, 2>(K_IN, BM), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BM>(0, 0)),
            decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_w_dn), metal::dextents<int32_t, 2>(K_IN, BN), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BN>(0, 0)),
            int>();
        const ulong hm = qs_coop_s2_held_mask<CAP>(cT, hover);
        const bool hfull = (hm == TNX_FULL_MASK(CAP));

        const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
        const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
        const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
        const int row_start = int(td.x) + sub_off;
        const uint ex = td.y;
        const int tile_rows = metal::min(BM, int(td.z + td.w) - sub_off);
        if (tile_rows <= 0) return;

        if (int(tid) < BM * 2) {
            const int g = int(tid) / BM;
            const int xr_raw = int(tid) % BM;
            const int xr = metal::min(xr_raw, tile_rows - 1);
            xs_t[g * BM + xr_raw] = b.qs__op_act_s[size_t(g) * xs_rows + size_t(row_start + xr)];
        }
        if (int(tid) < tile_rows) {
            const int orig_pair = int(b.qs__op_order[row_start + int(tid)]);
            tok_t[tid] = orig_pair / TOPK;
            const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
            wt_t[tid] = float(scores[orig_pair]);
        }

        const int n0 = n_blk * BN;
        if (int(tid) < BN) {
            const float2 wv = *reinterpret_cast<const device float2*>(
                b.qs__op_ws_dn + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
            ws_t[tid] = wv.x;
            ws_t[BN + tid] = wv.y;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        mat_i8_t tX(
            const_cast<device int8_t*>(b.qs__op_act_q) + size_t(row_start) * size_t(K_IN),
            metal::dextents<int32_t, 2>(K_IN, tile_rows),
            metal::array<int32_t, 2>({1, K_IN}));
        mat_i8_t tW(
            const_cast<device int8_t*>(b.qs__op_w_dn) + (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(K_IN),
            metal::dextents<int32_t, 2>(K_IN, BN),
            metal::array<int32_t, 2>({1, K_IN}));

        float acc[CAP];
        {
            auto sa0 = tX.template slice<FG, BM>(0, 0);
            auto sb0 = tW.template slice<FG, BN>(0, 0);
            auto sa1 = tX.template slice<FG, BM>(FG, 0);
            auto sb1 = tW.template slice<FG, BN>(FG, 0);
            auto cT1 = cT;
            op_m.run(sa0, sb0, cT);
            op_m.run(sa1, sb1, cT1);
            const threadgroup float* xsg0 = xs_t;
            const threadgroup float* wsg0 = ws_t;
            const threadgroup float* xsg1 = xs_t + BM;
            const threadgroup float* wsg1 = ws_t + BN;
            if (hfull) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                    acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                    acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
        device metal::atomic_int* y_base_all = Store::y_atomic_ptr(b);

#pragma clang loop unroll(full)
        for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
            if (OT_ROWS * h < tile_rows) {
                if (h > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        const int r = r_c - OT_ROWS * h;
                        if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        const int r = r_c - OT_ROWS * h;
                        if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
                for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
                    const int lr = row_base + r_sub;
                    const int row = OT_ROWS * h + lr;
                    if (row < tile_rows) {
                        const int tok = tok_t[row];
                        if (tok >= 0 && tok < m_rows) {
                            const float w_row = wt_t[row];
                            const threadgroup float* ot_row = ot + lr * OTP + int(lane);
                            device metal::atomic_int* y_ptr = y_base_all + size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane);
                            const float v0 = ot_row[0] * w_row;
                            const float v1 = ot_row[32] * w_row;
                            const float v2 = ot_row[64] * w_row;
                            const float v3 = ot_row[96] * w_row;
                            const uint b0 = as_type<uint>(v0) & 0x7FFFFFFFu;
                            const uint b1 = as_type<uint>(v1) & 0x7FFFFFFFu;
                            const uint b2 = as_type<uint>(v2) & 0x7FFFFFFFu;
                            const uint b3 = as_type<uint>(v3) & 0x7FFFFFFFu;
                            const uint bmax = metal::max(metal::max(b0, b1), metal::max(b2, b3));
                            const bool any_ovf = hover || (bmax >= 0x42000000u);
                            if (!metal::simd_any(any_ovf)) {
                                if (!hover) {
                                    metal::atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), metal::memory_order_relaxed);
                                }
                            } else {
                                Store::det5_atomic_scatter(b, &y_ptr[0], v0, hover);
                                Store::det5_atomic_scatter(b, &y_ptr[32], v1, hover);
                                Store::det5_atomic_scatter(b, &y_ptr[64], v2, hover);
                                Store::det5_atomic_scatter(b, &y_ptr[96], v3, hover);
                            }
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

} // namespace qs_cores

#endif // QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP
