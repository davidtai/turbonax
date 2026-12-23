// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Fused MoE Prologue Core (`MoeRotRouterGateCore`) and hooks.
//
// Matches verbatim `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 17`, `K = TNX_SUPPORTED_K_OUT`,
// `E = TNX_SUPPORTED_EXPERTS`, `XT = bfloat16`, `hint8_moe_rot_router_gate`) bit-for-bit (0-ULP):
//   - Grid: `(1 + E / 8, M, 1)` threadgroups, TG: `(256, 1, 1)` (8 simdgroups)
//   - `tg_x == 0`: fused H256 SplitMix64 sign-mask + FWHT256 (`X [M, K] bf16 -> X_ROT [M, K] bf16`,
//     sharing `Fwht256TransformHook` via `.in.epilogue` — ZERO duplicated butterfly!) +
//     shared_expert_gate dot (`X · W_SG -> SG_LOGIT [M] bf16` via `metal::fma`, `simd_sum`, 8-SG reduce)
//   - `tg_x >= 1`: Router GEMV (`X [M, K] bf16 @ W_R [K, E] bf16 -> R_LOGITS [M, E] bf16`,
//     8 cols per TG, 32 quarter-SGs across K with `x_tg[K]` SMEM + `red_r[256]`, 4x unrolled FMA)
//   - Zero stack allocas (`allocas = 0`), zero outlined helpers, `.mlx_safe`.
//
// Decomposed 4-stage KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t` mid      (`RotRouterGateInputLoader`): loads `x_in`, `w_r`, `w_sg`
//   2. `Binding::in_t` epilogue (`Fwht256TransformHook` from `fwht256_row_core.qkh.hpp`): FWHT256 + sign mask
//   3. `Binding::store_t` pro   (`RouterGateLogitsStoreHook`): stores `r_logits` and `sg_logit`
//   4. `Binding::store_t` leaf  (`XRotBf16Vec8Store`): stores 8 rotated BF16 elements to `x_rot` via `uint4`
//
// Requires `qs_kernel.h`, `SIGN_LUT_HEADER`, and `fwht256_row_core.qkh.hpp` (pulled automatically
// via `.in.epilogue` KGDAG dependency).

#ifndef QS_MOE_ROT_ROUTER_GATE_CORE_QKH_HPP
#define QS_MOE_ROT_ROUTER_GATE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif

static_assert(TNX_SUPPORTED_K_OUT > 0 && (TNX_SUPPORTED_K_OUT % 256) == 0 && TNX_SUPPORTED_K_OUT <= 4096,
              "MoeRotRouterGateCore requires K % 256 == 0 and K <= 4096");
static_assert(TNX_SUPPORTED_EXPERTS > 0 && (TNX_SUPPORTED_EXPERTS % 8) == 0,
              "MoeRotRouterGateCore requires E % 8 == 0");
static_assert(((TNX_SUPPORTED_K_OUT / 32) % 4) == 0,
              "MoeRotRouterGateCore requires K_CHUNK = K / 32 to be a multiple of 4");

namespace qs_hooks {

struct RotRouterGateInputLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR qs_u32 kE = TNX_SUPPORTED_EXPERTS;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_in[(size_t)ctx.row_idx * (size_t)kK + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x_and_wsg_8(
        QS_CONST_REF(Bindings) b,
        size_t x_row,
        size_t k_local,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1,
        thread metal::vec<bfloat, 4>& w0,
        thread metal::vec<bfloat, 4>& w1
    ) {
        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* wsg_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_w_sg);
        const uint4 xr = *reinterpret_cast<const device uint4*>(x_ptr + x_row + k_local);
        const uint4 wr = *reinterpret_cast<const device uint4*>(wsg_ptr + k_local);
        x0 = as_type<metal::vec<bfloat, 4>>(xr.xy);
        x1 = as_type<metal::vec<bfloat, 4>>(xr.zw);
        w0 = as_type<metal::vec<bfloat, 4>>(wr.xy);
        w1 = as_type<metal::vec<bfloat, 4>>(wr.zw);
    }

    template <qs_u32 K, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_x_row(
        QS_CONST_REF(Bindings) b,
        int m,
        uint tid,
        threadgroup bfloat* x_tg
    ) {
        const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + (size_t)m * (size_t)K;
        for (int kk = (int)tid * 8; kk < (int)K; kk += 256 * 8) {
            *reinterpret_cast<threadgroup uint4*>(x_tg + kk) =
                *reinterpret_cast<const device uint4*>(x_row + kk);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* wr_col_ptr(
        QS_CONST_REF(Bindings) b,
        int col_idx
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_r) + (size_t)col_idx;
    }
#endif
};

/// Chained `.store.prologue` hook storing router logits `[M, E]` and shared-gate logits `[M]`.
struct RouterGateLogitsStoreHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        if (ctx.col_idx < TNX_SUPPORTED_EXPERTS) {
            ctx.qs__op_r_logits[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_EXPERTS + (size_t)ctx.col_idx] =
                qs_f32_to_bf16_rne(v);
        }
        if (ctx.col_idx == 0) {
            ctx.qs__op_sg_logit[(size_t)ctx.row_idx] = qs_f32_to_bf16_rne(v);
        }
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_sg(
        QS_CONST_REF(Bindings) b,
        int m,
        float val
    ) {
        device bfloat* sg = reinterpret_cast<device bfloat*>(b.qs__op_sg_logit);
        sg[m] = bfloat(val);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rlogit(
        QS_CONST_REF(Bindings) b,
        int m,
        int e_dim,
        int col_idx,
        float val
    ) {
        device bfloat* rl = reinterpret_cast<device bfloat*>(b.qs__op_r_logits);
        rl[(size_t)m * (size_t)e_dim + (size_t)col_idx] = bfloat(val);
    }
#endif
};

/// Reusable `.store` leaf writing 8 rotated BF16 elements to `x_rot[m, k_local..k_local+8]`.
struct XRotBf16Vec8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_K_OUT + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_xrot_8(
        QS_CONST_REF(Bindings) b,
        size_t x_row,
        size_t k_local,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* xr = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        const metal::vec<bfloat, 4> o0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        const metal::vec<bfloat, 4> o1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        *reinterpret_cast<device uint4*>(xr + x_row + k_local) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_rrg_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Fwht256TransformHook fwht_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_rrg_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi fwht_t;
};

template <typename T>
struct qs_rrg_unwrap_store {
    typedef ::qs_hooks::RouterGateLogitsStoreHook logits_t;
    typedef T xrot_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_rrg_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Pro logits_t;
    typedef Mid xrot_t;
};

struct MoeRotRouterGateCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // x_tg[K] bfloat (K * 2 B) + red_r[256] float (1024 B)
        return (qs_u32)TNX_SUPPORTED_K_OUT * 2u + 1024u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_rrg_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_rrg_unwrap_in<typename Binding::in_t>::fwht_t FwhtHook;
        typedef typename qs_rrg_unwrap_store<typename Binding::store_t>::logits_t LogitsHook;
        typedef typename qs_rrg_unwrap_store<typename Binding::store_t>::xrot_t XRotStore;

        constexpr qs_u32 K = Loader::kK;
        constexpr qs_u32 E = Loader::kE;
        constexpr int NSG = 8;
        constexpr int NB = (int)(K / 256u);
        constexpr int MAX_C = (NB + NSG - 1) / NSG;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const int tg_x = (int)QS_BLOCK_IDX_X();
        const int m = (int)QS_BLOCK_IDX_Y();
        if (m >= (int)p.qs__op_m_rows) return;

        threadgroup bfloat* x_tg = reinterpret_cast<threadgroup bfloat*>(smem);
        threadgroup float* red_r = reinterpret_cast<threadgroup float*>(smem + K * 2u);

        if (tg_x == 0) {
            const size_t x_row = (size_t)m * (size_t)K;
            float sg_acc = 0.0f;
#pragma clang loop unroll(full)
            for (int c = 0; c < MAX_C; ++c) {
                const int blk = c * NSG + (int)sgid;
                if (blk < NB) {
                    const size_t k_local = (size_t)blk * 256u + (size_t)lane * 8u;
                    metal::vec<bfloat, 4> x0, x1, w0, w1;
                    Loader::load_x_and_wsg_8(b, x_row, k_local, x0, x1, w0, w1);

                    // Exact FMA accumulation order matching verbatim v1 (`x0[i], x1[i]` pairs).
                    float v0 = float(x0[0]), v4 = float(x1[0]);
                    sg_acc = metal::fma(v0, float(w0[0]), sg_acc);
                    sg_acc = metal::fma(v4, float(w1[0]), sg_acc);

                    float v1 = float(x0[1]), v5 = float(x1[1]);
                    sg_acc = metal::fma(v1, float(w0[1]), sg_acc);
                    sg_acc = metal::fma(v5, float(w1[1]), sg_acc);

                    float v2 = float(x0[2]), v6 = float(x1[2]);
                    sg_acc = metal::fma(v2, float(w0[2]), sg_acc);
                    sg_acc = metal::fma(v6, float(w1[2]), sg_acc);

                    float v3 = float(x0[3]), v7 = float(x1[3]);
                    sg_acc = metal::fma(v3, float(w0[3]), sg_acc);
                    sg_acc = metal::fma(v7, float(w1[3]), sg_acc);

                    FwhtHook::template apply_sign_mask8<(int)K>((int)k_local, v0, v1, v2, v3, v4, v5, v6, v7);
                    FwhtHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                    XRotStore::store_xrot_8(b, x_row, k_local, v0, v1, v2, v3, v4, v5, v6, v7);
                }
            }
            const float ss = metal::simd_sum(sg_acc);
            if (lane == 0u) red_r[sgid] = ss;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
#pragma clang loop unroll(full)
                for (int g = 0; g < NSG; ++g) tot += red_r[g];
                LogitsHook::store_sg(b, m, tot);
            }
        } else {
            Loader::template stage_x_row<K>(b, m, tid, x_tg);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const int col0 = (tg_x - 1) * 8;
            const uint qtr_sg = lane >> 3u;
            const uint col = lane & 7u;
            const uint slot_k = sgid * 4u + qtr_sg;
            constexpr int K_CHUNK = (int)K / (NSG * 4);
            const int k_start = (int)slot_k * K_CHUNK;
            const int k_end = k_start + K_CHUNK;
            const device bfloat* w_col = Loader::wr_col_ptr(b, col0 + (int)col);
            float acc = 0.0f;
            for (int k = k_start; k < k_end; k += 4) {
                acc = metal::fma(float(x_tg[k + 0]), float(w_col[(size_t)(k + 0) * (size_t)E]), acc);
                acc = metal::fma(float(x_tg[k + 1]), float(w_col[(size_t)(k + 1) * (size_t)E]), acc);
                acc = metal::fma(float(x_tg[k + 2]), float(w_col[(size_t)(k + 2) * (size_t)E]), acc);
                acc = metal::fma(float(x_tg[k + 3]), float(w_col[(size_t)(k + 3) * (size_t)E]), acc);
            }
            red_r[(int)slot_k * 8 + (int)col] = acc;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sgid == 0u && lane < 8u) {
                float sum = 0.0f;
#pragma clang loop unroll(full)
                for (int g = 0; g < NSG * 4; ++g) sum += red_r[g * 8 + (int)col];
                LogitsHook::store_rlogit(b, m, (int)E, col0 + (int)col, sum);
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ROT_ROUTER_GATE_CORE_QKH_HPP
