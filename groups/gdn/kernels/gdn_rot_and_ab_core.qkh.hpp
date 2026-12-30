// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Prologue Core (`GdnRotAndAbCore`) and swappable hooks.
//
// Fused GDN decode/verify prologue (`M = 1..512`, `K = 2048`, `HV = 32`):
//   - `tg_x == 0`: SplitMix64 sign flip + 256-point FWHT rotation `X [M, K] -> X_ROT [M, K]`
//   - `tg_x >= 1`: joined `a`/`b` GEMV `X [M, K] @ W_AB [K, 2*HV] -> A_OUT [1, M, HV], B_OUT [1, M, HV]`
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 5`,
// `tnx_gdn_rot_and_ab`, `K=2048, HV=32, ROT_T=bfloat16`). Strictly zero private stack allocas
// (8 scalar SSA lanes `v0..v7` in the FWHT branch).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`GdnRotAbBf16Loader`): loads `x` and `w_ab`
//   - `Binding::store_t` (`GdnRotAbBf16Store`): writes `x_rot`, `a_out`, `b_out`
//
// Grid: `(1 + (2 * HV) / 16, M, 1)` = `(5, M, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_GDN_ROT_AND_AB_CORE_QKH_HPP
#define QS_GDN_ROT_AND_AB_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_ROT_K) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_FWHT_BLOCK) || !defined(TNX_GDN_ROT_SMEM_BYTES)
#error "TNX_GDN_{ROT_K,HV,FWHT_BLOCK,ROT_SMEM_BYTES} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_ROT_K >= 256 && (TNX_GDN_ROT_K % 256) == 0 && TNX_GDN_ROT_K <= 4096, "GdnRotAndAbCore requires K in [256, 4096] and K % 256 == 0");
static_assert(TNX_GDN_HV >= 8 && (TNX_GDN_HV % 8) == 0, "GdnRotAndAbCore requires HV >= 8 and HV % 8 == 0");
static_assert(((TNX_GDN_ROT_K / 16) % 4) == 0, "GdnRotAndAbCore requires K_CHUNK % 4 == 0");
static_assert(TNX_GDN_FWHT_BLOCK == 256, "GdnRotAndAbCore requires FWHT_BLOCK == 256");

namespace qs_hooks {

struct GdnRotAbBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kParityAb = false;
    QS_STATIC_CONSTEXPR bool kAbOnly = false;
    QS_STATIC_CONSTEXPR int kK = TNX_GDN_ROT_K;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)kK + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadX8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        x0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off);
        x1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off + 4u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* wAbColPtr(
        QS_CONST_REF(Bindings) b,
        int gcol
    ) {
        const device bfloat* w_ab = reinterpret_cast<const device bfloat*>(b.qs__op_w_ab);
        return w_ab + size_t(gcol);
    }
#endif
};

/// Parity-exact loader selecting the 128-chunk balanced binary-tree A/B reduction shared 0-ULP
/// with `GdnVerify1DispCore` (`N_K_SG=8` for `TL=2..4`, `N_K_SG=4` for `TL=5..8`).
struct GdnRotAbParityBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kParityAb = true;
    QS_STATIC_CONSTEXPR bool kAbOnly = false;
    QS_STATIC_CONSTEXPR int kK = TNX_GDN_ROT_K;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return GdnRotAbBf16Loader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadX8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1
    ) {
        GdnRotAbBf16Loader::loadX8(b, off, x0, x1);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* wAbColPtr(
        QS_CONST_REF(Bindings) b,
        int gcol
    ) {
        return GdnRotAbBf16Loader::wAbColPtr(b, gcol);
    }
#endif
};

/// AB-only parity loader: runs only the 128-chunk balanced binary-tree A/B body of
/// `GdnRotAndAbCore` on `grid = (4, M, 1)` concurrently alongside inline-FWHT `in_proj_qkvz`.
struct GdnAbOnlyParityBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kParityAb = true;
    QS_STATIC_CONSTEXPR bool kAbOnly = true;
    QS_STATIC_CONSTEXPR int kK = TNX_GDN_ROT_K;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return GdnRotAbBf16Loader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadX8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        thread metal::vec<bfloat, 4>& x0,
        thread metal::vec<bfloat, 4>& x1
    ) {
        GdnRotAbBf16Loader::loadX8(b, off, x0, x1);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* wAbColPtr(
        QS_CONST_REF(Bindings) b,
        int gcol
    ) {
        return GdnRotAbBf16Loader::wAbColPtr(b, gcol);
    }
#endif
};

struct GdnRotAbBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeRot8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + off) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + off + 4u) =
            metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeAb(
        QS_CONST_REF(Bindings) b,
        int m,
        int gcol,
        int hv,
        float sum
    ) {
        if (gcol < hv) {
            device bfloat* a_out = reinterpret_cast<device bfloat*>(b.qs__op_a_out);
            a_out[size_t(m) * size_t(hv) + size_t(gcol)] = bfloat(sum);
        } else {
            device bfloat* b_out = reinterpret_cast<device bfloat*>(b.qs__op_b_out);
            b_out[size_t(m) * size_t(hv) + size_t(gcol - hv)] = bfloat(sum);
        }
    }
#endif
};

struct GdnAbOnlyBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_a_out[(size_t)ctx.row_idx * (size_t)TNX_GDN_HV + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeAb(
        QS_CONST_REF(Bindings) b,
        int m,
        int gcol,
        int hv,
        float sum
    ) {
        GdnRotAbBf16Store::storeAb(b, m, gcol, hv, sum);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_rotab_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_rotab_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnRotAndAbCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return TNX_GDN_ROT_SMEM_BYTES;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t InLoader;
        typedef typename qs_gdn_rotab_unwrap_store<typename Binding::store_t>::type Store;
        (void)p;

        constexpr int K = InLoader::kK;
        constexpr int HV = InLoader::kHv;
        constexpr int NSG = 8;
        constexpr int NB = K / TNX_GDN_FWHT_BLOCK;
        constexpr int MAX_C = (NB + NSG - 1) / NSG;
        static_assert(size_t(K) * sizeof(bfloat) + 8u * 2u * 16u * sizeof(float) <= TNX_GDN_ROT_SMEM_BYTES, "GdnRotAndAbCore smem overflow");

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const int tg_x = (int)QS_BLOCK_IDX_X();
        const int m = (int)QS_BLOCK_IDX_Y();

        threadgroup bfloat* const x_tg = reinterpret_cast<threadgroup bfloat*>(qs__tg_smem);
        threadgroup float* const red_ab = reinterpret_cast<threadgroup float*>(qs__tg_smem + size_t(K) * sizeof(bfloat));

        if constexpr (InLoader::kAbOnly) {
            const size_t x_row = size_t(m) * size_t(K);
            for (int kk = int(tid) * 8; kk < K; kk += 256 * 8) {
                metal::vec<bfloat, 4> x0, x1;
                InLoader::loadX8(b, x_row + size_t(kk), x0, x1);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_tg + kk) = x0;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_tg + kk + 4) = x1;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const int col0 = tg_x * 16;
            const uint half_sg = lane >> 4;
            const uint col = lane & 15u;
            const uint slot_k = sgid * 2u + half_sg;
            constexpr int K_CHUNK = K / (NSG * 2);
            const int k_start = int(slot_k) * K_CHUNK;
            const int w_stride = 2 * HV;
            const device bfloat* w_col = InLoader::wAbColPtr(b, col0 + int(col));
            constexpr int SUB_CHUNK = K_CHUNK / 8; // 16 for K=2048 (128 chunks across K)
            static_assert((K_CHUNK % 8) == 0 && (SUB_CHUNK % 4) == 0, "GdnAbOnlyParityBf16Loader requires K % 512 == 0");
            auto run_sub = [&](int base_k) __attribute__((always_inline)) -> float {
                float a = 0.0f;
                for (int k = base_k; k < base_k + SUB_CHUNK; k += 4) {
                    a = metal::fma(float(x_tg[k + 0]), float(w_col[size_t(k + 0) * size_t(w_stride)]), a);
                    a = metal::fma(float(x_tg[k + 1]), float(w_col[size_t(k + 1) * size_t(w_stride)]), a);
                    a = metal::fma(float(x_tg[k + 2]), float(w_col[size_t(k + 2) * size_t(w_stride)]), a);
                    a = metal::fma(float(x_tg[k + 3]), float(w_col[size_t(k + 3) * size_t(w_stride)]), a);
                }
                return a;
            };
            const float c0 = run_sub(k_start + 0 * SUB_CHUNK);
            const float c1 = run_sub(k_start + 1 * SUB_CHUNK);
            const float c2 = run_sub(k_start + 2 * SUB_CHUNK);
            const float c3 = run_sub(k_start + 3 * SUB_CHUNK);
            const float c4 = run_sub(k_start + 4 * SUB_CHUNK);
            const float c5 = run_sub(k_start + 5 * SUB_CHUNK);
            const float c6 = run_sub(k_start + 6 * SUB_CHUNK);
            const float c7 = run_sub(k_start + 7 * SUB_CHUNK);
            float r_sum;
            {
#pragma clang fp reassociate(off)
                const float p0 = c0 + c1;
                const float p1 = c2 + c3;
                const float p2 = c4 + c5;
                const float p3 = c6 + c7;
                r_sum = (p0 + p1) + (p2 + p3);
            }
            red_ab[int(slot_k) * 16 + int(col)] = r_sum;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sgid == 0u && lane < 16u) {
                float sum;
                {
#pragma clang fp reassociate(off)
                    const float s0 = red_ab[0 * 16 + int(col)] + red_ab[1 * 16 + int(col)];
                    const float s1 = red_ab[2 * 16 + int(col)] + red_ab[3 * 16 + int(col)];
                    const float s2 = red_ab[4 * 16 + int(col)] + red_ab[5 * 16 + int(col)];
                    const float s3 = red_ab[6 * 16 + int(col)] + red_ab[7 * 16 + int(col)];
                    const float s4 = red_ab[8 * 16 + int(col)] + red_ab[9 * 16 + int(col)];
                    const float s5 = red_ab[10 * 16 + int(col)] + red_ab[11 * 16 + int(col)];
                    const float s6 = red_ab[12 * 16 + int(col)] + red_ab[13 * 16 + int(col)];
                    const float s7 = red_ab[14 * 16 + int(col)] + red_ab[15 * 16 + int(col)];
                    const float u0 = s0 + s1;
                    const float u1 = s2 + s3;
                    const float u2 = s4 + s5;
                    const float u3 = s6 + s7;
                    sum = (u0 + u1) + (u2 + u3);
                }
                Store::storeAb(b, m, col0 + int(col), HV, sum);
            }
        } else if (tg_x == 0) {
            const size_t x_row = size_t(m) * size_t(K);
#pragma clang loop unroll(full)
            for (int c = 0; c < MAX_C; ++c) {
                const int blk = c * NSG + int(sgid);
                if (blk < NB) {
                    const size_t k_local = size_t(blk) * 256u + size_t(lane) * 8u;
                    metal::vec<bfloat, 4> x0, x1;
                    InLoader::loadX8(b, x_row + k_local, x0, x1);
                    const uint smask = tnx_sign_mask8(k_local);

                    float v0 = (((smask >> 0u) & 1u) != 0u) ? -float(x0[0]) : float(x0[0]);
                    float v1 = (((smask >> 1u) & 1u) != 0u) ? -float(x0[1]) : float(x0[1]);
                    float v2 = (((smask >> 2u) & 1u) != 0u) ? -float(x0[2]) : float(x0[2]);
                    float v3 = (((smask >> 3u) & 1u) != 0u) ? -float(x0[3]) : float(x0[3]);
                    float v4 = (((smask >> 4u) & 1u) != 0u) ? -float(x1[0]) : float(x1[0]);
                    float v5 = (((smask >> 5u) & 1u) != 0u) ? -float(x1[1]) : float(x1[1]);
                    float v6 = (((smask >> 6u) & 1u) != 0u) ? -float(x1[2]) : float(x1[2]);
                    float v7 = (((smask >> 7u) & 1u) != 0u) ? -float(x1[3]) : float(x1[3]);

                    // Exact TNX_FWHT256: 3 local radix-2 stages + 5 simdgroup shuffle stages + * 0.0625f
                    {
                        const float t0 = v0 + v1; const float t1 = v0 - v1;
                        const float t2 = v2 + v3; const float t3 = v2 - v3;
                        const float t4 = v4 + v5; const float t5 = v4 - v5;
                        const float t6 = v6 + v7; const float t7 = v6 - v7;
                        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                        v4 = t4; v5 = t5; v6 = t6; v7 = t7;
                    }
                    {
                        const float t0 = v0 + v2; const float t2 = v0 - v2;
                        const float t1 = v1 + v3; const float t3 = v1 - v3;
                        const float t4 = v4 + v6; const float t6 = v4 - v6;
                        const float t5 = v5 + v7; const float t7 = v5 - v7;
                        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                        v4 = t4; v5 = t5; v6 = t6; v7 = t7;
                    }
                    {
                        const float t0 = v0 + v4; const float t4 = v0 - v4;
                        const float t1 = v1 + v5; const float t5 = v1 - v5;
                        const float t2 = v2 + v6; const float t6 = v2 - v6;
                        const float t3 = v3 + v7; const float t7 = v3 - v7;
                        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
                        v4 = t4; v5 = t5; v6 = t6; v7 = t7;
                    }
                    auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
                        const bool hi = (lane & uint(lb)) != 0u;
                        const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
                        const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
                        const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
                        const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
                        const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
                        const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
                        const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
                        const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
                    };
                    shuf_stage(1u);
                    shuf_stage(2u);
                    shuf_stage(4u);
                    shuf_stage(8u);
                    shuf_stage(16u);

                    v0 *= 0.0625f;
                    v1 *= 0.0625f;
                    v2 *= 0.0625f;
                    v3 *= 0.0625f;
                    v4 *= 0.0625f;
                    v5 *= 0.0625f;
                    v6 *= 0.0625f;
                    v7 *= 0.0625f;

                    Store::storeRot8(b, x_row + k_local, v0, v1, v2, v3, v4, v5, v6, v7);
                }
            }
        } else {
            const size_t x_row = size_t(m) * size_t(K);
            for (int kk = int(tid) * 8; kk < K; kk += 256 * 8) {
                metal::vec<bfloat, 4> x0, x1;
                InLoader::loadX8(b, x_row + size_t(kk), x0, x1);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_tg + kk) = x0;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_tg + kk + 4) = x1;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const int col0 = (tg_x - 1) * 16;
            const uint half_sg = lane >> 4;
            const uint col = lane & 15u;
            const uint slot_k = sgid * 2u + half_sg;
            constexpr int K_CHUNK = K / (NSG * 2);
            const int k_start = int(slot_k) * K_CHUNK;
            const int k_end = k_start + K_CHUNK;
            const int w_stride = 2 * HV;
            const device bfloat* w_col = InLoader::wAbColPtr(b, col0 + int(col));
            if constexpr (InLoader::kParityAb) {
                constexpr int SUB_CHUNK = K_CHUNK / 8; // 16 for K=2048 (128 chunks across K)
                static_assert((K_CHUNK % 8) == 0 && (SUB_CHUNK % 4) == 0, "GdnRotAbParityBf16Loader requires K % 512 == 0");
                auto run_sub = [&](int base_k) __attribute__((always_inline)) -> float {
                    float a = 0.0f;
                    for (int k = base_k; k < base_k + SUB_CHUNK; k += 4) {
                        a = metal::fma(float(x_tg[k + 0]), float(w_col[size_t(k + 0) * size_t(w_stride)]), a);
                        a = metal::fma(float(x_tg[k + 1]), float(w_col[size_t(k + 1) * size_t(w_stride)]), a);
                        a = metal::fma(float(x_tg[k + 2]), float(w_col[size_t(k + 2) * size_t(w_stride)]), a);
                        a = metal::fma(float(x_tg[k + 3]), float(w_col[size_t(k + 3) * size_t(w_stride)]), a);
                    }
                    return a;
                };
                const float c0 = run_sub(k_start + 0 * SUB_CHUNK);
                const float c1 = run_sub(k_start + 1 * SUB_CHUNK);
                const float c2 = run_sub(k_start + 2 * SUB_CHUNK);
                const float c3 = run_sub(k_start + 3 * SUB_CHUNK);
                const float c4 = run_sub(k_start + 4 * SUB_CHUNK);
                const float c5 = run_sub(k_start + 5 * SUB_CHUNK);
                const float c6 = run_sub(k_start + 6 * SUB_CHUNK);
                const float c7 = run_sub(k_start + 7 * SUB_CHUNK);
                float r_sum;
                {
#pragma clang fp reassociate(off)
                    const float p0 = c0 + c1;
                    const float p1 = c2 + c3;
                    const float p2 = c4 + c5;
                    const float p3 = c6 + c7;
                    r_sum = (p0 + p1) + (p2 + p3);
                }
                red_ab[int(slot_k) * 16 + int(col)] = r_sum;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (sgid == 0u && lane < 16u) {
                    float sum;
                    {
#pragma clang fp reassociate(off)
                        const float s0 = red_ab[0 * 16 + int(col)] + red_ab[1 * 16 + int(col)];
                        const float s1 = red_ab[2 * 16 + int(col)] + red_ab[3 * 16 + int(col)];
                        const float s2 = red_ab[4 * 16 + int(col)] + red_ab[5 * 16 + int(col)];
                        const float s3 = red_ab[6 * 16 + int(col)] + red_ab[7 * 16 + int(col)];
                        const float s4 = red_ab[8 * 16 + int(col)] + red_ab[9 * 16 + int(col)];
                        const float s5 = red_ab[10 * 16 + int(col)] + red_ab[11 * 16 + int(col)];
                        const float s6 = red_ab[12 * 16 + int(col)] + red_ab[13 * 16 + int(col)];
                        const float s7 = red_ab[14 * 16 + int(col)] + red_ab[15 * 16 + int(col)];
                        const float u0 = s0 + s1;
                        const float u1 = s2 + s3;
                        const float u2 = s4 + s5;
                        const float u3 = s6 + s7;
                        sum = (u0 + u1) + (u2 + u3);
                    }
                    Store::storeAb(b, m, col0 + int(col), HV, sum);
                }
            } else {
                float acc = 0.0f;
                for (int k = k_start; k < k_end; k += 4) {
                    acc = metal::fma(float(x_tg[k + 0]), float(w_col[size_t(k + 0) * size_t(w_stride)]), acc);
                    acc = metal::fma(float(x_tg[k + 1]), float(w_col[size_t(k + 1) * size_t(w_stride)]), acc);
                    acc = metal::fma(float(x_tg[k + 2]), float(w_col[size_t(k + 2) * size_t(w_stride)]), acc);
                    acc = metal::fma(float(x_tg[k + 3]), float(w_col[size_t(k + 3) * size_t(w_stride)]), acc);
                }
                red_ab[int(slot_k) * 16 + int(col)] = acc;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (sgid == 0u && lane < 16u) {
                    float sum = 0.0f;
#pragma clang loop unroll(full)
                    for (int g = 0; g < NSG * 2; ++g) sum += red_ab[g * 16 + int(col)];
                    Store::storeAb(b, m, col0 + int(col), HV, sum);
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_ROT_AND_AB_CORE_QKH_HPP
