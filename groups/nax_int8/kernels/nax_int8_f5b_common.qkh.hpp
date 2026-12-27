// SPDX-License-Identifier: Apache-2.0
// Shared Metal 4.0 function constants (`217..225`), zero-nonfinite-lint math helpers,
// scalar SSA register banks (`Q2SsaBank`, `Q2Reg4`), and shared TG argmax finalizer
// (`tnx_lmh_tg_argmax_finalize`) for Package E F5b (`groups/nax_int8/` LM Head).
//
// Disjoint from `quant` (`0..5`), `dense_int8` (`100..111`), `nax_int8_moe_core` (`200..204`),
// and `nax_int8_f5a_common` (`205..216`).

#ifndef QS_NAX_INT8_F5B_COMMON_QKH_HPP
#define QS_NAX_INT8_F5B_COMMON_QKH_HPP

#include "nax_int8/nax_int8_f5a_common.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>

constant uint tnx_fc_lmh_vocab     [[function_constant(217)]];
constant uint tnx_fc_lmh_num_tgs   [[function_constant(218)]];
constant uint tnx_fc_lmh_shards    [[function_constant(219)]];
constant uint tnx_fc_lmh_has_mask  [[function_constant(220)]];
constant uint tnx_fc_lmh_out_dt    [[function_constant(221)]]; // 0=bf16, 1=f16, 2=f32
constant uint tnx_fc_lmh_topk      [[function_constant(222)]];
constant uint tnx_fc_lmh_topk_p1   [[function_constant(223)]];
constant uint tnx_fc_lmh_topk1     [[function_constant(224)]];
constant uint tnx_fc_lmh_rerank_k  [[function_constant(225)]]; // 16 or 32
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imin(int a, int b) { return (a < b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imax(int a, int b) { return (a > b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE uint tnx_lmh_umin(uint a, uint b) { return (a < b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
static QS_DEVICE QS_FORCEINLINE bool tnx_lmh_isfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}
static QS_DEVICE QS_FORCEINLINE bool tnx_lmh_isnan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_simd_fmax(float v) {
    using namespace metal;
    float ov;
    ov = simd_shuffle_xor(v, ushort(1));  v = (ov > v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(2));  v = (ov > v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(4));  v = (ov > v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(8));  v = (ov > v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(16)); v = (ov > v) ? ov : v;
    return v;
}
static QS_DEVICE QS_FORCEINLINE uint tnx_lmh_simd_umin(uint v) {
    using namespace metal;
    uint ov;
    ov = simd_shuffle_xor(v, ushort(1));  v = (ov < v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(2));  v = (ov < v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(4));  v = (ov < v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(8));  v = (ov < v) ? ov : v;
    ov = simd_shuffle_xor(v, ushort(16)); v = (ov < v) ? ov : v;
    return v;
}

/// Single-owner online LogSumExp merge used by STEP 13, STEP 15 NAX, and STEP 15 SIMT/WideGemv.
static QS_DEVICE QS_FORCEINLINE void tnx_lmh_lse_merge(
    thread float& acc_m,
    thread float& acc_s,
    float bm,
    float bs
) {
    using namespace metal;
    if (acc_m == -INFINITY) {
        acc_m = bm;
        acc_s = bs;
    } else if (bm > acc_m) {
        acc_s = acc_s * exp(acc_m - bm) + bs;
        acc_m = bm;
    } else {
        acc_s += bs * exp(bm - acc_m);
    }
}

/// Single-owner 16-weight 2-bit unpack into 4 `half4` vectors (used by STEP 15 NAX and SIMT/WideGemv).
static QS_DEVICE QS_FORCEINLINE void tnx_q2_decode16(
    uint uv,
    thread half4& h0,
    thread half4& h1,
    thread half4& h2,
    thread half4& h3
) {
    using namespace metal;
    const ushort4 q2_mask_h = ushort4(0x6400u);
    const half4 q2_bias_h = half4(1024.0h);
    const ushort4 a0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(3u);
    const ushort4 a1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
    const ushort4 a2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
    const ushort4 a3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
    h0 = as_type<half4>(a0 | q2_mask_h) - q2_bias_h;
    h1 = as_type<half4>(a1 | q2_mask_h) - q2_bias_h;
    h2 = as_type<half4>(a2 | q2_mask_h) - q2_bias_h;
    h3 = as_type<half4>(a3 | q2_mask_h) - q2_bias_h;
}

/// Exact v1 LM-head dtype rounding + optional FP32 logit softcapping (`out_dt_code`: 0=bf16, 1=f16, 2=f32).
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_round_cap(
    float raw_acc,
    uint out_dt_code,
    uint cap_bits,
    uint inv_cap_bits
) {
    float v;
    if (out_dt_code == 0u) v = float(bfloat(raw_acc));
    else if (out_dt_code == 1u) v = float(half(raw_acc));
    else v = raw_acc;
    if (cap_bits != 0u) {
        const float cap = as_type<float>(cap_bits);
        const float inv_cap = as_type<float>(inv_cap_bits);
        return cap * metal::precise::tanh(v * inv_cap);
    }
    return v;
}

/// Shared TG argmax reduction across simdgroups -> `out_v`/`out_i` (used by STEP 6 & STEP 10).
/// `eval_row(int m, thread float* bv, thread int* bi)` populates per-thread `(bv, bi)` without
/// allocating temporary C arrays (0 stack allocas for `kMaxM == 1`).
template <int kMaxM, int LPR, typename Bindings, typename EvalRowFn>
static QS_DEVICE QS_FORCEINLINE void tnx_lmh_tg_argmax_finalize(
    QS_CONST_REF(Bindings) b,
    QS_SHARED_PTR(qs_u8) smem,
    int M,
    int NSG,
    int tgid,
    uint sgi,
    uint lane,
    uint tid,
    EvalRowFn eval_row
) {
    using namespace metal;
    threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
    threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + M * NSG);
    for (int m = 0; m < M; ++m) {
        float bv = -INFINITY;
        int bi = int(tnx_fc_lmh_vocab);
        eval_row(m, &bv, &bi);
#pragma clang loop unroll(full)
        for (ushort off = ushort(LPR); off < 32u; off <<= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            tg_v[m * NSG + int(sgi)] = bv;
            tg_i[m * NSG + int(sgi)] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(M)) {
        const uint m = tid;
        float gmx = tg_v[m * uint(NSG) + 0u];
        int gid = tg_i[m * uint(NSG) + 0u];
        for (uint s = 1u; s < uint(NSG); ++s) {
            const float ov = tg_v[m * uint(NSG) + s];
            const int oi = tg_i[m * uint(NSG) + s];
            if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
        }
        size_t at;
        if constexpr (kMaxM == 1) {
            at = size_t(tgid);
        } else {
            at = size_t(m) * size_t(tnx_fc_lmh_num_tgs) + size_t(tgid);
        }
        b.qs__op_out_v[at] = gmx;
        b.qs__op_out_i[at] = gid;
    }
}

/// Scalar-SSA register bank for `TM in {1, 8}` — zero C arrays, zero LLVM stack allocas!
template <int V>
struct Q2IntConst { QS_STATIC_CONSTEXPR int value = V; };

template <int TM, typename Fn>
static QS_DEVICE QS_FORCEINLINE void q2_unroll_tm(Fn fn) {
    fn(Q2IntConst<0>{});
    if constexpr (TM >= 8) {
        fn(Q2IntConst<1>{});
        fn(Q2IntConst<2>{});
        fn(Q2IntConst<3>{});
        fn(Q2IntConst<4>{});
        fn(Q2IntConst<5>{});
        fn(Q2IntConst<6>{});
        fn(Q2IntConst<7>{});
    }
}

template <int TM, typename T>
struct Q2SsaBank;

template <typename T>
struct Q2SsaBank<1, T> {
    T v0;
    template <int I> QS_DEVICE QS_FORCEINLINE thread T& at() thread { return v0; }
    template <int I> QS_DEVICE QS_FORCEINLINE const thread T& at() const thread { return v0; }
};

template <typename T>
struct Q2SsaBank<8, T> {
    T v0, v1, v2, v3, v4, v5, v6, v7;
    template <int I> QS_DEVICE QS_FORCEINLINE thread T& at() thread {
        if constexpr (I == 0) return v0;
        else if constexpr (I == 1) return v1;
        else if constexpr (I == 2) return v2;
        else if constexpr (I == 3) return v3;
        else if constexpr (I == 4) return v4;
        else if constexpr (I == 5) return v5;
        else if constexpr (I == 6) return v6;
        else return v7;
    }
    template <int I> QS_DEVICE QS_FORCEINLINE const thread T& at() const thread {
        if constexpr (I == 0) return v0;
        else if constexpr (I == 1) return v1;
        else if constexpr (I == 2) return v2;
        else if constexpr (I == 3) return v3;
        else if constexpr (I == 4) return v4;
        else if constexpr (I == 5) return v5;
        else if constexpr (I == 6) return v6;
        else return v7;
    }
};

/// Scalar-SSA 4-iteration Q2 weight/scale/bias register cache for `WIDE_REG_W` (0 stack allocas).
struct Q2Reg4 {
    uint4 pw0, pw1, pw2, pw3;
    half qs0, qs1, qs2, qs3;
    half qb0, qb1, qb2, qb3;
};

static QS_DEVICE QS_FORCEINLINE float tnx_lmh_bank_get(const thread qs_cores::qs_gemv_ssa_bank<1>& a, int) { return a.v0; }
template <int kMaxM>
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_bank_get(const thread qs_cores::qs_gemv_arr_view<kMaxM>& a, int m) { return a.arr[m]; }
#endif

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_COMMON_QKH_HPP
