// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Decode HINT4L-G16 MoE Stage-2 Weighted Sum + Inline Shared Expert Core
// (`HINT4_MOE_MODE == 3, HINT4_N_LUT == 16, WITH_SHARED == 2, INLINE_ACT_ROT == 0, ROWS_SG == 1, GROUP_SIZE == 16`).
//
// Exact 0-ULP equivalence with v1 `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 3`):
//   - `L80` (`M=1`, `Stage2DecodeM1Hook`), `L96` (`M=2`, `Stage2DecodeM2Hook`), `L36` (`M=3`, `Stage2DecodeM3Hook`):
//     `hint4l_moe_gemv_stage2_wsum_inline_shared`
//     (`T=bfloat16, AT=bfloat16, K_OUT=2048, INTER=512, TOPK=8, ROWS_SG=1, GROUP_SIZE=16, TG=(256,1,1), SMEM=1536 B`)
//
// SMEM layout (`1,536 B`, 16-byte aligned):
//   [0, 1024)       : `lut_tg[256]` f32 (HINT4_LUT_G16 pre-cast to float)
//   [1024, 1280)    : `ex_tg_s[64]` u32 (cached per-token top-k expert indices)
//   [1280, 1536)    : `sc_tg_s[64]` f32 (cached per-token top-k routing scores)

#ifndef QS_HINT4L_MOE_DECODE_S2_CORE_QKH_HPP
#define QS_HINT4L_MOE_DECODE_S2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_H4_DECODE_S2_K_OUT
#error "TNX_H4_DECODE_S2_K_OUT must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_K_OUT"
#endif
#ifndef TNX_H4_DECODE_S2_INTER
#error "TNX_H4_DECODE_S2_INTER must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_INTER"
#endif
#ifndef TNX_H4_DECODE_S2_TOPK
#error "TNX_H4_DECODE_S2_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_TOPK"
#endif
#ifndef TNX_H4_DECODE_S2_SMEM_BYTES
#error "TNX_H4_DECODE_S2_SMEM_BYTES must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_SMEM_BYTES"
#endif

static_assert(TNX_H4_DECODE_S2_INTER == 512 && TNX_H4_DECODE_S2_K_OUT == 2048 && TNX_H4_DECODE_S2_TOPK == 8,
              "Served HINT4L S2 decode inline-shared core expects K_OUT=2048, INTER=512, TOPK=8");
static_assert(TNX_H4_DECODE_S2_SMEM_BYTES == 1536u, "HINT4L S2 decode inline-shared SMEM must be 1536 B");

#include "nax_int8/hint4l_lut_g16.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_H4_DEC_S2_EXACT_LUT_G16_F32[256] = {
  -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
  -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
  -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
  -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
  -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
  -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
  -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
  -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
  -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
  -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
 -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
  -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
 -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
 -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
 -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
 -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
};
#endif

namespace qs_hooks {

/// Compile-time M-batch policy hooks (`L80` M=1, `L96` M=2, `L36` M=3) -> 0 stack allocas, 0 scalar params.
struct Stage2DecodeM1Hook {
    QS_STATIC_CONSTEXPR int kMTok = 1;
};
struct Stage2DecodeM2Hook {
    QS_STATIC_CONSTEXPR int kMTok = 2;
};
struct Stage2DecodeM3Hook {
    QS_STATIC_CONSTEXPR int kMTok = 3;
};

/// Drafted check steps (`Hint4lMoeDecodeS2RowsCore`).
struct Stage2DecodeM4Hook {
    QS_STATIC_CONSTEXPR int kMTok = 4;
};
struct Stage2DecodeM5Hook {
    QS_STATIC_CONSTEXPR int kMTok = 5;
};
struct Stage2DecodeM6Hook {
    QS_STATIC_CONSTEXPR int kMTok = 6;
};
struct Stage2DecodeM7Hook {
    QS_STATIC_CONSTEXPR int kMTok = 7;
};
struct Stage2DecodeM8Hook {
    QS_STATIC_CONSTEXPR int kMTok = 8;
};

/// Input loader for decode HINT4L-G16 Stage-2 weighted sum + inline shared expert.
struct Hint4lDecodeS2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kKOut = TNX_H4_DECODE_S2_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_H4_DECODE_S2_INTER;
    QS_STATIC_CONSTEXPR int kTopk = TNX_H4_DECODE_S2_TOPK;
};

/// BF16 output store (`out [M, 2048] bf16`).
struct Hint4lDecodeS2Bf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_h4_s2_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage2DecodeM1Hook policy_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_h4_s2_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi policy_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

static QS_DEVICE QS_FORCEINLINE float4 qs_h4_s2_decode_tg_f32_4(const threadgroup float* row, uint w16) {
    return float4(
        row[(w16 >> 0) & 0xFu],
        row[(w16 >> 4) & 0xFu],
        row[(w16 >> 8) & 0xFu],
        row[(w16 >> 12) & 0xFu]
    );
}

static QS_DEVICE QS_FORCEINLINE void qs_h4_s2_decode_g16_tg_f32_16(
    uint2 packed_w16,
    ulong m64,
    uint lk,
    const threadgroup float* lut_tg,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3
) {
    const uint m4 = uint((m64 >> (4u * lk)) & 0xFul);
    const threadgroup float* row = lut_tg + (m4 << 4);
    w0 = qs_h4_s2_decode_tg_f32_4(row, packed_w16.x);
    w1 = qs_h4_s2_decode_tg_f32_4(row, packed_w16.x >> 16);
    w2 = qs_h4_s2_decode_tg_f32_4(row, packed_w16.y);
    w3 = qs_h4_s2_decode_tg_f32_4(row, packed_w16.y >> 16);
}

static QS_DEVICE QS_FORCEINLINE float qs_h4_s2_sigmoid_gate(float g_val) {
    return 1.0f / (1.0f + metal::exp(-g_val));
}

template <int K_OUT, int INTER, int TOPK, int NB, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void qs_h4_s2_run_routed_token(
    QS_CONST_REF(Bindings) b,
    const device bfloat* act_rot,
    const threadgroup float* lut_tg,
    const threadgroup uint* ex_tg,
    const threadgroup float* sc_tg,
    device bfloat* out,
    int tok,
    int n,
    uint lane,
    uint half_sg,
    uint sub,
    float sh_tot_val
) {
    float tok_acc = 0.0f;
    for (int t = 0; t < TOPK; ++t) {
        const int pair = tok * TOPK + t;
        const uint ex = ex_tg[t];
        const float w_score = sc_tg[t];
        const size_t ms_off = (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(NB);
        const device uchar* w_row = b.qs__op_w_dn + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER / 2);
        const device float* ws_row = b.qs__op_ws_dn + ms_off;
        const device bfloat* x_ptr = act_rot + size_t(pair) * size_t(INTER);

        float expert_acc = 0.0f;
        const uint g = half_sg;
        const uint k0 = half_sg * 256u + sub * 16u;
        const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0 >> 1));
        const ulong m64 = ulong(b.qs__op_ms_dn[ms_off + g]);
        float4 w0, w1, w2, w3;
        qs_h4_s2_decode_g16_tg_f32_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
        const float4 x0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_ptr + k0));
        const float4 x1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_ptr + k0 + 4u));
        const float4 x2 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_ptr + k0 + 8u));
        const float4 x3 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_ptr + k0 + 12u));
        const float dot_val = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
        expert_acc = metal::fma(dot_val, ws_row[g], expert_acc);
        tok_acc = metal::fma(expert_acc, w_score, tok_acc);
    }
    const float total = metal::simd_sum(tok_acc);
    if (lane == 0u) {
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        const float sg = qs_h4_s2_sigmoid_gate(float(gate[tok]));
        out[size_t(tok) * size_t(K_OUT) + size_t(n)] = bfloat(metal::fma(float(bfloat(sh_tot_val)), sg, total));
    }
}

#endif // __METAL_VERSION__ >= 400

/// Composable HINT4L-G16 Decode MoE Stage-2 Weighted Sum + Inline Shared Expert Core (`L80`, `L96`, `L36`).
struct Hint4lMoeDecodeS2WsumInlineSharedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_u32(TNX_H4_DECODE_S2_SMEM_BYTES);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::policy_t Policy;
        typedef typename Binding::store_t Store;

        constexpr int K_OUT = Loader::kKOut;
        constexpr int INTER = Loader::kInter;
        constexpr int TOPK = Loader::kTopk;
        constexpr int M_TOK = Policy::kMTok;
        constexpr int NB = INTER / 256;
        static_assert(M_TOK >= 1 && M_TOK <= 3, "Served HINT4L S2 decode inline-shared expects M_TOK in 1..3");
        static_assert(NB == 2, "Served HINT4L S2 decode inline-shared expects INTER == 512 (NB == 2)");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;

        threadgroup float* lut_tg = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* ex_tg_s = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup float* sc_tg_s = reinterpret_cast<threadgroup float*>(smem + 1280u);

        lut_tg[tid] = float(TNX_HINT4_LUT_G16_I8[tid]);
        if (int(tid) < M_TOK * TOPK) {
            const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
            ex_tg_s[tid] = uint(b.qs__op_inds[tid]);
            sc_tg_s[tid] = float(scores[tid]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const int n = int(qs_tgid3.x) * 8 + int(sgid);
        if (n >= K_OUT) return;

        const device bfloat* act_rot = reinterpret_cast<const device bfloat*>(b.qs__op_act_rot);
        const device int8_t* ws_dn_row = b.qs__op_w_sdn + size_t(n) * size_t(INTER);

        // Scalar-unrolled shared expert accumulators (0 stack allocas).
        float sh_acc0 = 0.0f;
        float sh_acc1 = 0.0f;
        float sh_acc2 = 0.0f;
        {
            const uint g = half_sg;
            const uint k0_s = g * 256u + sub * 16u;
            const uint4 wqs = *reinterpret_cast<const device uint4*>(ws_dn_row + k0_s);
            const char4 c0 = as_type<char4>(wqs.x), c1 = as_type<char4>(wqs.y), c2 = as_type<char4>(wqs.z), c3 = as_type<char4>(wqs.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
            const float ws_s = b.qs__op_ws_sdn[size_t(g) * size_t(K_OUT) + size_t(n)];

            {
                const device bfloat* sx0 = act_rot + size_t(M_TOK * TOPK + 0) * size_t(INTER) + k0_s;
                const float4 x0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx0));
                const float4 x1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx0 + 4u));
                const float4 x2 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx0 + 8u));
                const float4 x3 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx0 + 12u));
                const float dot_s = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
                sh_acc0 = metal::fma(dot_s, ws_s, sh_acc0);
            }
            if constexpr (M_TOK >= 2) {
                const device bfloat* sx1 = act_rot + size_t(M_TOK * TOPK + 1) * size_t(INTER) + k0_s;
                const float4 x0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx1));
                const float4 x1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx1 + 4u));
                const float4 x2 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx1 + 8u));
                const float4 x3 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx1 + 12u));
                const float dot_s = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
                sh_acc1 = metal::fma(dot_s, ws_s, sh_acc1);
            }
            if constexpr (M_TOK >= 3) {
                const device bfloat* sx2 = act_rot + size_t(M_TOK * TOPK + 2) * size_t(INTER) + k0_s;
                const float4 x0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx2));
                const float4 x1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx2 + 4u));
                const float4 x2 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx2 + 8u));
                const float4 x3 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(sx2 + 12u));
                const float dot_s = metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
                sh_acc2 = metal::fma(dot_s, ws_s, sh_acc2);
            }
        }

        const float sh_tot0 = metal::simd_sum(sh_acc0);
        const float sh_tot1 = (M_TOK >= 2) ? metal::simd_sum(sh_acc1) : 0.0f;
        const float sh_tot2 = (M_TOK >= 3) ? metal::simd_sum(sh_acc2) : 0.0f;

        device bfloat* out = Store::out_ptr(b);
        if constexpr (M_TOK >= 1) {
            qs_h4_s2_run_routed_token<K_OUT, INTER, TOPK, NB>(
                b, act_rot, lut_tg, ex_tg_s + 0 * TOPK, sc_tg_s + 0 * TOPK, out, 0, n, lane, half_sg, sub, sh_tot0);
        }
        if constexpr (M_TOK >= 2) {
            qs_h4_s2_run_routed_token<K_OUT, INTER, TOPK, NB>(
                b, act_rot, lut_tg, ex_tg_s + 1 * TOPK, sc_tg_s + 1 * TOPK, out, 1, n, lane, half_sg, sub, sh_tot1);
        }
        if constexpr (M_TOK >= 3) {
            qs_h4_s2_run_routed_token<K_OUT, INTER, TOPK, NB>(
                b, act_rot, lut_tg, ex_tg_s + 2 * TOPK, sc_tg_s + 2 * TOPK, out, 2, n, lane, half_sg, sub, sh_tot2);
        }
#else
        (void)b;
        (void)smem;
#endif
    }
};

/// The sums of `Hint4lMoeDecodeS2WsumInlineSharedCore` for the 4 to 8 rows of a drafted check step in one launch, so
/// that every row has the bits of plain decode. The weights of the shared expert are read once for all rows.
///
/// Rows 0-3 and rows 4-7 are one group each. An expert that several rows of a group have is unpacked once: the first of
/// these rows also computes the products of the others and parks them, one FP32 per thread. A row adds the products in
/// the order of its own list, as plain decode does, so the parking does not change a bit.
struct Hint4lMoeDecodeS2RowsCore {
    QS_STATIC_CONSTEXPR int kGroup = 4;
    QS_STATIC_CONSTEXPR qs_u32 kParkedOff = TNX_H4_DECODE_S2_SMEM_BYTES;

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // graphs.H4_DECODE_S2_ROWS_SMEM_BYTES
        return qs_u32(kParkedOff + qs_u32(kGroup - 1) * TNX_H4_DECODE_S2_TOPK * 256u * 4u);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// The product of one 16-value slice of a row's activation with unpacked weights, times the block scale.
    static QS_DEVICE QS_FORCEINLINE float product(
        const device bfloat* x, float4 w0, float4 w1, float4 w2, float4 w3, float ws
    ) {
        const float4 x0 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x));
        const float4 x1 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + 4u));
        const float4 x2 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + 8u));
        const float4 x3 = float4(*reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + 12u));
        return metal::fma(metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3), ws, 0.0f);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::policy_t Policy;
        typedef typename Binding::store_t Store;

        constexpr int K_OUT = Loader::kKOut;
        constexpr int INTER = Loader::kInter;
        constexpr int TOPK = Loader::kTopk;
        constexpr int M_TOK = Policy::kMTok;
        constexpr int NB = INTER / 256;
        // The pair and score tables in threadgroup memory have 64 entries.
        static_assert(M_TOK >= 4 && M_TOK * TOPK <= 64, "Hint4lMoeDecodeS2RowsCore expects M_TOK in 4..8");
        static_assert(NB == 2, "Hint4lMoeDecodeS2RowsCore expects INTER == 512 (NB == 2)");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;

        // One entry per pair (row * 8 + place in the row's list): the expert in bits 0-15, the next pair of the group
        // with the same expert in bits 16-23 (NONE: there is none), and PARKED if an earlier row has the expert.
        constexpr uint NONE = 0xFFu;
        constexpr uint PARKED = 1u << 24;

        threadgroup float* lut_tg = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* pair_tg = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 1280u);
        // [24 pairs of the rows 1-3 of a group][256 threads]. A thread reads only what it has written, so no barrier is
        // needed. It is thread-private data: a private array with an index known only at run time would go to the stack.
        threadgroup float* parked = reinterpret_cast<threadgroup float*>(smem + kParkedOff);

        lut_tg[tid] = float(TNX_HINT4_LUT_G16_I8[tid]);
        if (int(tid) < M_TOK * TOPK) {
            const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
            const uint ex = uint(b.qs__op_inds[tid]);
            const uint first = tid - tid % uint(kGroup * TOPK);
            const uint group_end = first + uint(kGroup * TOPK);
            const uint end = group_end < uint(M_TOK * TOPK) ? group_end : uint(M_TOK * TOPK);
            uint next = NONE;
            uint is_parked = 0u;
            for (uint q = first; q < end; ++q) {
                if (uint(b.qs__op_inds[q]) != ex) continue;
                // Row 0 of a group has no place for parked products, also if its list has an expert twice.
                if (q < tid && tid >= first + uint(TOPK)) is_parked = PARKED;
                if (q > tid && q >= first + uint(TOPK) && next == NONE) next = q;
            }
            pair_tg[tid] = ex | (next << 16) | is_parked;
            sc_tg[tid] = float(scores[tid]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const int n = int(qs_tgid3.x) * 8 + int(sgid);
        if (n >= K_OUT) return;

        const device bfloat* act_rot = reinterpret_cast<const device bfloat*>(b.qs__op_act_rot);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        const uint k0_s = half_sg * 256u + sub * 16u;
        const uint4 wqs = *reinterpret_cast<const device uint4*>(b.qs__op_w_sdn + size_t(n) * size_t(INTER) + k0_s);
        const float4 w0 = float4(as_type<char4>(wqs.x));
        const float4 w1 = float4(as_type<char4>(wqs.y));
        const float4 w2 = float4(as_type<char4>(wqs.z));
        const float4 w3 = float4(as_type<char4>(wqs.w));
        const float ws_s = b.qs__op_ws_sdn[size_t(half_sg) * size_t(K_OUT) + size_t(n)];
        device bfloat* out = Store::out_ptr(b);

        for (int tok = 0; tok < M_TOK; ++tok) {
            const float sh_tot = metal::simd_sum(
                product(act_rot + size_t(M_TOK * TOPK + tok) * size_t(INTER) + k0_s, w0, w1, w2, w3, ws_s));

            const uint first_parked = uint(tok / kGroup * kGroup + 1) * uint(TOPK);
            float tok_acc = 0.0f;
            for (int t = 0; t < TOPK; ++t) {
                const uint pair = uint(tok * TOPK + t);
                const uint entry = pair_tg[pair];
                float expert_acc;
                if ((entry & PARKED) != 0u) {
                    expert_acc = parked[(pair - first_parked) * 256u + tid];
                } else {
                    const size_t row = size_t(entry & 0xFFFFu) * size_t(K_OUT) + size_t(n);
                    const device uchar* w_row = b.qs__op_w_dn + row * size_t(INTER / 2);
                    const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0_s >> 1));
                    const ulong m64 = ulong(b.qs__op_ms_dn[row * size_t(NB) + half_sg]);
                    const float ws = b.qs__op_ws_dn[row * size_t(NB) + half_sg];
                    float4 r0, r1, r2, r3;
                    qs_h4_s2_decode_g16_tg_f32_16(pw, m64, sub, lut_tg, r0, r1, r2, r3);
                    expert_acc = product(act_rot + size_t(pair) * size_t(INTER) + k0_s, r0, r1, r2, r3, ws);
                    for (uint q = (entry >> 16) & 0xFFu; q != NONE; q = (pair_tg[q] >> 16) & 0xFFu) {
                        parked[(q - first_parked) * 256u + tid] =
                            product(act_rot + size_t(q) * size_t(INTER) + k0_s, r0, r1, r2, r3, ws);
                    }
                }
                tok_acc = metal::fma(expert_acc, sc_tg[pair], tok_acc);
            }
            const float total = metal::simd_sum(tok_acc);
            if (lane == 0u) {
                const float sg = qs_h4_s2_sigmoid_gate(float(gate[tok]));
                out[size_t(tok) * size_t(K_OUT) + size_t(n)] = bfloat(metal::fma(float(bfloat(sh_tot)), sg, total));
            }
        }
#else
        (void)b;
        (void)smem;
#endif
    }
};

/// Zero-SMEM, zero-barrier parity-exact Decode Stage-2 + Inline Shared Expert Core (`M=1..3`).
/// Uses 16 lanes per output row (2 rows/SG, TG=(128,1,1), 8 rows/TG, Grid=(256,1,1)) with:
///   - Routed experts: exact 16-lane `Hint4lMoeGroupedS2Core` arithmetic (`(lo+hi)*ws -> xor(8,4,2,1) -> *score`,
///     summed in exact `t=0..7` FP32 order) -> 0-ULP identical to `GroupedS2F32` + `MoeSumTopkSharedF32`.
///   - Shared expert: exact 16-lane `NaxInt8GemvCore` arithmetic (`blk=0..1`, `dot(x,w)`, `xor(1,2,4,8)`)
///     -> 0-ULP identical to `encodeGemv` + `SharedSigmoidGateAddHook`.
struct Hint4lMoeDecodeS2ExactCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float dot16_const_f32_dev(
        uint2 pw, uint m4, const device bfloat* xp
    ) {
        constant float* row = TNX_H4_DEC_S2_EXACT_LUT_G16_F32 + (m4 << 4);
        const uint w0 = pw.x;
        const uint w1 = pw.y;
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        const float4 x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        const float4 x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
        const float4 x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        const float4 x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
        const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
        return d0 + d1;
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_h4_s2_unwrap_in<typename Binding::in_t>::policy_t Policy;
        typedef typename Binding::store_t Store;

        constexpr int K_OUT = Loader::kKOut;
        constexpr int INTER = Loader::kInter;
        constexpr int TOPK = Loader::kTopk;
        constexpr int M_TOK = Policy::kMTok;
        constexpr int NB = INTER / 256;
        static_assert(M_TOK >= 1 && M_TOK <= 3, "Hint4lMoeDecodeS2ExactCore expects M_TOK in 1..3");
        static_assert(NB == 2 && INTER == 512 && K_OUT == 2048 && TOPK == 8, "Hint4lMoeDecodeS2ExactCore expects K_OUT=2048, INTER=512, TOPK=8");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint half_sg = lane >> 4;
        const uint sub16 = lane & 15u;
        const int n0 = int(qs_tgid3.x) * 8 + int(sgid) * 2;
        const int n = n0 + int(half_sg);
        const int tok = int(qs_tgid3.y);
        if (n >= K_OUT || tok >= M_TOK) return;

        const device bfloat* act_rot = reinterpret_cast<const device bfloat*>(b.qs__op_act_rot);
        const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        const device int8_t* ws_dn_row = b.qs__op_w_sdn + size_t(n) * size_t(INTER);

        // 1. Shared expert down-proj: exact 16-lane NaxInt8GemvCore order (blk=0..1, xor(1,2,4,8)).
        float sh_acc = 0.0f;
#pragma clang loop unroll(full)
        for (int blk = 0; blk < NB; ++blk) {
            const uint k0_s = uint(blk) * 256u + sub16 * 16u;
            const uint4 wqs = *reinterpret_cast<const device uint4*>(ws_dn_row + k0_s);
            const float4 w0 = float4(as_type<char4>(wqs.x));
            const float4 w1 = float4(as_type<char4>(wqs.y));
            const float4 w2 = float4(as_type<char4>(wqs.z));
            const float4 w3 = float4(as_type<char4>(wqs.w));
            const float ws_s = b.qs__op_ws_sdn[size_t(blk) * size_t(K_OUT) + size_t(n)];
            const device uint4* xu = reinterpret_cast<const device uint4*>(act_rot + size_t(M_TOK * TOPK + tok) * size_t(INTER) + k0_s);
            const uint4 u0 = xu[0], u1 = xu[1];
            const float d = metal::dot(float4(as_type<metal::vec<bfloat, 4>>(u0.xy)), w0) +
                            metal::dot(float4(as_type<metal::vec<bfloat, 4>>(u0.zw)), w1) +
                            metal::dot(float4(as_type<metal::vec<bfloat, 4>>(u1.xy)), w2) +
                            metal::dot(float4(as_type<metal::vec<bfloat, 4>>(u1.zw)), w3);
            sh_acc = metal::fma(d, ws_s, sh_acc);
        }
#pragma clang loop unroll(full)
        for (ushort off = 1u; off < 16u; off <<= 1u) {
            sh_acc += metal::simd_shuffle_xor(sh_acc, off);
        }

        // 2. Routed experts: exact 16-lane Hint4lMoeGroupedS2Core arithmetic + exact t=0..7 FP32 sum.
        const uint g = sub16 >> 3;
        const uint chunk32 = sub16 & 7u;
        const uint w_off = sub16 * 16u;
        const uint x_off = sub16 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;
        const device uchar* W = b.qs__op_w_dn;
        const device ulong* MS = b.qs__op_ms_dn;
        const device float* WS = b.qs__op_ws_dn;
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        device bfloat* out = Store::out_ptr(b);

        float tok_acc = 0.0f;
        for (int t = 0; t < TOPK; ++t) {
            const int pair = tok * TOPK + t;
            const uint ex = uint(b.qs__op_inds[pair]);
            const size_t row_my = size_t(ex) * size_t(K_OUT) + size_t(n);
            const uint4 pw = *reinterpret_cast<const device uint4*>(W + row_my * 256u + w_off);
            const size_t ms_idx = row_my * 2u + size_t(g);
            const ulong m64 = MS[ms_idx];
            const float ws = WS[ms_idx];
            const uint m0 = uint((m64 >> m_sh0) & 0xFul);
            const uint m1 = uint((m64 >> m_sh1) & 0xFul);
            const device bfloat* xp = act_rot + size_t(pair) * size_t(INTER) + x_off;
            const float d0 = dot16_const_f32_dev(pw.xy, m0, xp);
            const float d1 = dot16_const_f32_dev(pw.zw, m1, xp + 16u);
            float v = (d0 + d1) * ws;
            v += metal::simd_shuffle_xor(v, ushort(8));
            v += metal::simd_shuffle_xor(v, ushort(4));
            v += metal::simd_shuffle_xor(v, ushort(2));
            v += metal::simd_shuffle_xor(v, ushort(1));
            v *= float(scores[pair]);
            {
#pragma clang fp reassociate(off)
                tok_acc += v;
            }
        }
        const float sg = qs_h4_s2_sigmoid_gate(float(gate[tok]));
        const float res = metal::fma(float(bfloat(sh_acc)), sg, tok_acc);
        const float res1 = metal::simd_shuffle(res, ushort(16u));
        if (lane == 0u) {
            *reinterpret_cast<device uint*>(out + size_t(tok) * size_t(K_OUT) + size_t(n0)) =
                as_type<uint>(metal::vec<bfloat, 2>(bfloat(res), bfloat(res1)));
        }
#else
        (void)b;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_DECODE_S2_CORE_QKH_HPP
