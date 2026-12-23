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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int8_t TNX_HINT4_LUT_G16_I8[256] = {
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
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
        const constant bfloat* gate = reinterpret_cast<const constant bfloat*>(b.qs__op_gate);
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

            if constexpr (M_TOK >= 1) {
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

} // namespace qs_cores

#endif // QS_HINT4L_MOE_DECODE_S2_CORE_QKH_HPP
