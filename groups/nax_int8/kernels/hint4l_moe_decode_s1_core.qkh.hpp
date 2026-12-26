// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Decode HINT4L-G16 MoE Stage-1 + Inline Shared Expert Core
// (`HINT4_MOE_MODE == 15, HINT4_N_LUT == 16, WITH_SHARED_S1 == 1, FAST_ROWS_SG == 2`).
//
// Exact 0-ULP equivalence with v1 `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 15`):
//   - `L79` (`M=1`, `TOTAL_PAIRS=8`), `L95` (`M=2`, `TOTAL_PAIRS=16`), `L35` (`M=3`, `TOTAL_PAIRS=24`):
//     `hint4l_moe_gemv_s1_shared_fast_sgs2_r2`
//     (`T=bfloat16, XT=bfloat16, K=2048, N=1024, K_TOP=8, IS_STAGE1=1, TG=(32,2,1), SMEM=0 B`)

#ifndef QS_HINT4L_MOE_DECODE_S1_CORE_QKH_HPP
#define QS_HINT4L_MOE_DECODE_S1_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_H4_DECODE_S1_K
#error "TNX_H4_DECODE_S1_K must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_K"
#endif
#ifndef TNX_H4_DECODE_S1_N
#error "TNX_H4_DECODE_S1_N must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_N"
#endif
#ifndef TNX_H4_DECODE_S1_TOPK
#error "TNX_H4_DECODE_S1_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_TOPK"
#endif
#ifndef TNX_H4_DECODE_S1_FAST_ROWS_SG
#error "TNX_H4_DECODE_S1_FAST_ROWS_SG must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_FAST_ROWS_SG"
#endif
#ifndef TNX_H4_DECODE_S1_SGS
#error "TNX_H4_DECODE_S1_SGS must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_SGS"
#endif

static_assert(TNX_H4_DECODE_S1_K >= 256 && (TNX_H4_DECODE_S1_K % 256) == 0, "HINT4L S1 decode requires K >= 256 and K % 256 == 0");
static_assert(TNX_H4_DECODE_S1_FAST_ROWS_SG == 1 || TNX_H4_DECODE_S1_FAST_ROWS_SG == 2, "FAST_ROWS_SG must be 1 or 2");
static_assert(TNX_H4_DECODE_S1_N == 1024 && TNX_H4_DECODE_S1_K == 2048 && TNX_H4_DECODE_S1_TOPK == 8 && TNX_H4_DECODE_S1_SGS == 2,
              "Served HINT4L S1 decode fast core expects K=2048, N=1024, TOPK=8, SGS=2");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_HINT4_LUT_G16_F32[256] = {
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

/// Swappable Stage-1 inline shared INT8 expert implementation (`WITH_SHARED_S1 == 1`).
struct Hint4lDecodeS1SharedHook {
    QS_STATIC_CONSTEXPR bool with_shared = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float dot16_i8_lowreg_dev(uint4 wq, const device bfloat* xp) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        float d = metal::dot(float4(as_type<char4>(wq.x)), float4(as_type<metal::vec<bfloat, 4>>(u0.xy)))
                + metal::dot(float4(as_type<char4>(wq.y)), float4(as_type<metal::vec<bfloat, 4>>(u0.zw)));
        const uint4 u1 = xu[1];
        d += metal::dot(float4(as_type<char4>(wq.z)), float4(as_type<metal::vec<bfloat, 4>>(u1.xy)))
           + metal::dot(float4(as_type<char4>(wq.w)), float4(as_type<metal::vec<bfloat, 4>>(u1.zw)));
        return d;
    }

    static QS_DEVICE QS_FORCEINLINE void dot16_i8_2row_lowreg_dev(
        uint4 wq0,
        uint4 wq1,
        const device bfloat* xp,
        thread float& d0,
        thread float& d1
    ) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const float4 x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        const float4 x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        d0 = metal::dot(float4(as_type<char4>(wq0.x)), x0) + metal::dot(float4(as_type<char4>(wq0.y)), x1);
        d1 = metal::dot(float4(as_type<char4>(wq1.x)), x0) + metal::dot(float4(as_type<char4>(wq1.y)), x1);
        const uint4 u1 = xu[1];
        const float4 x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        const float4 x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
        d0 += metal::dot(float4(as_type<char4>(wq0.z)), x2) + metal::dot(float4(as_type<char4>(wq0.w)), x3);
        d1 += metal::dot(float4(as_type<char4>(wq1.z)), x2) + metal::dot(float4(as_type<char4>(wq1.w)), x3);
    }

    template <bool kGemvExactShared, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool maybe_run_shared(
        QS_CONST_REF(Bindings) b,
        uint pair,
        uint total_pairs,
        uint m_tok,
        uint lane,
        int n0,
        bool has_n1,
        int k,
        int n,
        int nb
    ) {
        if (pair < total_pairs) return false;
        const uint tok = pair - total_pairs;
        if (tok >= m_tok) return true;
        if constexpr (kGemvExactShared) {
            // Exact 16-lane-per-row NaxInt8GemvCore reduction order (blk=0..nb-1, xor(1,2,4,8))
            // so M=1..3 inline shared S1 is 0-ULP bit-exact with M=4..8 encodeGemv shared S1.
            const uint half_sg_s = lane >> 4;
            const uint lk = lane & 15u;
            const int n_my = n0 + int(half_sg_s);
            if (n_my < n && (half_sg_s == 0u || has_n1)) {
                const device int8_t* w_srow = b.qs__op_w_sgu + size_t(n_my) * size_t(k);
                const device bfloat* sx_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot) + size_t(tok) * size_t(k);
                float s_acc = 0.0f;
                for (int blk = 0; blk < nb; ++blk) {
                    const uint k0_s = uint(blk) * 256u + lk * 16u;
                    const uint4 wq = *reinterpret_cast<const device uint4*>(w_srow + k0_s);
                    const float ws_s = b.qs__op_ws_sgu[size_t(blk) * size_t(n) + size_t(n_my)];
                    const device uint4* xu = reinterpret_cast<const device uint4*>(sx_row + k0_s);
                    const uint4 u0 = xu[0];
                    const uint4 u1 = xu[1];
                    const float4 x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
                    const float4 x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
                    const float4 x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
                    const float4 x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
                    const float4 w0 = float4(as_type<char4>(wq.x));
                    const float4 w1 = float4(as_type<char4>(wq.y));
                    const float4 w2 = float4(as_type<char4>(wq.z));
                    const float4 w3 = float4(as_type<char4>(wq.w));
                    const float d = metal::dot(x0, w0) + metal::dot(x1, w1) +
                                    metal::dot(x2, w2) + metal::dot(x3, w3);
                    s_acc = metal::fma(d, ws_s, s_acc);
                }
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < 16u; off <<= 1u) {
                    s_acc += metal::simd_shuffle_xor(s_acc, off);
                }
                if (lk == 0u) {
                    device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
                    y[(size_t(total_pairs) + size_t(tok)) * size_t(n) + size_t(n_my)] = bfloat(s_acc);
                }
            }
            return true;
        }
        const uint half_sg_s = lane >> 4;
        const uint sub_s = lane & 15u;
        const device int8_t* w_srow0 = b.qs__op_w_sgu + size_t(n0) * size_t(k);
        const device int8_t* w_srow1 = has_n1 ? (w_srow0 + size_t(k)) : w_srow0;
        const device bfloat* sx_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot) + size_t(tok) * size_t(k);
        float s_acc0 = 0.0f;
        float s_acc1 = 0.0f;
        for (int g_s = int(half_sg_s); g_s < nb; g_s += 2) {
            const uint k0_s = uint(g_s) * 256u + sub_s * 16u;
            const uint4 wq0 = *reinterpret_cast<const device uint4*>(w_srow0 + k0_s);
            const uint4 wq1 = has_n1 ? *reinterpret_cast<const device uint4*>(w_srow1 + k0_s) : uint4(0u);
            const float ws_s0 = b.qs__op_ws_sgu[size_t(g_s) * size_t(n) + size_t(n0)];
            const float ws_s1 = has_n1 ? b.qs__op_ws_sgu[size_t(g_s) * size_t(n) + size_t(n0 + 1)] : 0.0f;
            const device bfloat* sx_ptr = sx_row + k0_s;
            if (has_n1) {
                float d0, d1;
                dot16_i8_2row_lowreg_dev(wq0, wq1, sx_ptr, d0, d1);
                s_acc0 = metal::fma(d0, ws_s0, s_acc0);
                s_acc1 = metal::fma(d1, ws_s1, s_acc1);
            } else {
                s_acc0 = metal::fma(dot16_i8_lowreg_dev(wq0, sx_ptr), ws_s0, s_acc0);
            }
        }
        const float s_tot0 = metal::simd_sum(s_acc0);
        const float s_tot1 = has_n1 ? metal::simd_sum(s_acc1) : 0.0f;
        if (lane == 0u) {
            device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
            const size_t y_base = (size_t(total_pairs) + size_t(tok)) * size_t(n) + size_t(n0);
            y[y_base] = bfloat(s_tot0);
            if (has_n1) y[y_base + 1u] = bfloat(s_tot1);
        }
        return true;
    }
#endif
};

/// Compile-time M-batch policy hooks (`L79` M=1, `L95` M=2, `L35` M=3) -> 0 scalar params, 0 setBytes.
struct Stage1DecodeSharedM1Hook {
    QS_STATIC_CONSTEXPR int kMTok = 1;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = false;
};
struct Stage1DecodeSharedM2Hook {
    QS_STATIC_CONSTEXPR int kMTok = 2;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = false;
};
struct Stage1DecodeSharedM3Hook {
    QS_STATIC_CONSTEXPR int kMTok = 3;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = false;
};
/// Parity-exact M=1..3 hooks whose inline shared S1 matches `NaxInt8GemvCore` 0-ULP (for M=4..8 grouped parity).
struct Stage1DecodeSharedExactM1Hook {
    QS_STATIC_CONSTEXPR int kMTok = 1;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = true;
};
struct Stage1DecodeSharedExactM2Hook {
    QS_STATIC_CONSTEXPR int kMTok = 2;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = true;
};
struct Stage1DecodeSharedExactM3Hook {
    QS_STATIC_CONSTEXPR int kMTok = 3;
    QS_STATIC_CONSTEXPR bool kGemvExactShared = true;
};

/// Input loader for decode HINT4L-G16 Stage-1 + shared expert (`L79`, `L95`, `L35`).
struct Hint4lDecodeS1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_H4_DECODE_S1_K;
    QS_STATIC_CONSTEXPR int kN = TNX_H4_DECODE_S1_N;
    QS_STATIC_CONSTEXPR int kTopk = TNX_H4_DECODE_S1_TOPK;
    QS_STATIC_CONSTEXPR int kFastRowsSg = TNX_H4_DECODE_S1_FAST_ROWS_SG;
    QS_STATIC_CONSTEXPR int kSgs = TNX_H4_DECODE_S1_SGS;
};

/// BF16 output store (`y [M*9, 1024] bf16`).
struct Hint4lDecodeS1Bf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* y_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_h4_s1_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage1DecodeSharedM1Hook shared_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_h4_s1_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi shared_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

static QS_DEVICE QS_FORCEINLINE void qs_h4_s1_load_x16_dev(
    const device bfloat* xp,
    thread float4& x0,
    thread float4& x1,
    thread float4& x2,
    thread float4& x3
) {
    const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
    x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
    x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
    x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
}

static QS_DEVICE QS_FORCEINLINE float qs_h4_s1_dot16_const_f32_regs(
    uint2 pw,
    uint m4,
    float4 x0,
    float4 x1,
    float4 x2,
    float4 x3
) {
    constant float* row = TNX_HINT4_LUT_G16_F32 + (m4 << 4);
    const uint w0 = pw.x;
    const uint w1 = pw.y;
    const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                   + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                   + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    return d0 + d1;
}

static QS_DEVICE QS_FORCEINLINE float qs_h4_s1_dot16_const_f32_dev(uint2 pw, uint m4, const device bfloat* xp) {
    float4 x0, x1, x2, x3;
    qs_h4_s1_load_x16_dev(xp, x0, x1, x2, x3);
    return qs_h4_s1_dot16_const_f32_regs(pw, m4, x0, x1, x2, x3);
}

#endif // __METAL_VERSION__ >= 400

/// Composable register-only zero-SMEM HINT4L-G16 Decode MoE Stage-1 + inline shared expert core.
struct Hint4lMoeDecodeS1SharedFastCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_h4_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_h4_s1_unwrap_in<typename Binding::in_t>::shared_t SharedHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int N = Loader::kN;
        constexpr int K_TOP = Loader::kTopk;
        constexpr int FAST_ROWS_SG = Loader::kFastRowsSg;
        constexpr int SGS = Loader::kSgs;
        constexpr int M_TOK = SharedHook::kMTok;
        constexpr int NB = K / 256;
        constexpr int NB4 = NB & ~3;
        static_assert(M_TOK >= 1 && M_TOK <= 3, "Served HINT4L S1 decode fast core expects M_TOK in 1..3");

        // Under TG=(32, SGS, 1): thread_position_in_grid.y == tgid.y * SGS + sgi, .z == tgid.z.
        const uint lane = qs_lane;
        const int n0 = int(qs_tgid3.y * uint(SGS) + qs_sgi) * FAST_ROWS_SG;
        if (n0 >= N) return;
        // When FAST_ROWS_SG == 2 and N is even, n0 is even and n0 < N implies n0 + 1 < N,
        // letting LLVM dead-code-eliminate the unused single-row tail path (0-ULP identical).
        constexpr bool HAS_N1_ALWAYS = (FAST_ROWS_SG == 2) && ((N & 1) == 0);
        const bool has_n1 = HAS_N1_ALWAYS ? true : ((FAST_ROWS_SG == 2) && (n0 + 1 < N));
        const uint pair = qs_tgid3.z;
        constexpr uint m_tok = uint(M_TOK);
        constexpr uint total_pairs = m_tok * uint(K_TOP);

        if (::qs_hooks::Hint4lDecodeS1SharedHook::template maybe_run_shared<SharedHook::kGemvExactShared>(b, pair, total_pairs, m_tok, lane, n0, has_n1, K, N, NB)) {
            return;
        }

        const uint ex = uint(b.qs__op_inds[pair]);
        const uint x_row = pair / uint(K_TOP);

        const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
        const device uchar* w_row0 = b.qs__op_w + row_idx0 * size_t(K / 2);
        const device uchar* w_row1 = has_n1 ? (w_row0 + size_t(K / 2)) : w_row0;
        const size_t ms_base0 = row_idx0 * size_t(NB);
        const size_t ms_base1 = ms_base0 + size_t(NB);
        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot) + size_t(x_row) * size_t(K);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        const uint blk4 = lane >> 3;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
        const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        if (has_n1) {
            uint4 pw0_cur = *reinterpret_cast<const device uint4*>(w_row0 + w_lane_off);
            uint4 pw1_cur = *reinterpret_cast<const device uint4*>(w_row1 + w_lane_off);
            ulong m64_0_cur = ulong(b.qs__op_ms[ms_base0 + size_t(blk4)]);
            ulong m64_1_cur = ulong(b.qs__op_ms[ms_base1 + size_t(blk4)]);
            float ws0_cur = b.qs__op_ws[ms_base0 + size_t(blk4)];
            float ws1_cur = b.qs__op_ws[ms_base1 + size_t(blk4)];
            for (int g0 = 0; g0 < NB4; g0 += 4) {
                uint4 pw0_nxt = uint4(0u);
                uint4 pw1_nxt = uint4(0u);
                ulong m64_0_nxt = 0ul;
                ulong m64_1_nxt = 0ul;
                float ws0_nxt = 0.0f;
                float ws1_nxt = 0.0f;
                if (g0 + 4 < NB4) {
                    const size_t g_nxt0 = ms_base0 + size_t(g0 + 4) + size_t(blk4);
                    const size_t g_nxt1 = ms_base1 + size_t(g0 + 4) + size_t(blk4);
                    pw0_nxt = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0 + 4) * 128u + w_lane_off);
                    pw1_nxt = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0 + 4) * 128u + w_lane_off);
                    m64_0_nxt = ulong(b.qs__op_ms[g_nxt0]);
                    m64_1_nxt = ulong(b.qs__op_ms[g_nxt1]);
                    ws0_nxt = b.qs__op_ws[g_nxt0];
                    ws1_nxt = b.qs__op_ws[g_nxt1];
                }
                const device bfloat* xp = x_ptr + size_t(g0) * 256u + x_lane_off;
                float4 x0, x1, x2, x3;
                qs_h4_s1_load_x16_dev(xp, x0, x1, x2, x3);
                const float d0_0 = qs_h4_s1_dot16_const_f32_regs(pw0_cur.xy, uint((m64_0_cur >> m_sh0) & 0xFul), x0, x1, x2, x3);
                const float d0_1 = qs_h4_s1_dot16_const_f32_regs(pw1_cur.xy, uint((m64_1_cur >> m_sh0) & 0xFul), x0, x1, x2, x3);
                qs_h4_s1_load_x16_dev(xp + 16u, x0, x1, x2, x3);
                const float d1_0 = qs_h4_s1_dot16_const_f32_regs(pw0_cur.zw, uint((m64_0_cur >> m_sh1) & 0xFul), x0, x1, x2, x3);
                const float d1_1 = qs_h4_s1_dot16_const_f32_regs(pw1_cur.zw, uint((m64_1_cur >> m_sh1) & 0xFul), x0, x1, x2, x3);
                acc0 = metal::fma(d0_0 + d1_0, ws0_cur, acc0);
                acc1 = metal::fma(d0_1 + d1_1, ws1_cur, acc1);
                pw0_cur = pw0_nxt;
                pw1_cur = pw1_nxt;
                m64_0_cur = m64_0_nxt;
                m64_1_cur = m64_1_nxt;
                ws0_cur = ws0_nxt;
                ws1_cur = ws1_nxt;
            }
        } else {
            uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row0 + w_lane_off);
            ulong m64_cur = ulong(b.qs__op_ms[ms_base0 + size_t(blk4)]);
            float ws_cur = b.qs__op_ws[ms_base0 + size_t(blk4)];
            for (int g0 = 0; g0 < NB4; g0 += 4) {
                uint4 pw_nxt = uint4(0u);
                ulong m64_nxt = 0ul;
                float ws_nxt = 0.0f;
                if (g0 + 4 < NB4) {
                    const size_t g_nxt = ms_base0 + size_t(g0 + 4) + size_t(blk4);
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0 + 4) * 128u + w_lane_off);
                    m64_nxt = ulong(b.qs__op_ms[g_nxt]);
                    ws_nxt = b.qs__op_ws[g_nxt];
                }
                const device bfloat* xp = x_ptr + size_t(g0) * 256u + x_lane_off;
                const float d0 = qs_h4_s1_dot16_const_f32_dev(pw_cur.xy, uint((m64_cur >> m_sh0) & 0xFul), xp);
                const float d1 = qs_h4_s1_dot16_const_f32_dev(pw_cur.zw, uint((m64_cur >> m_sh1) & 0xFul), xp + 16u);
                acc0 = metal::fma(d0 + d1, ws_cur, acc0);
                pw_cur = pw_nxt;
                m64_cur = m64_nxt;
                ws_cur = ws_nxt;
            }
        }

        const float total0 = metal::simd_sum(acc0);
        const float total1 = has_n1 ? metal::simd_sum(acc1) : 0.0f;
        if (lane == 0u) {
            device bfloat* y = Store::y_ptr(b);
            const size_t y_base = size_t(pair) * size_t(N) + size_t(n0);
            y[y_base] = bfloat(total0);
            if (has_n1) y[y_base + 1u] = bfloat(total1);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// The shared expert of `Hint4lMoeDecodeS1SharedFastCore` alone, one row of `x_rot` per threadgroup z, so that the rows
/// of a drafted check step have the bits of plain decode. The routed experts run in `Hint4lMoeGroupedS1Core`.
struct Hint4lMoeDecodeS1SharedRowsCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_h4_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        constexpr int N = Loader::kN;
        static_assert(Loader::kFastRowsSg == 2 && (N & 1) == 0, "Hint4lMoeDecodeS1SharedRowsCore expects row pairs");

        const int n0 = int(qs_tgid3.y * uint(Loader::kSgs) + qs_sgi) * 2;
        if (n0 >= N) return;
        const uint row = qs_tgid3.z;
        (void)::qs_hooks::Hint4lDecodeS1SharedHook::template maybe_run_shared<false>(
            b, row, 0u, row + 1u, qs_lane, n0, true, Loader::kK, N, Loader::kK / 256);
#else
        (void)b;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_DECODE_S1_CORE_QKH_HPP
