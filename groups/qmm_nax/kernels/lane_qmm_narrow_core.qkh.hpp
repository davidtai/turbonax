// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Row-Exact Narrow Lane QMM Core (`LaneQmmNarrowCore`).
//
// Computes `Y[M, N] = X[M, K] @ dequant(W, S, B)^T` in `bfloat16` for 1..128 rows with
// row-exact invariance (every row gets the exact bits of the 1-row call) across 4-, 5-,
// 6-, and 8-bit affine banks (`GS in {32, 64}`), supporting both plain MLX layout
// (`sb_t` `[K/GS, N, 2]` bf16) and tiled layout (`st_in`, `bt_in` group-major).
//
// Each simdgroup handles a 32-column tile over a `K / SK` slice (`SK in {1, 2, 4, 8}`),
// running `16 * TMR x 32 x GS` `matmul2d` over packed codes (4-bit via `uint4b_format`,
// 8-bit via `uint8_t`, 5/6-bit widened into threadgroup byte staging), then accumulating
// `C = fma(s, P, fma(b, XS, C))` in FP32 and reducing K slices in strict slice order.
//
// Bit-identical to TurboNAX v1 `src/qmm/lane_qmm_narrow_{head,body}.metal`.
// Shared memory: 14,336 B (4/8-bit) or 16,384 B (5/6-bit, reused between stage and part).

#ifndef QS_LANE_QMM_NARROW_CORE_QKH_HPP
#define QS_LANE_QMM_NARROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_ln_n        [[function_constant(0)]];
constant int  tnx_fc_ln_k        [[function_constant(1)]];
constant uint tnx_fc_ln_sk       [[function_constant(2)]];
constant uint tnx_fc_ln_sk_shift [[function_constant(3)]];
constant int  tnx_fc_ln_n_tot    [[function_constant(4)]];
constant int  tnx_fc_ln_r0       [[function_constant(5)]];
#endif

namespace qs_hooks {

#define QS_DEFINE_LANE_NARROW_LOADER(Name, Bits, Gs, Tmr, Tiled) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kBits = Bits; \
        QS_STATIC_CONSTEXPR int kGs = Gs; \
        QS_STATIC_CONSTEXPR int kTmr = Tmr; \
        QS_STATIC_CONSTEXPR bool kTiled = Tiled; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }

// Plain MLX layout (`GS in {32, 64}`, `TMR in {1, 2}`, `BITS in {4, 5, 6, 8}`)
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB4G32T1, 4, 32, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB4G32T2, 4, 32, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB4G64T1, 4, 64, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB4G64T2, 4, 64, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB5G32T1, 5, 32, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB5G32T2, 5, 32, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB5G64T1, 5, 64, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB5G64T2, 5, 64, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB6G32T1, 6, 32, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB6G32T2, 6, 32, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB6G64T1, 6, 64, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB6G64T2, 6, 64, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB8G32T1, 8, 32, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB8G32T2, 8, 32, 2, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB8G64T1, 8, 64, 1, false);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowPlainB8G64T2, 8, 64, 2, false);

// Tiled layout (`GS == 64`, `TMR in {1, 2}`, `BITS in {4, 5, 6, 8}`)
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB4G64T1, 4, 64, 1, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB4G64T2, 4, 64, 2, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB5G64T1, 5, 64, 1, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB5G64T2, 5, 64, 2, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB6G64T1, 6, 64, 1, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB6G64T2, 6, 64, 2, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB8G64T1, 8, 64, 1, true);
QS_DEFINE_LANE_NARROW_LOADER(LaneNarrowTiledB8G64T2, 8, 64, 2, true);

#undef QS_DEFINE_LANE_NARROW_LOADER

struct LaneQmmStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct LaneQmmNarrowCore {
    // 4/8-bit: `part[7 * 2 * 8 * 32]` = 14,336 B.
    // 5/6-bit: `max(stage_all[8 * 32 * 16], part[7 * 2 * 8 * 32])` = 16,384 B (reused across barrier).
    QS_STATIC_CONSTEXPR int kSmemBytesDirect = 7 * 2 * 8 * 32 * 4;  // 14,336 B
    QS_STATIC_CONSTEXPR int kSmemBytesWiden = 8 * 32 * 16 * 4;      // 16,384 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BITS, int GS, bool TILED>
    static QS_DEVICE QS_FORCEINLINE void widen_group(
        const device uint32_t* wcol,
        int g,
        bool col_ok,
        uint lane,
        threadgroup uint32_t* stage
    ) {
        constexpr int WPG = (GS * BITS) / 32;
        const size_t g_base = size_t(g) * size_t(TILED ? 32 * WPG : WPG);
        #pragma clang loop unroll(full)
        for (int c = 0; c < GS / 4; ++c) {
            const int bit = 4 * BITS * c;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            uint32_t lo = (col_ok && wi < WPG) ? wcol[g_base + size_t(wi)] : 0u;
            uint32_t word = lo >> sh;
            if (sh + 4 * BITS > 32) {
                uint32_t hi = (col_ok && (wi + 1) < WPG) ? wcol[g_base + size_t(wi + 1)] : 0u;
                word |= hi << (32 - sh);
            }
            constexpr uint32_t m2 = (1u << (2 * BITS)) - 1u;
            constexpr uint32_t m1 = (0x10001u << BITS) - 0x10001u;
            word = (word & m2) | (((word >> (2 * BITS)) & m2) << 16);
            word = (word & m1) | (((word >> BITS) & m1) << 8);
            stage[lane * uint(GS / 4) + uint(c)] = word;
        }
    }

    template <typename PT>
    static QS_DEVICE QS_FORCEINLINE void accum_block16(
        thread float4& c0,
        thread float4& c1,
        thread float4& c2,
        thread float4& c3,
        thread const PT& P,
        int base_off,
        float4 s0,
        float4 b0,
        float4 s1,
        float4 b1,
        float xs0,
        float xs1
    ) {
        c0 = metal::fma(s0, float4(P[base_off + 0],  P[base_off + 1],  P[base_off + 2],  P[base_off + 3]),  metal::fma(b0, float4(xs0), c0));
        c1 = metal::fma(s0, float4(P[base_off + 4],  P[base_off + 5],  P[base_off + 6],  P[base_off + 7]),  metal::fma(b0, float4(xs1), c1));
        c2 = metal::fma(s1, float4(P[base_off + 8],  P[base_off + 9],  P[base_off + 10], P[base_off + 11]), metal::fma(b1, float4(xs0), c2));
        c3 = metal::fma(s1, float4(P[base_off + 12], P[base_off + 13], P[base_off + 14], P[base_off + 15]), metal::fma(b1, float4(xs1), c3));
    }

    static QS_DEVICE QS_FORCEINLINE void reduce_and_store_block16(
        thread float4& c0,
        thread float4& c1,
        thread float4& c2,
        thread float4& c3,
        threadgroup float* part,
        device bfloat* Y,
        uint sg,
        uint lane,
        uint sk,
        int rb_t,
        int n0,
        int fm,
        int fn,
        int M,
        int N,
        bool barrier_after
    ) {
        if (sk > 1u) {
            if (sg > 0u) {
                const size_t base = size_t(sg - 1u) * 16u;
                part[(base + 0u) * 32u + lane]  = c0.x; part[(base + 1u) * 32u + lane]  = c0.y;
                part[(base + 2u) * 32u + lane]  = c0.z; part[(base + 3u) * 32u + lane]  = c0.w;
                part[(base + 4u) * 32u + lane]  = c1.x; part[(base + 5u) * 32u + lane]  = c1.y;
                part[(base + 6u) * 32u + lane]  = c1.z; part[(base + 7u) * 32u + lane]  = c1.w;
                part[(base + 8u) * 32u + lane]  = c2.x; part[(base + 9u) * 32u + lane]  = c2.y;
                part[(base + 10u) * 32u + lane] = c2.z; part[(base + 11u) * 32u + lane] = c2.w;
                part[(base + 12u) * 32u + lane] = c3.x; part[(base + 13u) * 32u + lane] = c3.y;
                part[(base + 14u) * 32u + lane] = c3.z; part[(base + 15u) * 32u + lane] = c3.w;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (sg == 0u) {
                for (uint s2 = 1u; s2 < sk; ++s2) {
                    const size_t base = size_t(s2 - 1u) * 16u;
                    c0.x += part[(base + 0u) * 32u + lane];  c0.y += part[(base + 1u) * 32u + lane];
                    c0.z += part[(base + 2u) * 32u + lane];  c0.w += part[(base + 3u) * 32u + lane];
                    c1.x += part[(base + 4u) * 32u + lane];  c1.y += part[(base + 5u) * 32u + lane];
                    c1.z += part[(base + 6u) * 32u + lane];  c1.w += part[(base + 7u) * 32u + lane];
                    c2.x += part[(base + 8u) * 32u + lane];  c2.y += part[(base + 9u) * 32u + lane];
                    c2.z += part[(base + 10u) * 32u + lane]; c2.w += part[(base + 11u) * 32u + lane];
                    c3.x += part[(base + 12u) * 32u + lane]; c3.y += part[(base + 13u) * 32u + lane];
                    c3.z += part[(base + 14u) * 32u + lane]; c3.w += part[(base + 15u) * 32u + lane];
                }
            }
            if (barrier_after) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (sg == 0u) {
            const int m0 = rb_t + fm;
            const int m1 = rb_t + fm + 8;
            const int c_lo = n0 + fn;
            const int c_hi = n0 + 16 + fn;
            if (m0 < M && c_lo < N) {
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(&Y[m0 * N + c_lo]) =
                    metal::vec<bfloat, 4>(bfloat(c0.x), bfloat(c0.y), bfloat(c0.z), bfloat(c0.w));
            }
            if (m1 < M && c_lo < N) {
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(&Y[m1 * N + c_lo]) =
                    metal::vec<bfloat, 4>(bfloat(c1.x), bfloat(c1.y), bfloat(c1.z), bfloat(c1.w));
            }
            if (m0 < M && c_hi < N) {
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(&Y[m0 * N + c_hi]) =
                    metal::vec<bfloat, 4>(bfloat(c2.x), bfloat(c2.y), bfloat(c2.z), bfloat(c2.w));
            }
            if (m1 < M && c_hi < N) {
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(&Y[m1 * N + c_hi]) =
                    metal::vec<bfloat, 4>(bfloat(c3.x), bfloat(c3.y), bfloat(c3.z), bfloat(c3.w));
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        constexpr int BITS = Loader::kBits;
        constexpr int GS = Loader::kGs;
        constexpr int TMR = Loader::kTmr;
        constexpr bool TILED = Loader::kTiled;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const short qid = short(lane >> 2);
        const int fm = int((qid & 4) | short((lane >> 1) & 3));
        const int fn = int(((qid & 2) | short(lane & 1)) * 4);

        const int M = int(p.qs__op_m_dim);
        const int N = tnx_fc_ln_n;
        const int K = tnx_fc_ln_k;
        const uint sk = tnx_fc_ln_sk;
        const uint sk_shift = tnx_fc_ln_sk_shift;
        const int KG = K / GS;
        const int n0 = int(QS_BLOCK_IDX_X()) * 32;
        const int rb = int(QS_BLOCK_IDX_Y()) * 16 * TMR;
        const int g_begin = int((sg * uint(KG)) >> sk_shift);
        const int g_end = int(((sg + 1u) * uint(KG)) >> sk_shift);

        const device bfloat* X = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device uchar* W_bytes = reinterpret_cast<const device uchar*>(b.qs__op_w_q);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        constexpr auto desc = matmul2d_descriptor(
            16 * TMR, 32, GS, false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, metal::execution_simdgroup> op;

        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA(
            const_cast<device bfloat*>(X) + int64_t(rb) * K,
            metal::dextents<int32_t, 2>(K, M - rb));

        // Row sums setup (lane 2r + h adds half h of row r, then low + high).
        const int xr = int(lane >> 1);
        const int xh = int(lane & 1u);
        const bool xlive0 = (rb + xr) < M;
        const device bfloat* xp0 = X + size_t(xlive0 ? rb + xr : 0) * size_t(K) + size_t(xh * (GS / 2));
        const bool xlive1 = (TMR > 1) && ((rb + 16 + xr) < M);
        const device bfloat* xp1 = X + size_t(xlive1 ? rb + 16 + xr : 0) * size_t(K) + size_t(xh * (GS / 2));

        const bool colok0 = (n0 + fn) < N;
        const bool colok1 = (n0 + 16 + fn) < N;

        float4 c0_0 = float4(0.0f), c0_1 = float4(0.0f), c0_2 = float4(0.0f), c0_3 = float4(0.0f);
        float4 c1_0 = float4(0.0f), c1_1 = float4(0.0f), c1_2 = float4(0.0f), c1_3 = float4(0.0f);

        for (int g = g_begin; g < g_end; ++g) {
            float half_sum0 = 0.0f;
            if (xlive0) {
                for (int i = 0; i < GS / 2; ++i) half_sum0 += float(xp0[g * GS + i]);
            }
            const float other0 = metal::simd_shuffle_xor(half_sum0, ushort(1));
            const float row_sum0 = xh ? (other0 + half_sum0) : (half_sum0 + other0);

            float row_sum1 = 0.0f;
            if constexpr (TMR > 1) {
                float half_sum1 = 0.0f;
                if (xlive1) {
                    for (int i = 0; i < GS / 2; ++i) half_sum1 += float(xp1[g * GS + i]);
                }
                const float other1 = metal::simd_shuffle_xor(half_sum1, ushort(1));
                row_sum1 = xh ? (other1 + half_sum1) : (half_sum1 + other1);
            }

            uint4 q0, q1;
            if constexpr (TILED) {
                const int n_tot = tnx_fc_ln_n_tot;
                const int r0 = tnx_fc_ln_r0;
                const int half_kg = KG >> 1;
                const device uint4* sbv = reinterpret_cast<const device uint4*>(
                    g < half_kg ? b.qs__op_st_in : b.qs__op_bt_in);
                const size_t row_off = size_t(g - (g < half_kg ? 0 : half_kg)) * size_t(n_tot) + size_t(r0 + n0);
                q0 = colok0 ? sbv[(row_off + size_t(fn)) >> 2] : uint4(0);
                q1 = colok1 ? sbv[(row_off + size_t(16 + fn)) >> 2] : uint4(0);
            } else {
                const device uint4* sbv = reinterpret_cast<const device uint4*>(b.qs__op_sb_t);
                const size_t row_off = size_t(g) * size_t(N) + size_t(n0);
                q0 = colok0 ? sbv[(row_off + size_t(fn)) >> 2] : uint4(0);
                q1 = colok1 ? sbv[(row_off + size_t(16 + fn)) >> 2] : uint4(0);
            }
            const metal::vec<bfloat, 8> v0 = as_type<metal::vec<bfloat, 8>>(q0);
            const metal::vec<bfloat, 8> v1 = as_type<metal::vec<bfloat, 8>>(q1);
            const float4 s0 = float4(float(v0[0]), float(v0[2]), float(v0[4]), float(v0[6]));
            const float4 b0 = float4(float(v0[1]), float(v0[3]), float(v0[5]), float(v0[7]));
            const float4 s1 = float4(float(v1[0]), float(v1[2]), float(v1[4]), float(v1[6]));
            const float4 b1 = float4(float(v1[1]), float(v1[3]), float(v1[5]), float(v1[7]));

            auto a = tA.slice(g * GS, 0);

            if constexpr (BITS == 4 && !TILED) {
                metal::tensor<device uint4b_format, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
                    const_cast<device uchar*>(W_bytes), metal::dextents<int32_t, 2>(K, N));
                auto bt = tB.slice(g * GS, n0);
                auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bt), float>();
                op.run(a, bt, P);
                const float xs0_0 = metal::simd_shuffle(row_sum0, ushort(2 * fm));
                const float xs1_0 = metal::simd_shuffle(row_sum0, ushort(2 * (fm + 8)));
                accum_block16(c0_0, c0_1, c0_2, c0_3, P, 0, s0, b0, s1, b1, xs0_0, xs1_0);
                if constexpr (TMR > 1) {
                    const float xs0_1 = metal::simd_shuffle(row_sum1, ushort(2 * fm));
                    const float xs1_1 = metal::simd_shuffle(row_sum1, ushort(2 * (fm + 8)));
                    accum_block16(c1_0, c1_1, c1_2, c1_3, P, 16, s0, b0, s1, b1, xs0_1, xs1_1);
                }
            } else if constexpr (BITS == 4 && TILED) {
                const int tile_idx = (tnx_fc_ln_r0 >> 5) + int(QS_BLOCK_IDX_X());
                metal::tensor<device uint4b_format, metal::dextents<int32_t, 2>, metal::tensor_inline> bt(
                    const_cast<device uchar*>(W_bytes) + int64_t(tile_idx * KG + g) * (32 * GS / 2),
                    metal::dextents<int32_t, 2>(GS, 32));
                auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bt), float>();
                op.run(a, bt, P);
                const float xs0_0 = metal::simd_shuffle(row_sum0, ushort(2 * fm));
                const float xs1_0 = metal::simd_shuffle(row_sum0, ushort(2 * (fm + 8)));
                accum_block16(c0_0, c0_1, c0_2, c0_3, P, 0, s0, b0, s1, b1, xs0_0, xs1_0);
                if constexpr (TMR > 1) {
                    const float xs0_1 = metal::simd_shuffle(row_sum1, ushort(2 * fm));
                    const float xs1_1 = metal::simd_shuffle(row_sum1, ushort(2 * (fm + 8)));
                    accum_block16(c1_0, c1_1, c1_2, c1_3, P, 16, s0, b0, s1, b1, xs0_1, xs1_1);
                }
            } else if constexpr (BITS == 8 && !TILED) {
                metal::tensor<device uint8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
                    const_cast<device uint8_t*>(reinterpret_cast<const device uint8_t*>(W_bytes)),
                    metal::dextents<int32_t, 2>(K, N));
                auto bt = tB.slice(g * GS, n0);
                auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bt), float>();
                op.run(a, bt, P);
                const float xs0_0 = metal::simd_shuffle(row_sum0, ushort(2 * fm));
                const float xs1_0 = metal::simd_shuffle(row_sum0, ushort(2 * (fm + 8)));
                accum_block16(c0_0, c0_1, c0_2, c0_3, P, 0, s0, b0, s1, b1, xs0_0, xs1_0);
                if constexpr (TMR > 1) {
                    const float xs0_1 = metal::simd_shuffle(row_sum1, ushort(2 * fm));
                    const float xs1_1 = metal::simd_shuffle(row_sum1, ushort(2 * (fm + 8)));
                    accum_block16(c1_0, c1_1, c1_2, c1_3, P, 16, s0, b0, s1, b1, xs0_1, xs1_1);
                }
            } else if constexpr (BITS == 8 && TILED) {
                const int tile_idx = (tnx_fc_ln_r0 >> 5) + int(QS_BLOCK_IDX_X());
                metal::tensor<device uint8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> bt(
                    const_cast<device uint8_t*>(reinterpret_cast<const device uint8_t*>(W_bytes)) +
                        int64_t(tile_idx * KG + g) * (32 * GS),
                    metal::dextents<int32_t, 2>(GS, 32));
                auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bt), float>();
                op.run(a, bt, P);
                const float xs0_0 = metal::simd_shuffle(row_sum0, ushort(2 * fm));
                const float xs1_0 = metal::simd_shuffle(row_sum0, ushort(2 * (fm + 8)));
                accum_block16(c0_0, c0_1, c0_2, c0_3, P, 0, s0, b0, s1, b1, xs0_0, xs1_0);
                if constexpr (TMR > 1) {
                    const float xs0_1 = metal::simd_shuffle(row_sum1, ushort(2 * fm));
                    const float xs1_1 = metal::simd_shuffle(row_sum1, ushort(2 * (fm + 8)));
                    accum_block16(c1_0, c1_1, c1_2, c1_3, P, 16, s0, b0, s1, b1, xs0_1, xs1_1);
                }
            } else {
                // 5-bit and 6-bit widened into per-SG threadgroup uint8 staging.
                constexpr int WPG = (GS * BITS) / 32;
                threadgroup uint32_t* stage = reinterpret_cast<threadgroup uint32_t*>(qs_smem) + sg * uint(32 * (GS / 4));
                const device uint32_t* w_u32 = reinterpret_cast<const device uint32_t*>(W_bytes);
                const device uint32_t* wcol = TILED
                    ? w_u32 + int64_t((tnx_fc_ln_r0 >> 5) + int(QS_BLOCK_IDX_X())) * int64_t(KG) * 32 * WPG + lane * uint(WPG)
                    : w_u32 + int64_t(n0 + int(lane)) * int64_t((K * BITS) / 32);
                widen_group<BITS, GS, TILED>(wcol, g, (n0 + int(lane)) < N, lane, stage);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                metal::tensor<threadgroup uint8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> bt(
                    reinterpret_cast<threadgroup uint8_t*>(stage),
                    metal::dextents<int32_t, 2>(GS, 32));
                auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bt), float>();
                op.run(a, bt, P);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                const float xs0_0 = metal::simd_shuffle(row_sum0, ushort(2 * fm));
                const float xs1_0 = metal::simd_shuffle(row_sum0, ushort(2 * (fm + 8)));
                accum_block16(c0_0, c0_1, c0_2, c0_3, P, 0, s0, b0, s1, b1, xs0_0, xs1_0);
                if constexpr (TMR > 1) {
                    const float xs0_1 = metal::simd_shuffle(row_sum1, ushort(2 * fm));
                    const float xs1_1 = metal::simd_shuffle(row_sum1, ushort(2 * (fm + 8)));
                    accum_block16(c1_0, c1_1, c1_2, c1_3, P, 16, s0, b0, s1, b1, xs0_1, xs1_1);
                }
            }
        }

        // Reuse `qs_smem` for K-slice reduction after all SGs finish reading `stage`.
        if constexpr (BITS != 4 && BITS != 8) {
            if (sk > 1u) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        threadgroup float* part = reinterpret_cast<threadgroup float*>(qs_smem);
        reduce_and_store_block16(c0_0, c0_1, c0_2, c0_3, part, Y, sg, lane, sk, rb, n0, fm, fn, M, N, TMR > 1);
        if constexpr (TMR > 1) {
            reduce_and_store_block16(c1_0, c1_1, c1_2, c1_3, part, Y, sg, lane, sk, rb + 16, n0, fm, fn, M, N, false);
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LANE_QMM_NARROW_CORE_QKH_HPP
