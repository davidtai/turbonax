// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Row-Exact Cooperative 64-Column 4-Bit Lane QMM Core
// (`LaneQmmCoopCore`).
//
// Computes `Y[M, N] = X[M, K] @ dequant_4b(W, S, B)^T` in `bfloat16` for 1..128 rows
// (`N % 64 == 0`) with row-exact invariance using two cooperative simdgroups per K slice
// (`execution_simdgroups<2>`, `16 * TMR x 64 x GS` `matmul2d` over `uint4b_format`).
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): compile-time `(kGs, kTmr, kTiled, kMaxSk)` trait struct.
//   - `store` slot (`Store`): `LaneQmmStoreBf16`.
//   - Model-fixed `(n_dim, k_dim, sk, sk_shift, n_tot, r0)` are bound via fail-closed Metal
//     `[[function_constant]]`s; runtime `Params` carries only `m_dim`.
//
// Bit-identical to TurboNAX v1 `src/qmm/lane_qmm_coop_{head,body}.metal`.
// Shared memory: 12,288 B (`kMaxSk = 4`) or 28,672 B (`kMaxSk = 8`).

#ifndef QS_LANE_QMM_COOP_CORE_QKH_HPP
#define QS_LANE_QMM_COOP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_lc_n        [[function_constant(6)]];
constant int  tnx_fc_lc_k        [[function_constant(7)]];
constant uint tnx_fc_lc_sk       [[function_constant(8)]];
constant uint tnx_fc_lc_sk_shift [[function_constant(9)]];
constant int  tnx_fc_lc_n_tot    [[function_constant(10)]];
constant int  tnx_fc_lc_r0       [[function_constant(11)]];
#endif

namespace qs_hooks {

#define QS_DEFINE_LANE_COOP_LOADER(Name, Gs, Tmr, Tiled, MaxSk) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kGs = Gs; \
        QS_STATIC_CONSTEXPR int kTmr = Tmr; \
        QS_STATIC_CONSTEXPR bool kTiled = Tiled; \
        QS_STATIC_CONSTEXPR int kMaxSk = MaxSk; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }

// Plain MLX layout (`GS in {32, 64}`, `TMR in {1, 2}`, `MaxSk in {4, 8}`)
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG32T1Sk4, 32, 1, false, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG32T2Sk4, 32, 2, false, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG64T1Sk4, 64, 1, false, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG64T2Sk4, 64, 2, false, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG32T1Sk8, 32, 1, false, 8);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG32T2Sk8, 32, 2, false, 8);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG64T1Sk8, 64, 1, false, 8);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopPlainG64T2Sk8, 64, 2, false, 8);

// Tiled layout (`GS == 64`, `TMR in {1, 2}`, `MaxSk in {4, 8}`)
QS_DEFINE_LANE_COOP_LOADER(LaneCoopTiledG64T1Sk4, 64, 1, true, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopTiledG64T2Sk4, 64, 2, true, 4);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopTiledG64T1Sk8, 64, 1, true, 8);
QS_DEFINE_LANE_COOP_LOADER(LaneCoopTiledG64T2Sk8, 64, 2, true, 8);

#undef QS_DEFINE_LANE_COOP_LOADER

} // namespace qs_hooks

namespace qs_cores {

struct LaneQmmCoopCore {
    QS_STATIC_CONSTEXPR int kSmemBytesSk4 = 3 * 16 * 64 * 4; // 12,288 B
    QS_STATIC_CONSTEXPR int kSmemBytesSk8 = 7 * 16 * 64 * 4; // 28,672 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename PT>
    static QS_DEVICE QS_FORCEINLINE void init_one(
        thread const PT& P,
        short idx,
        short p_cap,
        thread short& c_out,
        thread short& r_out,
        thread uint32_t& hm
    ) {
        if (idx < p_cap && P.is_valid_element(idx)) {
            const auto ids = P.get_multidimensional_index(idx);
            c_out = short(ids[0]);
            r_out = short(ids[1]);
            hm |= (1u << uint(idx));
        } else {
            c_out = 0;
            r_out = 0;
        }
    }

    template <typename PT>
    static QS_DEVICE QS_FORCEINLINE void init_quad4(
        thread const PT& P,
        short base_i,
        short p_cap,
        thread short4& ec,
        thread short4& er,
        thread uint32_t& hm
    ) {
        short c0, c1, c2, c3, r0, r1, r2, r3;
        init_one(P, base_i + 0, p_cap, c0, r0, hm);
        init_one(P, base_i + 1, p_cap, c1, r1, hm);
        init_one(P, base_i + 2, p_cap, c2, r2, hm);
        init_one(P, base_i + 3, p_cap, c3, r3, hm);
        ec = short4(c0, c1, c2, c3);
        er = short4(r0, r1, r2, r3);
    }

    template <int TMR, typename PT>
    static QS_DEVICE QS_FORCEINLINE float accum_one(
        float acc,
        thread const PT& P,
        short idx,
        short col,
        short row,
        uint32_t hm,
        const device uint32_t* sb_ptr,
        size_t sb_row_off,
        float row_sum0,
        float row_sum1
    ) {
        if ((hm & (1u << uint(idx))) != 0u) {
            const metal::vec<bfloat, 2> sb =
                as_type<metal::vec<bfloat, 2>>(sb_ptr[sb_row_off + size_t(col)]);
            const float sv = float(sb[0]);
            const float bv = float(sb[1]);
            const float rs = (TMR > 1 && row >= 16) ? row_sum1 : row_sum0;
            const float xs = metal::simd_shuffle(rs, ushort(2 * (row & 15)));
            return metal::fma(sv, P[idx], metal::fma(bv, xs, acc));
        }
        return acc;
    }

    template <int TMR, typename PT>
    static QS_DEVICE QS_FORCEINLINE float4 accum_quad4(
        float4 acc,
        thread const PT& P,
        short base_i,
        short4 ec,
        short4 er,
        uint32_t hm,
        const device uint32_t* sb_ptr,
        size_t sb_row_off,
        float row_sum0,
        float row_sum1
    ) {
        return float4(
            accum_one<TMR>(acc.x, P, base_i + 0, ec.x, er.x, hm, sb_ptr, sb_row_off, row_sum0, row_sum1),
            accum_one<TMR>(acc.y, P, base_i + 1, ec.y, er.y, hm, sb_ptr, sb_row_off, row_sum0, row_sum1),
            accum_one<TMR>(acc.z, P, base_i + 2, ec.z, er.z, hm, sb_ptr, sb_row_off, row_sum0, row_sum1),
            accum_one<TMR>(acc.w, P, base_i + 3, ec.w, er.w, hm, sb_ptr, sb_row_off, row_sum0, row_sum1));
    }

    static QS_DEVICE QS_FORCEINLINE void reduce_block16(
        thread float4& v0,
        thread float4& v1,
        thread float4& v2,
        thread float4& v3,
        threadgroup float* part,
        uint slice,
        uint tip,
        uint sk,
        bool barrier_after
    ) {
        if (slice > 0u) {
            const uint base = (slice - 1u) * 16u;
            part[(base + 0u) * 64u + tip]  = v0.x; part[(base + 1u) * 64u + tip]  = v0.y;
            part[(base + 2u) * 64u + tip]  = v0.z; part[(base + 3u) * 64u + tip]  = v0.w;
            part[(base + 4u) * 64u + tip]  = v1.x; part[(base + 5u) * 64u + tip]  = v1.y;
            part[(base + 6u) * 64u + tip]  = v1.z; part[(base + 7u) * 64u + tip]  = v1.w;
            part[(base + 8u) * 64u + tip]  = v2.x; part[(base + 9u) * 64u + tip]  = v2.y;
            part[(base + 10u) * 64u + tip] = v2.z; part[(base + 11u) * 64u + tip] = v2.w;
            part[(base + 12u) * 64u + tip] = v3.x; part[(base + 13u) * 64u + tip] = v3.y;
            part[(base + 14u) * 64u + tip] = v3.z; part[(base + 15u) * 64u + tip] = v3.w;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (slice == 0u) {
            for (uint s2 = 1u; s2 < sk; ++s2) {
                const uint base = (s2 - 1u) * 16u;
                v0.x += part[(base + 0u) * 64u + tip];  v0.y += part[(base + 1u) * 64u + tip];
                v0.z += part[(base + 2u) * 64u + tip];  v0.w += part[(base + 3u) * 64u + tip];
                v1.x += part[(base + 4u) * 64u + tip];  v1.y += part[(base + 5u) * 64u + tip];
                v1.z += part[(base + 6u) * 64u + tip];  v1.w += part[(base + 7u) * 64u + tip];
                v2.x += part[(base + 8u) * 64u + tip];  v2.y += part[(base + 9u) * 64u + tip];
                v2.z += part[(base + 10u) * 64u + tip]; v2.w += part[(base + 11u) * 64u + tip];
                v3.x += part[(base + 12u) * 64u + tip]; v3.y += part[(base + 13u) * 64u + tip];
                v3.z += part[(base + 14u) * 64u + tip]; v3.w += part[(base + 15u) * 64u + tip];
            }
        }
        if (barrier_after) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    static QS_DEVICE QS_FORCEINLINE void store_one(
        float val,
        short idx,
        short col,
        short row,
        uint32_t hm,
        bool over,
        device bfloat* Y,
        int rb,
        int n0,
        int M,
        int N
    ) {
        if ((hm & (1u << uint(idx))) != 0u) {
            const int m = rb + int(row);
            const int n = n0 + int(col);
            if (m < M) Y[m * N + n] = static_cast<bfloat>(over ? TNX_NAN : val);
        }
    }

    static QS_DEVICE QS_FORCEINLINE void store_quad4(
        float4 val,
        short base_i,
        short4 ec,
        short4 er,
        uint32_t hm,
        bool over,
        device bfloat* Y,
        int rb,
        int n0,
        int M,
        int N
    ) {
        store_one(val.x, base_i + 0, ec.x, er.x, hm, over, Y, rb, n0, M, N);
        store_one(val.y, base_i + 1, ec.y, er.y, hm, over, Y, rb, n0, M, N);
        store_one(val.z, base_i + 2, ec.z, er.z, hm, over, Y, rb, n0, M, N);
        store_one(val.w, base_i + 3, ec.w, er.w, hm, over, Y, rb, n0, M, N);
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
        constexpr int GS = Loader::kGs;
        constexpr int TMR = Loader::kTmr;
        constexpr bool TILED = Loader::kTiled;
        constexpr int CAP = 16 * TMR;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint slice = sg >> 1;
        const uint tip = ((sg & 1u) << 5) | lane;

        const int M = int(p.qs__op_m_dim);
        const int N = tnx_fc_lc_n;
        const int K = tnx_fc_lc_k;
        const uint sk = tnx_fc_lc_sk;
        const uint sk_shift = tnx_fc_lc_sk_shift;
        const int KG = K / GS;
        const int n0 = int(QS_BLOCK_IDX_X()) * 64;
        const int rb = int(QS_BLOCK_IDX_Y()) * 16 * TMR;
        const int g_begin = int((slice * uint(KG)) >> sk_shift);
        const int g_end = int(((slice + 1u) * uint(KG)) >> sk_shift);

        const device bfloat* X = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device uchar* W_bytes = reinterpret_cast<const device uchar*>(b.qs__op_w_q);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        constexpr auto desc = matmul2d_descriptor(
            16 * TMR, 64, GS, false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, metal::execution_simdgroups<2>> op;

        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA(
            const_cast<device bfloat*>(X) + int64_t(rb) * K,
            metal::dextents<int32_t, 2>(K, M - rb));
        metal::tensor<device uint4b_format, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
            const_cast<device uchar*>(W_bytes),
            metal::dextents<int32_t, 2>(K, N));

        auto a0 = tA.slice(0, 0);
        auto b0 = tB.slice(0, 0);
        auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        const short p_cap = short(P.get_capacity());
        const bool over = (p_cap > short(CAP));
        uint32_t hm = 0u;
        short4 ec0 = short4(0), ec1 = short4(0), ec2 = short4(0), ec3 = short4(0);
        short4 ec4 = short4(0), ec5 = short4(0), ec6 = short4(0), ec7 = short4(0);
        short4 er0 = short4(0), er1 = short4(0), er2 = short4(0), er3 = short4(0);
        short4 er4 = short4(0), er5 = short4(0), er6 = short4(0), er7 = short4(0);
        init_quad4(P,  0, p_cap, ec0, er0, hm);
        init_quad4(P,  4, p_cap, ec1, er1, hm);
        init_quad4(P,  8, p_cap, ec2, er2, hm);
        init_quad4(P, 12, p_cap, ec3, er3, hm);
        if constexpr (TMR > 1) {
            init_quad4(P, 16, p_cap, ec4, er4, hm);
            init_quad4(P, 20, p_cap, ec5, er5, hm);
            init_quad4(P, 24, p_cap, ec6, er6, hm);
            init_quad4(P, 28, p_cap, ec7, er7, hm);
        }

        float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);
        float4 c4 = float4(0.0f), c5 = float4(0.0f), c6 = float4(0.0f), c7 = float4(0.0f);

        const int xr = int(lane >> 1);
        const int xh = int(lane & 1u);
        const bool xlive0 = (rb + xr) < M;
        const device bfloat* xp0 = X + int64_t(xlive0 ? rb + xr : 0) * K + xh * (GS / 2);
        const bool xlive1 = (TMR > 1) && ((rb + 16 + xr) < M);
        const device bfloat* xp1 = X + int64_t(xlive1 ? rb + 16 + xr : 0) * K + xh * (GS / 2);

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

            auto a = tA.slice(g * GS, 0);
            if constexpr (TILED) {
                const int tile_idx = (tnx_fc_lc_r0 >> 6) + int(QS_BLOCK_IDX_X());
                metal::tensor<device uint4b_format, metal::dextents<int32_t, 2>, metal::tensor_inline> bt(
                    const_cast<device uchar*>(W_bytes) + int64_t(tile_idx * KG + g) * (64 * GS / 2),
                    metal::dextents<int32_t, 2>(GS, 64));
                op.run(a, bt, P);
            } else {
                auto bt = tB.slice(g * GS, n0);
                op.run(a, bt, P);
            }

            const device uint32_t* sb_ptr;
            size_t sb_row_off;
            if constexpr (TILED) {
                const int n_tot = tnx_fc_lc_n_tot;
                const int r0 = tnx_fc_lc_r0;
                const int half_kg = KG >> 1;
                sb_ptr = reinterpret_cast<const device uint32_t*>(
                    g < half_kg ? b.qs__op_st_in : b.qs__op_bt_in);
                sb_row_off = size_t(g - (g < half_kg ? 0 : half_kg)) * size_t(n_tot) + size_t(r0 + n0);
            } else {
                sb_ptr = reinterpret_cast<const device uint32_t*>(b.qs__op_sb_t);
                sb_row_off = size_t(g) * size_t(N) + size_t(n0);
            }

            c0 = accum_quad4<TMR>(c0, P,  0, ec0, er0, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
            c1 = accum_quad4<TMR>(c1, P,  4, ec1, er1, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
            c2 = accum_quad4<TMR>(c2, P,  8, ec2, er2, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
            c3 = accum_quad4<TMR>(c3, P, 12, ec3, er3, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
            if constexpr (TMR > 1) {
                c4 = accum_quad4<TMR>(c4, P, 16, ec4, er4, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
                c5 = accum_quad4<TMR>(c5, P, 20, ec5, er5, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
                c6 = accum_quad4<TMR>(c6, P, 24, ec6, er6, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
                c7 = accum_quad4<TMR>(c7, P, 28, ec7, er7, hm, sb_ptr, sb_row_off, row_sum0, row_sum1);
            }
        }

        threadgroup float* part = reinterpret_cast<threadgroup float*>(qs_smem);
        if (sk > 1u) {
            reduce_block16(c0, c1, c2, c3, part, slice, tip, sk, TMR > 1);
            if constexpr (TMR > 1) {
                reduce_block16(c4, c5, c6, c7, part, slice, tip, sk, false);
            }
        }
        if (slice == 0u) {
            store_quad4(c0,  0, ec0, er0, hm, over, Y, rb, n0, M, N);
            store_quad4(c1,  4, ec1, er1, hm, over, Y, rb, n0, M, N);
            store_quad4(c2,  8, ec2, er2, hm, over, Y, rb, n0, M, N);
            store_quad4(c3, 12, ec3, er3, hm, over, Y, rb, n0, M, N);
            if constexpr (TMR > 1) {
                store_quad4(c4, 16, ec4, er4, hm, over, Y, rb, n0, M, N);
                store_quad4(c5, 20, ec5, er5, hm, over, Y, rb, n0, M, N);
                store_quad4(c6, 24, ec6, er6, hm, over, Y, rb, n0, M, N);
                store_quad4(c7, 28, ec7, er7, hm, over, Y, rb, n0, M, N);
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LANE_QMM_COOP_CORE_QKH_HPP
