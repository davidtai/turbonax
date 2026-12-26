// SPDX-License-Identifier: Apache-2.0
// Isolated F5a v1-layout HINT8 3D MoE cores (`groups/nax_int8/`):
//   - `Hint8MoeV1CoopCore` (`src/w8a8/hint8_moe.metal` mode 3, `FG=256`, `MAP in {0, 1}`, `bf16` out):
//     Uses `BM=64, BN=128, NSG=8`, direct-device `tW` `metal::tensor`, `tiles/tcount/rmap`, and
//     bank-padded `ot[32][132]` epilogue (distinct from served `NaxInt8MoeCore`'s `BM=64, BN=64, NSG=4`
//     SMEM-staged W geometry). Single `fold_coop_tile<CAP>` helper shared by both direct and mapped paths.
//   - `Hint8MoeV1GemvCore` (`src/w8a8/hint8_moe.metal` mode 4, `bf16` out):
//     Coalesced `uint4` gather-GEMV over pre-rotated f32 `X_ROT` (`K % 512 == 0`, 0 SMEM, 0 allocas).
//
// Isolated from served `nax_int8_moe_core.qkh.hpp` so served MoE shaders stay byte-for-byte
// AIR-identical to `main` and declare zero new function constants.

#ifndef QS_NAX_INT8_F5A_MOE_CORE_QKH_HPP
#define QS_NAX_INT8_F5A_MOE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

constant uint tnx_fc_n8m_n [[function_constant(200)]];
constant uint tnx_fc_n8m_k [[function_constant(201)]];
constant uint tnx_fc_n8m_ktop [[function_constant(203)]];
constant uint tnx_fc_n8m_s1 [[function_constant(204)]];
#endif

#include "nax_int8/nax_int8_f5a_common.qkh.hpp"

namespace qs_hooks {

template <bool kMapVal>
struct Hint8MoeV1CoopLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kMap = kMapVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return (float)ctx.qs__op_xq[ctx.col_idx];
    }
};

struct Hint8MoeV1CoopDirectLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kMap = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Hint8MoeV1CoopLoaderImpl<false>::apply(ctx);
    }
};

struct Hint8MoeV1CoopMappedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kMap = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Hint8MoeV1CoopLoaderImpl<true>::apply(ctx);
    }
};

struct Hint8MoeV1GemvLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// `hint8_moe.metal` mode 3 (`coopGemmB256`, `FG=256`, `MAP in {0, 1}`, `bf16` out).
struct Hint8MoeV1CoopCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::kMap ? 32768u : 24576u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP, typename CoopT>
    static QS_DEVICE QS_FORCEINLINE ulong held_mask(thread CoopT& cT, thread bool& hover) {
        ulong hm = 0ul;
        const int cap_n = int(cT.get_capacity());
        if (cap_n > CAP) hover = true;
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
            if (int(i) < cap_n && cT.is_valid_element(i)) hm |= (1ul << i);
        }
        return hm;
    }

    /// Single-owner scale-fold FMA loop shared by both direct (`MAP=0`) and mapped (`MAP=1`) paths.
    template <int CAP, typename CoopT>
    static QS_DEVICE QS_FORCEINLINE void fold_coop_tile(
        thread CoopT& cT,
        thread float (&acc)[CAP],
        const threadgroup float* xs_t,
        const threadgroup float* ws_t,
        ulong hm,
        bool hfull,
        int KG,
        int g
    ) {
        if (hfull) {
#pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
                const auto idx = cT.get_multidimensional_index(i);
                acc[i] = metal::fma(float(cT[i]), xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g], acc[i]);
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto idx = cT.get_multidimensional_index(i);
                    acc[i] = metal::fma(float(cT[i]), xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g], acc[i]);
                }
            }
        }
    }

    template <typename OutT, typename CoopT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v1_coop(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        thread CoopT& cT,
        const thread float (&acc)[32],
        ulong hm,
        bool hfull,
        bool hover,
        int row_start,
        int tile_rows,
        int n0,
        int N,
        uint tid
    ) {
        constexpr int BM = 64, BN = 128, CAP = 32, OTP = BN + 4;
        threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
        for (int h = 0; h < BM / 32; ++h) {
            if (32 * h >= tile_rows) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hfull) {
#pragma clang loop unroll(full)
                for (short i = 0; i < CAP; ++i) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const int r = int(idx[1]) - 32 * h;
                    if (r >= 0 && r < 32) ot[r * OTP + int(idx[0])] = hover ? as_type<float>(0x7fc00000u) : acc[i];
                }
            } else {
#pragma clang loop unroll(full)
                for (short i = 0; i < CAP; ++i) {
                    if (((hm >> i) & 1ul) != 0ul) {
                        const auto idx = cT.get_multidimensional_index(i);
                        const int r = int(idx[1]) - 32 * h;
                        if (r >= 0 && r < 32) ot[r * OTP + int(idx[0])] = hover ? as_type<float>(0x7fc00000u) : acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(tid) / 8;
            const int c0 = 16 * (int(tid) % 8);
            const int row = 32 * h + lr;
            if (tid < 256u && row < tile_rows) {
                device OutT* dst = reinterpret_cast<device OutT*>(b.qs__op_y) +
                    size_t(row_start + row) * size_t(N) + size_t(n0 + c0);
#pragma clang loop unroll(full)
                for (short q = 0; q < 4; ++q) {
                    metal::vec<OutT, 4> out_v;
#pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) out_v[c] = OutT(ot[lr * OTP + c0 + 4 * q + c]);
                    *reinterpret_cast<device metal::vec<OutT, 4>*>(dst + 4 * q) = out_v;
                }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::store_t::OutT OutT;
        constexpr bool MAP = Binding::in_t::kMap;
        constexpr int FG = 256;
        constexpr int BM = 64, BN = 128, NSG = 8, NT = 32 * NSG, CAP = 32;
        constexpr int AK = MAP ? 128 : FG;
        constexpr int SPA = FG / AK;
        constexpr int C_A = MAP ? (2 * BM * AK) : 0;

        const int N = int(tnx_fc_n8m_n);
        const int K = int(tnx_fc_n8m_k);
        const int KG = K / FG;
        const int NSL = K / AK;
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint tile = uint(QS_BLOCK_IDX_Y());
        if (tile >= b.qs__op_tcount[0]) return;

        const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
        const int row_start = int(td.x);
        const uint ex = td.y;
        const int tile_rows = int(td.z);
        const int n0 = int(QS_BLOCK_IDX_X()) * BN;

        float acc[CAP];
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;
        bool hover = false;

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem + C_A);
        threadgroup float* ws_t = xs_t + BM * KG;
        const size_t xs_rows = size_t(p.qs__op_xs_rows);
        for (uint i = tid; i < uint(BM * KG); i += uint(NT)) {
            const int g = int(i) / BM;
            const int xr_raw = int(i) % BM;
            const int xr = (xr_raw < (tile_rows - 1)) ? xr_raw : (tile_rows - 1);
            size_t x_row;
            if constexpr (MAP) {
                x_row = size_t(b.qs__op_rmap[row_start + xr]);
            } else {
                x_row = size_t(row_start + xr);
            }
            xs_t[xr_raw * KG + g] = b.qs__op_xs[size_t(g) * xs_rows + x_row];
        }
        for (uint i = tid; i < uint(BN * KG); i += uint(NT)) {
            ws_t[i] = b.qs__op_ws[(size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG) + size_t(i)];
        }

        metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tW(
            const_cast<device int8_t*>(b.qs__op_w) + (size_t(ex) * size_t(N) + size_t(n0)) * size_t(K),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({1, K})
        );

        constexpr auto desc_mul = matmul2d_descriptor(
            BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc_mul, execution_simdgroups<NSG>> op;

        if constexpr (MAP) {
            constexpr auto desc_acc = matmul2d_descriptor(
                BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
            );
            matmul2d<desc_acc, execution_simdgroups<NSG>> op_acc;
            using a_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, AK, BM>, metal::tensor_inline>;
            threadgroup int8_t* abuf = reinterpret_cast<threadgroup int8_t*>(smem);
            const int ar_raw = int(tid) / 4;
            const int ar = (ar_raw < (tile_rows - 1)) ? ar_raw : (tile_rows - 1);
            const size_t a_row = size_t(b.qs__op_rmap[row_start + ar]);
            const device uint4* asrc = reinterpret_cast<const device uint4*>(
                b.qs__op_xq + a_row * size_t(K) + size_t(tid % 4u) * 32u
            );
            threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(
                abuf + (tid / 4u) * uint(AK) + (tid % 4u) * 32u
            );
            uint4 r0 = asrc[0];
            uint4 r1 = asrc[1];
            adst[0] = r0;
            adst[1] = r1;

            auto cT = op.template get_destination_cooperative_tensor<
                a_tensor, decltype(tW.template slice<AK, BN>(0, 0)), int
            >();
            const ulong hm = held_mask<CAP>(cT, hover);
            const bool hfull = (hm == ((1ul << CAP) - 1ul));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int sl = 0; sl < NSL; ++sl) {
                const bool more = (sl + 1 < NSL);
                if (more) {
                    r0 = asrc[((sl + 1) * AK) / 16];
                    r1 = asrc[((sl + 1) * AK) / 16 + 1];
                }
                a_tensor sA(abuf + (sl & 1) * (BM * AK), metal::extents<int, AK, BM>(), metal::array<int, 2>({1, AK}));
                auto sW = tW.template slice<AK, BN>(sl * AK, 0);
                if ((sl & 1) == 0) {
                    op.run(sA, sW, cT);
                } else {
                    op_acc.run(sA, sW, cT);
                    fold_coop_tile<CAP>(cT, acc, xs_t, ws_t, hm, hfull, KG, sl / SPA);
                }
                if (more) {
                    threadgroup uint4* nd = reinterpret_cast<threadgroup uint4*>(
                        reinterpret_cast<threadgroup int8_t*>(adst) + ((sl + 1) & 1) * (BM * AK)
                    );
                    nd[0] = r0;
                    nd[1] = r1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            store_v1_coop<OutT>(b, smem, cT, acc, hm, hfull, hover, row_start, tile_rows, n0, N, tid);
        } else {
            metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tX(
                const_cast<device int8_t*>(b.qs__op_xq) + size_t(row_start) * size_t(K),
                metal::dextents<int32_t, 2>(K, tile_rows),
                metal::array<int32_t, 2>({1, K})
            );
            auto cT = op.template get_destination_cooperative_tensor<
                decltype(tX.template slice<AK, BM>(0, 0)),
                decltype(tW.template slice<AK, BN>(0, 0)),
                int
            >();
            const ulong hm = held_mask<CAP>(cT, hover);
            const bool hfull = (hm == ((1ul << CAP) - 1ul));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int g = 0; g < KG; ++g) {
                auto sA = tX.template slice<AK, BM>(g * AK, 0);
                auto sW = tW.template slice<AK, BN>(g * AK, 0);
                op.run(sA, sW, cT);
                fold_coop_tile<CAP>(cT, acc, xs_t, ws_t, hm, hfull, KG, g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_v1_coop<OutT>(b, smem, cT, acc, hm, hfull, hover, row_start, tile_rows, n0, N, tid);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// `hint8_moe.metal` mode 4 (`moeGemvB256`): coalesced uint4 gather-GEMV over pre-rotated f32 `X_ROT`
/// (`K >= 512 && K % 512 == 0`, 0 SMEM, 0 allocas, exact v1 `IS_STAGE1 in {0, 1}` & `bf16` out).
struct Hint8MoeV1GemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t::OutT OutT;
        const int N = int(tnx_fc_n8m_n);
        const int K = int(tnx_fc_n8m_k);
        const uint K_TOP = tnx_fc_n8m_ktop;
        const bool is_stage1 = (tnx_fc_n8m_s1 != 0u);

        const uint sgid = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int n = int(QS_BLOCK_IDX_X()) * 8 + int(sgid);
        if (n >= N) return;

        const uint pair = uint(QS_BLOCK_IDX_Y());
        const uint ex = b.qs__op_inds[pair];
        const uint x_row = is_stage1 ? (pair / K_TOP) : pair;

        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const device int8_t* w_row = b.qs__op_w + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K);
        const device float* ws_row = b.qs__op_ws + (size_t(ex) * size_t(N) + size_t(n)) * size_t(K / 256);
        const device float* x_ptr = b.qs__op_x_rot + size_t(x_row) * size_t(K);

        float acc = 0.0f;
        const int n_pairs = K / 512;
        for (int step = 0; step < n_pairs; ++step) {
            const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
            const uint g = uint(step) * 2u + half_sg;
            const uint4 wq = *reinterpret_cast<const device uint4*>(w_row + k0);
            const float4 x0 = *reinterpret_cast<const device float4*>(x_ptr + k0);
            const float4 x1 = *reinterpret_cast<const device float4*>(x_ptr + k0 + 4u);
            const float4 x2 = *reinterpret_cast<const device float4*>(x_ptr + k0 + 8u);
            const float4 x3 = *reinterpret_cast<const device float4*>(x_ptr + k0 + 12u);
            const char4 c0 = as_type<char4>(wq.x);
            const char4 c1 = as_type<char4>(wq.y);
            const char4 c2 = as_type<char4>(wq.z);
            const char4 c3 = as_type<char4>(wq.w);
            const float dot_val =
                float(c0.x) * x0.x + float(c0.y) * x0.y + float(c0.z) * x0.z + float(c0.w) * x0.w +
                float(c1.x) * x1.x + float(c1.y) * x1.y + float(c1.z) * x1.z + float(c1.w) * x1.w +
                float(c2.x) * x2.x + float(c2.y) * x2.y + float(c2.z) * x2.z + float(c2.w) * x2.w +
                float(c3.x) * x3.x + float(c3.y) * x3.y + float(c3.z) * x3.z + float(c3.w) * x3.w;
            acc = metal::fma(dot_val, ws_row[g], acc);
        }
        const float total = metal::simd_sum(acc);
        if (lane == 0u) {
            reinterpret_cast<device OutT*>(b.qs__op_y)[size_t(pair) * size_t(N) + size_t(n)] = OutT(total);
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_F5A_MOE_CORE_QKH_HPP
