// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Pluggable-Decoder Gathered MoE NAX Cores (`groups/gemm_gather/`).
// Bit-identical KGDAG port of `src/decoded_gather/gather_nax.metal` and `gather_nax_gu.metal`:
//   - `DecodedGatherCore`: plain 64 x 128 single-bank gathered MoE NAX GEMM.
//   - `DecodedGatherGuCore`: paired 64 x 64 gate+up gathered MoE NAX GEMM with clipped weighted SwiGLU.
//
// Both cores accept any swappable `RowDecoder` hook exposing:
//   - `kUnit` (weights per decoded unit, e.g. 32), `kUpb` (units per block, e.g. 1)
//   - `ElemT` (`bfloat` or `half`)
//   - `decode_unit(bank_ptr, row, rowb, blk, u, dst_tgp_row)`
// New GGUF / quantized row decoders plug into both cores without modifying core code.

#ifndef QS_DECODED_GATHER_CORE_QKH_HPP
#define QS_DECODED_GATHER_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Reference f16 weight-row decoder (`UNIT = 32, UPB = 1`), matching `src/decoded_gather/decoded_gather.zig`.
template <typename ElemType>
struct DecodedF16Unit32DecoderImpl {
    QS_STATIC_CONSTEXPR qs_u32 kUnit = 32u;
    QS_STATIC_CONSTEXPR qs_u32 kUpb = 1u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef ElemType ElemT;

    static QS_DEVICE QS_FORCEINLINE void decode_unit(
        const device uint8_t* bank,
        uint row,
        uint rowb,
        uint blk,
        uint /*u*/,
        threadgroup ElemT* dst_row
    ) {
        const device half* p_ = reinterpret_cast<const device half*>(bank + size_t(row) * size_t(rowb)) + size_t(blk) * size_t(kUnit);
        for (uint i_ = 0u; i_ < 8u; ++i_) {
            const half4 h4 = *reinterpret_cast<const device half4*>(p_ + 4u * i_);
            *reinterpret_cast<threadgroup metal::vec<ElemT, 4>*>(dst_row + 4u * i_) = metal::vec<ElemT, 4>(float4(h4));
        }
    }
#endif
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_DG_BF16 bfloat
#define QS_DG_F16  half
#else
#define QS_DG_BF16 qs_bf16
#define QS_DG_F16  qs_f16
#endif

struct DecodedF16Unit32Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DecodedF16Unit32DecoderImpl<QS_DG_BF16> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_x[0]);
    }
};

struct DecodedF16Unit32F16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DecodedF16Unit32DecoderImpl<QS_DG_F16> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_x[0]);
    }
};

struct DecodedF16Unit32GuBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DecodedF16Unit32DecoderImpl<QS_DG_BF16> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_x[0]);
    }
};

struct DecodedF16Unit32GuF16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DecodedF16Unit32DecoderImpl<QS_DG_F16> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_x[0]);
    }
};

#undef QS_DG_BF16
#undef QS_DG_F16

struct DecodedGatherBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[0] = qs_f32_to_bf16_rne(v);
        return qs_f32_to_bf16_rne(v);
    }
};

struct DecodedGatherF16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        out.bits = as_type<ushort>(half(v));
#else
        (void)v;
        out.bits = 0u;
#endif
        ctx.qs__op_out[0] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Plain gathered MoE NAX core over a pluggable `RowDecoder` hook (`64 rows x 128 cols`, `4 SGs = 128 threads`).
struct DecodedGatherCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // Reuses `buf` for both `wt [128][2*UNIT + 8]` (16-bit elems) and `stage [4 * 1024]` (float).
        return ((128u * (2u * Binding::in_t::Impl::kUnit + 8u) * 2u) > (4u * 1024u * 4u))
            ? (128u * (2u * Binding::in_t::Impl::kUnit + 8u) * 2u)
            : (4u * 1024u * 4u);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Decoder;
        typedef typename Decoder::ElemT T;
        constexpr uint UNIT = uint(Decoder::kUnit);
        constexpr uint UPB = uint(Decoder::kUpb);
        constexpr uint KS = 2u * UNIT;
        constexpr uint WS = KS + 8u;

        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sg * 32u + lane;
        const int t = int(QS_BLOCK_IDX_Y());
        const int E = int(p.qs__op_n_experts);
        const int P_rows = int(p.qs__op_n_pairs);
        const int N = int(p.qs__op_n_cols);
        const int K = int(p.qs__op_k_dim);
        const uint ROWB = p.qs__op_row_bytes;

        const device int* offs = b.qs__op_offs;
        const device int* tiles = b.qs__op_tiles;
        if (t >= tiles[E]) return;

        int lo = 0;
        int hi = E - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (tiles[mid] <= t) lo = mid; else hi = mid - 1;
        }
        const int m0 = offs[lo] + (t - tiles[lo]) * 64;
        const int live = metal::min(64, offs[lo + 1] - m0);
        const int a0 = metal::min(m0, P_rows - 64);
        const int shift = m0 - a0;
        const uint n0 = uint(QS_BLOCK_IDX_X()) * 128u;
        const device uint8_t* we = b.qs__op_w + size_t(lo) * size_t(N) * size_t(ROWB);

        threadgroup float* buf = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup T* wt = reinterpret_cast<threadgroup T*>(buf);

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            32, 32, int(KS), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline> A(
            const_cast<device T*>(reinterpret_cast<const device T*>(b.qs__op_x)),
            metal::dextents<int, 2>(K, P_rows)
        );
        metal::tensor<threadgroup T, metal::dextents<int, 2>, metal::tensor_inline> B(
            wt + 32u * sg * WS,
            metal::dextents<int, 2>(int(KS), 32),
            metal::array<int, 2>{1, int(WS)}
        );
        auto tA0 = A.template slice<int(KS), 32>(0, m0);
        auto tB = B.template slice<int(KS), 32>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>,
            metal::remove_addrspace_t<decltype(tB)>,
            float
        >();
        auto cT1 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>,
            metal::remove_addrspace_t<decltype(tB)>,
            float
        >();
        for (uint16_t i = 0; i < cT.get_capacity(); i++) {
            cT[i] = 0.0f;
            cT1[i] = 0.0f;
        }

        threadgroup T* row0 = wt + tid * WS;
        threadgroup T* row1 = wt + tid * WS + UNIT;
        const uint n_units = uint(K) / UNIT;
        for (uint u = 0u; u < n_units; u += 2u) {
            Decoder::decode_unit(we, n0 + tid, ROWB, u / UPB, u % UPB, row0);
            Decoder::decode_unit(we, n0 + tid, ROWB, (u + 1u) / UPB, (u + 1u) % UPB, row1);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (shift < 32) {
                auto tA = A.template slice<int(KS), 32>(int(u * UNIT), a0);
                op.run(tA, tB, cT);
            }
            if (shift + live > 32) {
                auto tA1 = A.template slice<int(KS), 32>(int(u * UNIT), a0 + 32);
                op.run(tA1, tB, cT1);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        threadgroup float* stage = buf;
        metal::tensor<threadgroup float, metal::dextents<int, 2>, metal::tensor_inline> C(
            stage + 1024u * sg,
            metal::dextents<int, 2>(32, 32),
            metal::array<int, 2>{1, 32}
        );
        device T* out = reinterpret_cast<device T*>(b.qs__op_out);
        for (int h = 0; h < 2; h++) {
            const int r0 = metal::max(32 * h, shift);
            const int r1 = metal::min(32 * h + 32, shift + live);
            if (r0 >= r1) continue;
            if (h == 0) cT.store(C); else cT1.store(C);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint i = tid; i < 32u * 128u; i += 128u) {
                const int r = 32 * h + int(i / 128u);
                const uint c = i % 128u;
                if (r >= r0 && r < r1) {
                    out[size_t(a0 + r) * size_t(N) + size_t(n0 + c)] = T(stage[(c / 32u) * 1024u + uint(r - 32 * h) * 32u + (c % 32u)]);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

/// Paired gate+up gathered MoE NAX core over a pluggable `RowDecoder` hook (`64 rows x 64 cols`,
/// clipped weighted SwiGLU epilogue, `4 SGs = 128 threads`).
struct DecodedGatherGuCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return ((128u * (2u * Binding::in_t::Impl::kUnit + 8u) * 2u) > (4u * 1024u * 4u))
            ? (128u * (2u * Binding::in_t::Impl::kUnit + 8u) * 2u)
            : (4u * 1024u * 4u);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Decoder;
        typedef typename Decoder::ElemT T;
        constexpr uint UNIT = uint(Decoder::kUnit);
        constexpr uint UPB = uint(Decoder::kUpb);
        constexpr uint KS = 2u * UNIT;
        constexpr uint WS = KS + 8u;

        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sg * 32u + lane;
        const int t = int(QS_BLOCK_IDX_Y());
        const int E = int(p.qs__op_n_experts);
        const int P_rows = int(p.qs__op_n_pairs);
        const int N = int(p.qs__op_n_cols);
        const int K = int(p.qs__op_k_dim);
        const uint ROWB = p.qs__op_row_bytes;

        const device int* offs = b.qs__op_offs;
        const device int* tiles = b.qs__op_tiles;
        if (t >= tiles[E]) return;

        int lo = 0;
        int hi = E - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (tiles[mid] <= t) lo = mid; else hi = mid - 1;
        }
        const int m0 = offs[lo] + (t - tiles[lo]) * 64;
        const int live = metal::min(64, offs[lo + 1] - m0);
        const int a0 = metal::min(m0, P_rows - 64);
        const int shift = m0 - a0;
        const uint n0 = uint(QS_BLOCK_IDX_X()) * 64u;
        const device uint8_t* we = (tid < 64u ? b.qs__op_wg : b.qs__op_wu) + size_t(lo) * size_t(N) * size_t(ROWB);
        const uint dr = n0 + (tid % 64u);

        threadgroup float* buf = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup T* wt = reinterpret_cast<threadgroup T*>(buf);

        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            32, 32, int(KS), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline> A(
            const_cast<device T*>(reinterpret_cast<const device T*>(b.qs__op_x)),
            metal::dextents<int, 2>(K, P_rows)
        );
        metal::tensor<threadgroup T, metal::dextents<int, 2>, metal::tensor_inline> B(
            wt + 32u * sg * WS,
            metal::dextents<int, 2>(int(KS), 32),
            metal::array<int, 2>{1, int(WS)}
        );
        auto tA0 = A.template slice<int(KS), 32>(0, a0);
        auto tB = B.template slice<int(KS), 32>(0, 0);
        auto cT = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>,
            metal::remove_addrspace_t<decltype(tB)>,
            float
        >();
        auto cT1 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>,
            metal::remove_addrspace_t<decltype(tB)>,
            float
        >();
        for (uint16_t i = 0; i < cT.get_capacity(); i++) {
            cT[i] = 0.0f;
            cT1[i] = 0.0f;
        }

        threadgroup T* row0 = wt + tid * WS;
        threadgroup T* row1 = wt + tid * WS + UNIT;
        const uint n_units = uint(K) / UNIT;
        for (uint u = 0u; u < n_units; u += 2u) {
            Decoder::decode_unit(we, dr, ROWB, u / UPB, u % UPB, row0);
            Decoder::decode_unit(we, dr, ROWB, (u + 1u) / UPB, (u + 1u) % UPB, row1);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (shift < 32) {
                auto tA = A.template slice<int(KS), 32>(int(u * UNIT), a0);
                op.run(tA, tB, cT);
            }
            if (shift + live > 32) {
                auto tA1 = A.template slice<int(KS), 32>(int(u * UNIT), a0 + 32);
                op.run(tA1, tB, cT1);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        threadgroup float* stage = buf;
        metal::tensor<threadgroup float, metal::dextents<int, 2>, metal::tensor_inline> C(
            stage + 1024u * sg,
            metal::dextents<int, 2>(32, 32),
            metal::array<int, 2>{1, 32}
        );
        const float l = b.qs__op_lim[0];
        const device float* wts = b.qs__op_wts;
        device T* out = reinterpret_cast<device T*>(b.qs__op_out);
        for (int h = 0; h < 2; h++) {
            const int r0 = metal::max(32 * h, shift);
            const int r1 = metal::min(32 * h + 32, shift + live);
            if (r0 >= r1) continue;
            if (h == 0) cT.store(C); else cT1.store(C);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint i = tid; i < 32u * 64u; i += 128u) {
                const int r = 32 * h + int(i / 64u);
                const uint c = i % 64u;
                if (r < r0 || r >= r1) continue;
                const uint at = (c / 32u) * 1024u + uint(r - 32 * h) * 32u + (c % 32u);
                float g = float(T(stage[at]));
                float v = float(T(stage[2048u + at]));
                if (l > 0.0f) {
                    g = metal::min(g, l);
                    v = metal::clamp(v, -l, l);
                }
                const float sgm = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
                out[size_t(a0 + r) * size_t(N) + size_t(n0 + c)] = T(g * (g < 0.0f ? sgm : 1.0f - sgm) * v * wts[a0 + r]);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DECODED_GATHER_CORE_QKH_HPP
