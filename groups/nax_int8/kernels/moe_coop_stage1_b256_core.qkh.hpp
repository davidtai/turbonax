// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Coop B256 HINT8 MoE Stage-1 Core (`FUSED_MOE_MODE == 36`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 36`):
//   - `L157`: `hint8_moe_coop_stage1_split_sw_direct_b256`
//       (`OUT_T=bfloat16, K=2048, INTER=512, BM_T=64, BN_T=64, NSG_T=8, TILE_X=1, FAST_SILU=0,
//        PIPE_T=0, M36_OPA=0, M36_OVERLAP_T=0`, single-buffer `W_GU`, `Stage1SingleWeightHook`)
//   - `L315`: `hint8_moe_coop_stage1_split_sw_direct_b256_splitw`
//       (same geometry + `SPLIT_W=1, E_HALF=1`, split `W_LO`/`W_HI`, `Stage1SplitWeightHook`)
//
// SMEM layout (`14,592 B <= 16,384 B`, 16-byte aligned):
//   [0, 8192)       : `xa` (`BM=64 x BK=128` int8 gathered activations)
//   [8192, 8448)    : `rmap_s` (`BM=64` u32 row indices)
//   [8448, 10496)   : `sw0` (`KG=8 x BN=64` f32 gate weight scales)
//   [10496, 12544)  : `sw1` (`KG=8 x BN=64` f32 up weight scales)
//   [12544, 14592)  : `sx` (`KG=8 x BM=64` f32 activation scales)

#ifndef QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "nax_int8/hint4l_lut_g16.qkh.hpp"
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif
#ifndef TNX_COOP_S1_BM
#error "TNX_COOP_S1_BM must be defined by turbonax-fusion-gen from graphs.COOP_S1_BM"
#endif
#ifndef TNX_COOP_S1_BN
#error "TNX_COOP_S1_BN must be defined by turbonax-fusion-gen from graphs.COOP_S1_BN"
#endif
#ifndef TNX_COOP_S1_NSG
#error "TNX_COOP_S1_NSG must be defined by turbonax-fusion-gen from graphs.COOP_S1_NSG"
#endif
#ifndef TNX_COOP_S1_FG
#error "TNX_COOP_S1_FG must be defined by turbonax-fusion-gen from graphs.COOP_S1_FG"
#endif
#ifndef TNX_COOP_S1_BK
#error "TNX_COOP_S1_BK must be defined by turbonax-fusion-gen from graphs.COOP_S1_BK"
#endif

static_assert(TNX_COOP_S1_FG == 256, "Coop Stage-1 B256 requires FG == 256");
static_assert(TNX_COOP_S1_BK == 128, "Coop Stage-1 B256 requires BK == 128");
static_assert(
    TNX_SUPPORTED_K_OUT >= TNX_COOP_S1_FG && (TNX_SUPPORTED_K_OUT % TNX_COOP_S1_FG) == 0,
    "Coop Stage-1 B256 requires K >= 256 and K % 256 == 0"
);
static_assert(
    TNX_SUPPORTED_INTER >= TNX_COOP_S1_FG && (TNX_SUPPORTED_INTER % TNX_COOP_S1_FG) == 0,
    "Coop Stage-1 B256 requires INTER >= 256 and INTER % 256 == 0"
);
static_assert(TNX_COOP_S1_BM == 64 && TNX_COOP_S1_BN == 64 && TNX_COOP_S1_NSG == 8, "Served Coop Stage-1 B256 requires BM=64, BN=64, NSG=8");

namespace qs_hooks {

/// Swappable Stage-1 weight-source hook (`L157`): single contiguous `w_gu [E, 2*INTER, K]` int8.
struct Stage1SingleWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* weight_base_for_expert(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint ex,
        int inter,
        int k
    ) {
        (void)p;
        return b.qs__op_w_gu + (size_t(ex) * size_t(2 * inter)) * size_t(k);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* weight_type_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_w_gu);
    }
#endif
};

/// Swappable Stage-1 weight-source hook (`L315`): split `w_lo [E_HALF, 2*INTER, K]` and
/// `w_hi [E - E_HALF, 2*INTER, K]` int8 partitioned at `p.qs__op_e_half`.
struct Stage1SplitWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* weight_base_for_expert(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint ex,
        int inter,
        int k
    ) {
        const uint eh = p.qs__op_e_half;
        const bool is_lo = (ex < eh);
        const device int8_t* base = is_lo ? b.qs__op_w_lo : b.qs__op_w_hi;
        const size_t local_ex = size_t(is_lo ? ex : (ex - eh));
        return base + (local_ex * size_t(2 * inter)) * size_t(k);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* weight_type_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_w_lo);
    }
#endif
};

/// Swappable Stage-1 inline 4-bit HINT4L-G16 K-outer dual-`wb` weight hook (`BN=32, BK=128, NT=128`):
/// stages both Gate (`wb_g`) and Up (`wb_u`) `32 x 128` int8 tiles ONCE per `(b_i, hk)` K-step in
/// threadgroup SRAM, hoisting `ms_gu` once per `b_i` and reusing both weight tiles across `F`
/// consecutive `BM`-row sub-tiles (`F=2, BM=32 -> 14,848 B <= 16 KiB`; `F=1, BM=64 -> 18,944 B`).
/// Exact 0-ULP match with `L157` (`unpack + Stage-1 Direct B256`).
struct Stage1Hint4lKOuterWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint m4) {
        return tnx_hint4l_g16_unpack_chunk16(pw, m4);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb_g,
        threadgroup int8_t* wb_u,
        size_t gate_row0,
        size_t up_row0,
        size_t gate_row1,
        size_t up_row1,
        ulong m64_g0,
        ulong m64_u0,
        ulong m64_g1,
        ulong m64_u1,
        uint r_w,
        uint c_in_row,
        int b_i,
        int hk,
        int k_dim,
        int bk
    ) {
        const size_t k_chunks16 = size_t(k_dim >> 4);
        const size_t chunk_off = size_t(b_i * 16 + hk * 8) + size_t(c_in_row);
        const uint sh = (uint(hk * 8) + c_in_row) << 2;
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_gu_pack);

        const uint2 pw_g0 = w_pack2[gate_row0 * k_chunks16 + chunk_off];
        const uint m4_g0 = uint((m64_g0 >> sh) & 0xFul);
        const uint2 pw_u0 = w_pack2[up_row0 * k_chunks16 + chunk_off];
        const uint m4_u0 = uint((m64_u0 >> sh) & 0xFul);
        const uint2 pw_g1 = w_pack2[gate_row1 * k_chunks16 + chunk_off];
        const uint m4_g1 = uint((m64_g1 >> sh) & 0xFul);
        const uint2 pw_u1 = w_pack2[up_row1 * k_chunks16 + chunk_off];
        const uint m4_u1 = uint((m64_u1 >> sh) & 0xFul);

        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_g0, m4_g0);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_u0, m4_u0);
        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_g1, m4_g1);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_u1, m4_u1);
    }
#endif
};

/// Swappable Stage-1 inline 4-bit HINT4v2 (16s x 16d, `u8` `[E, 2*INTER, K/16]`) weight hook.
struct Stage1Hint4v2S16D16KOuterWeightHook {
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb_g,
        threadgroup int8_t* wb_u,
        size_t gate_row0,
        size_t up_row0,
        size_t gate_row1,
        size_t up_row1,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_w,
        uint c_in_row,
        int b_i,
        int hk,
        int k_dim,
        int bk
    ) {
        const size_t k_chunks16 = size_t(k_dim >> 4);
        const size_t half_base = size_t(b_i * 16 + hk * 8);
        const size_t chunk_off = half_base + size_t(c_in_row);
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_gu_pack);
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms_gu);

        const size_t idx_g0 = gate_row0 * k_chunks16 + chunk_off;
        const size_t idx_u0 = up_row0 * k_chunks16 + chunk_off;
        const size_t idx_g1 = gate_row1 * k_chunks16 + chunk_off;
        const size_t idx_u1 = up_row1 * k_chunks16 + chunk_off;

        const uint2 pw_g0 = w_pack2[idx_g0];
        const uint2 pw_u0 = w_pack2[idx_u0];
        const uint2 pw_g1 = w_pack2[idx_g1];
        const uint2 pw_u1 = w_pack2[idx_u1];

        // 8 consecutive lanes (`c_in_row = 0..7`) issue one coalesced 8-byte load per row with
        // full MLP=4 (no branch or simd_shuffle serialization).
        const uint sel_g0 = uint(ms_u8[idx_g0]);
        const uint sel_u0 = uint(ms_u8[idx_u0]);
        const uint sel_g1 = uint(ms_u8[idx_g1]);
        const uint sel_u1 = uint(ms_u8[idx_u1]);

        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_g0, sel_g0);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_u0, sel_u0);
        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_g1, sel_g1);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw_u1, sel_u1);
    }
#endif
};

/// Width-parameterized Stage-1 inline `b256-plane` HINT v2 (`16s x 16d`, `Bits` in `{3, 5, 6}`) weight hook.
template <qs_u32 Bits>
struct Stage1HintV2PlaneKOuterWeightHook {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb_g,
        threadgroup int8_t* wb_u,
        size_t gate_row0,
        size_t up_row0,
        size_t gate_row1,
        size_t up_row1,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_w,
        uint c_in_row,
        int b_i,
        int hk,
        int k_dim,
        int bk
    ) {
        const size_t nb = size_t(k_dim >> 8);
        const size_t k_row_bytes = nb * size_t(Plane::kBlockBytes);
        const size_t k_chunks16 = size_t(k_dim >> 4);
        const uint sub = uint(hk * 8) + c_in_row;
        const size_t chunk_off = size_t(b_i * 16) + size_t(sub);
        const device uchar* w_base = b.qs__op_w_gu_pack;
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms_gu);

        const typename Plane::Pack16 pw_g0 = Plane::load16(w_base + gate_row0 * k_row_bytes, uint(b_i), sub);
        const typename Plane::Pack16 pw_u0 = Plane::load16(w_base + up_row0 * k_row_bytes, uint(b_i), sub);
        const typename Plane::Pack16 pw_g1 = Plane::load16(w_base + gate_row1 * k_row_bytes, uint(b_i), sub);
        const typename Plane::Pack16 pw_u1 = Plane::load16(w_base + up_row1 * k_row_bytes, uint(b_i), sub);

        const uint sel_g0 = uint(ms_u8[gate_row0 * k_chunks16 + chunk_off]);
        const uint sel_u0 = uint(ms_u8[up_row0 * k_chunks16 + chunk_off]);
        const uint sel_g1 = uint(ms_u8[gate_row1 * k_chunks16 + chunk_off]);
        const uint sel_u1 = uint(ms_u8[up_row1 * k_chunks16 + chunk_off]);

        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_g0, sel_g0);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_u0, sel_u0);
        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_g1, sel_g1);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_u1, sel_u1);
    }
#endif
};

struct Stage1Hint2v2G8M5KOuterWeightHook {
    typedef HalfBitsPlaneDecode<2u> Plane;
    QS_STATIC_CONSTEXPR bool is_split_w = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb_g,
        threadgroup int8_t* wb_u,
        size_t gate_row0,
        size_t up_row0,
        size_t gate_row1,
        size_t up_row1,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_w,
        uint c_in_row,
        int b_i,
        int hk,
        int k_dim,
        int bk
    ) {
        const size_t nb = size_t(k_dim >> 8);
        const size_t k_row_bytes = nb * size_t(Plane::kBlockBytes);
        const size_t ms_row_bytes = nb * size_t(Plane::kMsBlockBytes);
        const uint sub = uint(hk * 8) + c_in_row;
        const device uchar* w_base = b.qs__op_w_gu_pack;
        const device uchar* ms_base = reinterpret_cast<const device uchar*>(b.qs__op_ms_gu);

        const Plane::Pack16 pw_g0 = Plane::load16(w_base + gate_row0 * k_row_bytes, uint(b_i), sub);
        const Plane::Pack16 pw_u0 = Plane::load16(w_base + up_row0 * k_row_bytes, uint(b_i), sub);
        const Plane::Pack16 pw_g1 = Plane::load16(w_base + gate_row1 * k_row_bytes, uint(b_i), sub);
        const Plane::Pack16 pw_u1 = Plane::load16(w_base + up_row1 * k_row_bytes, uint(b_i), sub);

        const Plane::Sel16 sel_g0 = Plane::load_sel16(ms_base + gate_row0 * ms_row_bytes, uint(b_i), sub);
        const Plane::Sel16 sel_u0 = Plane::load_sel16(ms_base + up_row0 * ms_row_bytes, uint(b_i), sub);
        const Plane::Sel16 sel_g1 = Plane::load_sel16(ms_base + gate_row1 * ms_row_bytes, uint(b_i), sub);
        const Plane::Sel16 sel_u1 = Plane::load_sel16(ms_base + up_row1 * ms_row_bytes, uint(b_i), sub);

        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_g0, sel_g0);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_u0, sel_u0);
        *reinterpret_cast<threadgroup uint4*>(wb_g + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_g1, sel_g1);
        *reinterpret_cast<threadgroup uint4*>(wb_u + size_t(r_w + 16u) * size_t(bk) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw_u1, sel_u1);
    }
#endif
};

struct Stage1Hint5v2S16D16KOuterWeightHook {
    typedef Stage1HintV2PlaneKOuterWeightHook<5u> Impl;
    QS_STATIC_CONSTEXPR bool is_split_w = Impl::is_split_w;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb_g, threadgroup int8_t* wb_u,
        size_t g0, size_t u0, size_t g1, size_t u1, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_w, uint c_in_row, int b_i, int hk, int k_dim, int bk
    ) {
        Impl::unpack_dual_bn32(b, wb_g, wb_u, g0, u0, g1, u1, m0, m1, m2, m3, r_w, c_in_row, b_i, hk, k_dim, bk);
    }
#endif
};

struct Stage1Hint6v2S16D16KOuterWeightHook {
    typedef Stage1HintV2PlaneKOuterWeightHook<6u> Impl;
    QS_STATIC_CONSTEXPR bool is_split_w = Impl::is_split_w;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_dual_bn32(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb_g, threadgroup int8_t* wb_u,
        size_t g0, size_t u0, size_t g1, size_t u1, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_w, uint c_in_row, int b_i, int hk, int k_dim, int bk
    ) {
        Impl::unpack_dual_bn32(b, wb_g, wb_u, g0, u0, g1, u1, m0, m1, m2, m3, r_w, c_in_row, b_i, hk, k_dim, bk);
    }
#endif
};

/// Input loader for inline-unpack HINT4L-G16 K-outer Coop Stage-1 (`BM=32, BN=32, NSG=4, F=2`, `14,848 B <= 16 KiB`).
struct MoeCoopStage1Hint4lKo32F2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBN = 32;
    QS_STATIC_CONSTEXPR int kNSG = 4;
    QS_STATIC_CONSTEXPR int kFold = 2;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// Input loader for inline-unpack HINT4L-G16 K-outer Coop Stage-1 (`BM=64, BN=32, NSG=4, F=1`, `18,944 B`).
struct MoeCoopStage1Hint4lKo64F1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBN = 32;
    QS_STATIC_CONSTEXPR int kNSG = 4;
    QS_STATIC_CONSTEXPR int kFold = 1;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// Input loader for single-weight Coop Stage-1 (`L157`).
struct MoeCoopStage1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = TNX_COOP_S1_BM;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S1_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S1_NSG;
    QS_STATIC_CONSTEXPR int kFold = 1;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// Input loader for split-weight Coop Stage-1 (`L315`).
struct MoeCoopStage1SplitWLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = TNX_COOP_S1_BM;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S1_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S1_NSG;
    QS_STATIC_CONSTEXPR int kFold = 1;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S1_FG;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S1_BK;
};

/// BF16 SwiGLU activation store (`act_sw [total_pairs, INTER] bf16`).
struct MoeCoopStage1Bf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* act_sw_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_act_sw);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_coop_s1_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage1SingleWeightHook weight_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_coop_s1_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi weight_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without unintended outlining).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_coop_s1_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

static QS_DEVICE QS_FORCEINLINE float qs_coop_s1_silu_exact(float gv) {
    return gv / (1.0f + metal::exp(-gv));
}

#endif // __METAL_VERSION__ >= 400

/// Composable Prefill Coop B256 Direct-Gather Stage-1 + SwiGLU core (`L157` single-W, `L315` split-W,
/// and inline 4-bit HINT4L-G16 K-outer `ko32_f2` / `ko64_f1`).
struct MoeCoopStage1DirectB256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::weight_t WeightHook;
        constexpr int BM = Loader::kBM;
        constexpr int BN = Loader::kBN;
        constexpr int BK = Loader::kBK;
        constexpr int F = Loader::kFold;
        constexpr int KG = Loader::kK / Loader::kFG;
        if constexpr (!WeightHook::uses_tgp_b) {
            return qs_u32(BM * BK + BM * 4 + KG * (2 * BN + BM) * 4);
        } else {
            return qs_u32(BM * BK + 2 * BN * BK + 2 * KG * BN * 4 + 2 * F * BM * 4);
        }
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s1_unwrap_in<typename Binding::in_t>::weight_t WeightHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int INTER = Loader::kInter;
        constexpr int BM = Loader::kBM;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int F = Loader::kFold;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int BK = Loader::kBK;
        constexpr int KG = K / FG;
        constexpr int CAP = (BM * BN) / NT;

        constexpr int XA_BYTES = BM * BK;
        constexpr int RMAP_BYTES = BM * 4;
        constexpr bool USE_ALL_WS = ((2 * BN + BM) * KG * 4) <= 7680;
        static_assert(USE_ALL_WS, "Served Coop Stage-1 B256 expects USE_ALL_WS (6144 B <= 7680 B)");
        constexpr int SC_BYTES = KG * (2 * BN + BM) * 4;
        constexpr int SMEM = XA_BYTES + RMAP_BYTES + SC_BYTES;
        static_assert(SMEM <= 16384, "Coop Stage-1 B256 SMEM exceeds 16 KB");

        constexpr int VEC_PER_ROW = BK / 16;
        constexpr int ROWS_PER_PASS = NT / VEC_PER_ROW;
        constexpr int N_PASSES = BM / ROWS_PER_PASS;
        static_assert(N_PASSES >= 1 && (BM % ROWS_PER_PASS) == 0, "invalid Coop Stage-1 gather passes");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;
        const uint tc = b.qs__op_tcount[0];
        const uint n_tiles = uint(INTER / BN);
        const uint nblk = WeightHook::uses_tgp_b ? qs_tgid3.x : qs_tgid3.y;
        const uint tile_i = WeightHook::uses_tgp_b ? qs_tgid3.y : qs_tgid3.x;
        if (tc == 0u || nblk >= n_tiles || tile_i >= tc) return;

        const uint4 td0 = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile_i];
        const int row_s0 = int(td0.x);
        const uint ex = td0.y;
        const int tr0 = int(td0.z);
        if (tr0 <= 0) return;

        const int col_base = int(nblk) * BN;
        const size_t xs_rows = size_t(p.qs__op_m_rows);

        if constexpr (!WeightHook::uses_tgp_b) {
            const size_t wg_off = size_t(col_base) * size_t(K);
            const size_t wu_off = size_t(INTER + col_base) * size_t(K);

            threadgroup int8_t* xa = reinterpret_cast<threadgroup int8_t*>(smem);
            threadgroup uint* rmap_s = reinterpret_cast<threadgroup uint*>(smem + XA_BYTES);
            threadgroup float* sw0 = reinterpret_cast<threadgroup float*>(smem + XA_BYTES + RMAP_BYTES);
            threadgroup float* sw1 = sw0 + KG * BN;
            threadgroup float* sx = sw1 + KG * BN;

            const int r0_ld = int(tid) / VEC_PER_ROW;
            const int k_ld = (int(tid) % VEC_PER_ROW) * 16;

            using a_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BM>, metal::tensor_inline>;
            using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
            a_tensor sXa(xa, metal::extents<int, BK, BM>(), metal::array<int, 2>({1, BK}));
            mat_i8_t tWg_type(WeightHook::weight_type_ptr(b), metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            auto c0 = op_m.template get_destination_cooperative_tensor<
                a_tensor,
                decltype(tWg_type.template slice<BK, BN>(0, 0)),
                int>();

            bool hover = false;
            const ulong hm = qs_coop_s1_held_mask<CAP>(c0, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const device int8_t* w_ex_ptr = WeightHook::weight_base_for_expert(b, p, ex, INTER, K);
            if (int(tid) < BM) {
                rmap_s[tid] = b.qs__op_rmap[size_t(row_s0) + size_t(metal::min(int(tid), tr0 - 1))];
            }
            for (int i = int(tid); i < KG * BN; i += NT) {
                const int col = i / KG;
                const int g_idx = i % KG;
                const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
                sw0[g_idx * BN + col] = b.qs__op_ws_gu[ws_off];
                sw1[g_idx * BN + col] = b.qs__op_ws_gu[ws_off + size_t(INTER) * size_t(KG)];
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            static_assert(N_PASSES == 2, "Served Coop Stage-1 B256 (BM=64, BK=128, NT=256) uses 2 scalar-unrolled gather passes");
            const size_t xq_row_off0 = size_t(rmap_s[r0_ld]) * size_t(K) + size_t(k_ld);
            const size_t xq_row_off1 = size_t(rmap_s[ROWS_PER_PASS + r0_ld]) * size_t(K) + size_t(k_ld);

            mat_i8_t tWg(const_cast<device int8_t*>(w_ex_ptr) + wg_off, metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));
            mat_i8_t tWu(const_cast<device int8_t*>(w_ex_ptr) + wu_off, metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K}));

            float acc_g[CAP];
            float acc_u[CAP];

            for (int i = int(tid); i < KG * BM; i += NT) {
                const int b_i = i / BM;
                const int r = i % BM;
                sx[b_i * BM + r] = b.qs__op_xs[size_t(b_i) * xs_rows + size_t(rmap_s[r])];
            }
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0);
            *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int b_i = 0; b_i < KG; ++b_i) {
                const threadgroup float* sxb = sx + b_i * BM;
                const threadgroup float* sw0b = sw0 + b_i * BN;
                const threadgroup float* sw1b = sw1 + b_i * BN;
#pragma clang loop unroll(full)
                for (int hk = 0; hk < 2; ++hk) {
                    const int k_off = b_i * FG + hk * BK;
                    if (b_i > 0 || hk > 0) {
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off0 + size_t(k_off));
                        *reinterpret_cast<threadgroup uint4*>(xa + size_t(ROWS_PER_PASS + r0_ld) * size_t(BK) + size_t(k_ld)) =
                            *reinterpret_cast<const device uint4*>(b.qs__op_xq + xq_row_off1 + size_t(k_off));
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                    auto sbg = tWg.template slice<BK, BN>(k_off, 0);
                    auto sbu = tWu.template slice<BK, BN>(k_off, 0);

                    op_m.run(sXa, sbg, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_g[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], acc_g[i]);
                            }
                        }
                    }

                    op_m.run(sXa, sbu, c0);
                    if (b_i == 0 && hk == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                                acc_u[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], acc_u[i]);
                            }
                        }
                    }
                }
            }

            device bfloat* act_sw = Store::act_sw_ptr(b);
            if (tr0 == BM) {
                auto dT = op_m.template get_destination_cooperative_tensor<
                    a_tensor,
                    decltype(tWg.template slice<BK, BN>(0, 0)),
                    bfloat>();
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, i) {
                    const float gv = acc_g[i];
                    dT[i] = hover ? bfloat(TNX_NAN) : bfloat(qs_coop_s1_silu_exact(gv) * acc_u[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tY(
                    act_sw + size_t(row_s0) * size_t(INTER) + size_t(col_base),
                    metal::dextents<int32_t, 2>(BN, BM),
                    metal::array<int32_t, 2>({1, INTER}));
                dT.store(tY);
            } else {
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < tr0) {
                            const float gv = acc_g[i];
                            const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * acc_u[i]);
                            act_sw[size_t(row_s0 + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv);
                        }
                    }
                }
            }
        } else {
            // Inline HINT4L-G16 K-outer / M-inner dual-`wb` (`BN=32, NSG=4, NT=128`, `F in {1, 2}`):
            // unpacks Gate (`wb_g`) + Up (`wb_u`) `32 x 128` tiles ONCE per `(b_i, hk)` K-step and
            // sweeps `F` consecutive `BM`-row sub-tiles (`F * BM == 64 == TILE_M`, reading `tiles`/`tcount`
            // directly):
            //   - `ko32_f2` (`BM=32, BN=32, F=2, NSG=4`): `14,848 B <= 16 KiB`, skips sub-tile 1 when `tr0 <= 32`.
            //   - `ko64_f1` (`BM=64, BN=32, F=1, NSG=4`): `18,944 B <= 32 KiB`, single 64x32 pass.
            // Exact 0-ULP bit-identical with `L157`.
            static_assert(BN == 32 && NSG == 4 && NT == 128, "K-outer Stage-1 requires BN=32, NSG=4, NT=128");
            static_assert((BM == 32 && F == 2) || (BM == 64 && F == 1), "K-outer Stage-1 supports (BM=32,F=2) and (BM=64,F=1)");

            constexpr int OFF_WBG = BM * BK;
            constexpr int OFF_WBU = OFF_WBG + BN * BK;
            constexpr int OFF_SW0 = OFF_WBU + BN * BK;
            constexpr int OFF_SW1 = OFF_SW0 + KG * BN * 4;
            constexpr int OFF_RMAP = OFF_SW1 + KG * BN * 4;
            constexpr int OFF_SX = OFF_RMAP + F * BM * 4;
            constexpr int TOTAL_SMEM = OFF_SX + F * BM * 4;
            static_assert(TOTAL_SMEM <= 32768, "K-outer Coop Stage-1 SMEM exceeds 32 KiB");

            threadgroup int8_t* xa = reinterpret_cast<threadgroup int8_t*>(smem);
            threadgroup int8_t* wb_g = reinterpret_cast<threadgroup int8_t*>(smem + OFF_WBG);
            threadgroup int8_t* wb_u = reinterpret_cast<threadgroup int8_t*>(smem + OFF_WBU);
            threadgroup float* sw0 = reinterpret_cast<threadgroup float*>(smem + OFF_SW0);
            threadgroup float* sw1 = reinterpret_cast<threadgroup float*>(smem + OFF_SW1);
            threadgroup uint* rmap_s = reinterpret_cast<threadgroup uint*>(smem + OFF_RMAP);
            threadgroup float* sx_cur = reinterpret_cast<threadgroup float*>(smem + OFF_SX);

            const int f_eff = (tr0 + BM - 1) / BM;

            using a_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BM>, metal::tensor_inline>;
            using b_tg_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>;
            a_tensor sXa(xa, metal::extents<int, BK, BM>(), metal::array<int, 2>({1, BK}));
            b_tg_tensor sWg(wb_g, metal::extents<int, BK, BN>(), metal::array<int, 2>({1, BK}));
            b_tg_tensor sWu(wb_u, metal::extents<int, BK, BN>(), metal::array<int, 2>({1, BK}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            auto c0 = op_m.template get_destination_cooperative_tensor<a_tensor, b_tg_tensor, int>();

            bool hover = false;
            const ulong hm = qs_coop_s1_held_mask<CAP>(c0, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
            for (int i = int(tid); i < KG * BN; i += NT) {
                const int col = i / KG;
                const int g_idx = i % KG;
                const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(col_base + col)) * size_t(KG) + size_t(g_idx);
                sw0[g_idx * BN + col] = b.qs__op_ws_gu[ws_off];
                sw1[g_idx * BN + col] = b.qs__op_ws_gu[ws_off + size_t(INTER) * size_t(KG)];
            }
            if (int(tid) < F * BM) {
                const int f = int(tid) / BM;
                const int r = int(tid) % BM;
                const int tr_f = metal::clamp(tr0 - f * BM, 0, BM);
                if (tr_f > 0) {
                    rmap_s[tid] = b.qs__op_rmap[size_t(row_s0 + f * BM) + size_t(metal::min(r, tr_f - 1))];
                } else {
                    rmap_s[tid] = b.qs__op_rmap[size_t(row_s0)];
                }
            }

            const int r0_ld = int(tid) / VEC_PER_ROW;
            const int k_ld = (int(tid) % VEC_PER_ROW) * 16;

            const uint c_in_row = tid & 7u;
            const uint r_w = tid >> 3;
            const size_t ex_row_base = size_t(ex) * size_t(2 * INTER) + size_t(col_base);
            const size_t gate_row0 = ex_row_base + size_t(r_w);
            const size_t up_row0 = gate_row0 + size_t(INTER);
            const size_t gate_row1 = gate_row0 + 16u;
            const size_t up_row1 = up_row0 + 16u;

            float acc_g0[CAP];
            float acc_u0[CAP];
            float acc_g1[(F >= 2) ? CAP : 1];
            float acc_u1[(F >= 2) ? CAP : 1];

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int b_i = 0; b_i < KG; ++b_i) {
                const threadgroup float* sw0b = sw0 + b_i * BN;
                const threadgroup float* sw1b = sw1 + b_i * BN;
                ulong m64_g0 = 0ul;
                ulong m64_u0 = 0ul;
                ulong m64_g1 = 0ul;
                ulong m64_u1 = 0ul;
                if constexpr (!WeightHook::kMs8Bit) {
                    m64_g0 = b.qs__op_ms_gu[gate_row0 * size_t(KG) + size_t(b_i)];
                    m64_u0 = b.qs__op_ms_gu[up_row0 * size_t(KG) + size_t(b_i)];
                    m64_g1 = b.qs__op_ms_gu[gate_row1 * size_t(KG) + size_t(b_i)];
                    m64_u1 = b.qs__op_ms_gu[up_row1 * size_t(KG) + size_t(b_i)];
                }

                if (b_i > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (int(tid) < F * BM) {
                    sx_cur[tid] = b.qs__op_xs[size_t(b_i) * xs_rows + size_t(rmap_s[tid])];
                }

#pragma clang loop unroll(full)
                for (int hk = 0; hk < 2; ++hk) {
                    const int k_off = b_i * FG + hk * BK;
                    if (hk > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    WeightHook::unpack_dual_bn32(
                        b, wb_g, wb_u,
                        gate_row0, up_row0, gate_row1, up_row1,
                        m64_g0, m64_u0, m64_g1, m64_u1,
                        r_w, c_in_row, b_i, hk, K, BK
                    );

#define TNX_KO_S1_M_STEP(F_IDX, ACC_G, ACC_U)                                              \
                    {                                                                      \
                        if constexpr ((F_IDX) > 0) {                                       \
                            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup); \
                        }                                                                  \
                        const threadgroup uint* rmf = rmap_s + (F_IDX) * BM;               \
                        for (int p_i = 0; p_i < N_PASSES; ++p_i) {                         \
                            const int rr = p_i * ROWS_PER_PASS + r0_ld;                    \
                            *reinterpret_cast<threadgroup uint4*>(xa + size_t(rr) * size_t(BK) + size_t(k_ld)) = \
                                *reinterpret_cast<const device uint4*>(b.qs__op_xq + size_t(rmf[rr]) * size_t(K) + size_t(k_off + k_ld)); \
                        }                                                                  \
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);     \
                        const threadgroup float* sxb = sx_cur + (F_IDX) * BM;              \
                        op_m.run(sXa, sWg, c0);                                            \
                        if (b_i == 0 && hk == 0) {                                         \
                            if (hfull) {                                                   \
                                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                     \
                                    (ACC_G)[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);    \
                                }                                                          \
                            } else {                                                       \
                                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                \
                                    (ACC_G)[i] = float(c0[i]) * (sxb[r_c] * sw0b[n_c]);    \
                                }                                                          \
                            }                                                              \
                        } else {                                                           \
                            if (hfull) {                                                   \
                                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                     \
                                    (ACC_G)[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], (ACC_G)[i]); \
                                }                                                          \
                            } else {                                                       \
                                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                \
                                    (ACC_G)[i] = metal::fma(float(c0[i]), sxb[r_c] * sw0b[n_c], (ACC_G)[i]); \
                                }                                                          \
                            }                                                              \
                        }                                                                  \
                        op_m.run(sXa, sWu, c0);                                            \
                        if (b_i == 0 && hk == 0) {                                         \
                            if (hfull) {                                                   \
                                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                     \
                                    (ACC_U)[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);    \
                                }                                                          \
                            } else {                                                       \
                                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                \
                                    (ACC_U)[i] = float(c0[i]) * (sxb[r_c] * sw1b[n_c]);    \
                                }                                                          \
                            }                                                              \
                        } else {                                                           \
                            if (hfull) {                                                   \
                                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                     \
                                    (ACC_U)[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], (ACC_U)[i]); \
                                }                                                          \
                            } else {                                                       \
                                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                \
                                    (ACC_U)[i] = metal::fma(float(c0[i]), sxb[r_c] * sw1b[n_c], (ACC_U)[i]); \
                                }                                                          \
                            }                                                              \
                        }                                                                  \
                    }
                    TNX_KO_S1_M_STEP(0, acc_g0, acc_u0)
                    if constexpr (F >= 2) {
                        if (1 < f_eff) {
                            TNX_KO_S1_M_STEP(1, acc_g1, acc_u1)
                        }
                    }
#undef TNX_KO_S1_M_STEP
                }
            }

            device bfloat* act_sw = Store::act_sw_ptr(b);
#define TNX_KO_S1_STORE_F(F_IDX, ACC_G, ACC_U)                                             \
            {                                                                              \
                const int row_sf = row_s0 + (F_IDX) * BM;                                  \
                const int tr_f = metal::clamp(tr0 - (F_IDX) * BM, 0, BM);                  \
                if (tr_f == BM) {                                                          \
                    auto dT = op_m.template get_destination_cooperative_tensor<a_tensor, b_tg_tensor, bfloat>(); \
                    TNX_FOR_HELD_IN_V(hm, CAP, i) {                                        \
                        const float gv = (ACC_G)[i];                                       \
                        dT[i] = hover ? bfloat(TNX_NAN) : bfloat(qs_coop_s1_silu_exact(gv) * (ACC_U)[i]); \
                    }                                                                      \
                    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tY( \
                        act_sw + size_t(row_sf) * size_t(INTER) + size_t(col_base),        \
                        metal::dextents<int32_t, 2>(BN, BM),                               \
                        metal::array<int32_t, 2>({1, INTER}));                             \
                    dT.store(tY);                                                          \
                } else if (tr_f > 0) {                                                     \
                    if (hfull) {                                                           \
                        TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {                             \
                            if (r_c < tr_f) {                                              \
                                const float gv = (ACC_G)[i];                               \
                                const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * (ACC_U)[i]); \
                                act_sw[size_t(row_sf + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv); \
                            }                                                              \
                        }                                                                  \
                    } else {                                                               \
                        TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {                        \
                            if (r_c < tr_f) {                                              \
                                const float gv = (ACC_G)[i];                               \
                                const float sv = hover ? TNX_NAN : (qs_coop_s1_silu_exact(gv) * (ACC_U)[i]); \
                                act_sw[size_t(row_sf + r_c) * size_t(INTER) + size_t(col_base + n_c)] = bfloat(sv); \
                            }                                                              \
                        }                                                                  \
                    }                                                                      \
                }                                                                          \
            }
            TNX_KO_S1_STORE_F(0, acc_g0, acc_u0)
            if constexpr (F >= 2) {
                TNX_KO_S1_STORE_F(1, acc_g1, acc_u1)
            }
#undef TNX_KO_S1_STORE_F
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_COOP_STAGE1_B256_CORE_QKH_HPP
