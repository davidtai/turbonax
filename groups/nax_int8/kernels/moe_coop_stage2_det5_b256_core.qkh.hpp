// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Coop B256 HINT8 MoE Stage-2 DET5 Row-Checked Core
// (`FUSED_MOE_MODE == 2, DET_I32_MODE == 5, DET5_ROWCHECK == 1`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal`:
//   - `L187`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=32, BM_IN=64, SUB_N=2`, `Stage2Bm32PolicyHook`)
//   - `L213`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=64, BM_IN=64, SUB_N=1`, `Stage2Bm64PolicyHook`)
//   Shared served config: `K_IN=512, N_OUT=2048, TOPK=8, SC_T=bf16, ORD_T=u32, BN_T=128, NSG_T=8,
//   OT_ROWS_T=32, OT_F16_T=0, TILE_X=1, EXPERT_PERSIST=0, COALESCE_TILES=0, TILE_PAIR_T=1,
//   DIRECT_SCATTER_T=0, N_REP_T=1, COMPACT_SMEM_T=0, KG2_OVERLAP_T=1`.
//
// SMEM layout (`OT_BYTES = 32 * 129 * 4 = 16,512 B`, non-overlapping `EP_META = BM * 8 B`):
//   Phase 1 (GEMM): `[0, BM*KG*4)` `xs_t`, `[BM*KG*4, (BM+BN)*KG*4)` `ws_t`, `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Phase 2 (Scatter): `[0, 16512)` `ot` (`32 x 129` f32), `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Total SMEM: `16,768 B` (`BM=32`) / `17,024 B` (`BM=64`), both `<= 32,768 B`.

#ifndef QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#endif

#include "nax_int8/hint4l_lut_g16.qkh.hpp"
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif
#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_TOPK
#error "TNX_SUPPORTED_TOPK must be defined by turbonax-fusion-gen from graphs.SUPPORTED_TOPK"
#endif
#ifndef TNX_COOP_S2_BM_IN
#error "TNX_COOP_S2_BM_IN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BM_IN"
#endif
#ifndef TNX_COOP_S2_BN
#error "TNX_COOP_S2_BN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BN"
#endif
#ifndef TNX_COOP_S2_NSG
#error "TNX_COOP_S2_NSG must be defined by turbonax-fusion-gen from graphs.COOP_S2_NSG"
#endif
#ifndef TNX_COOP_S2_OT_ROWS
#error "TNX_COOP_S2_OT_ROWS must be defined by turbonax-fusion-gen from graphs.COOP_S2_OT_ROWS"
#endif
#ifndef TNX_COOP_S2_FG
#error "TNX_COOP_S2_FG must be defined by turbonax-fusion-gen from graphs.COOP_S2_FG"
#endif
#ifndef TNX_COOP_S2_MAX_OVF
#error "TNX_COOP_S2_MAX_OVF must be defined by turbonax-fusion-gen from graphs.COOP_S2_MAX_OVF"
#endif

static_assert(TNX_COOP_S2_FG == 256, "Coop Stage-2 B256 requires FG == 256");
static_assert(TNX_SUPPORTED_INTER == 512, "Served Coop Stage-2 B256 KG2_OVERLAP requires K_IN == 512 (KG == 2)");
static_assert((TNX_SUPPORTED_K_OUT % TNX_COOP_S2_BN) == 0, "Served Coop Stage-2 B256 requires N_OUT % BN == 0");
static_assert(TNX_COOP_S2_BN == 128 && TNX_COOP_S2_NSG == 8 && TNX_COOP_S2_OT_ROWS == 32, "Served Coop Stage-2 B256 requires BN=128, NSG=8, OT_ROWS=32");
static_assert(TNX_COOP_S2_BM_IN == 64, "Served Coop Stage-2 B256 requires BM_IN=64");
static_assert(TNX_COOP_S2_MAX_OVF == 262144, "DET5 overflow log cap must be 262144");

namespace qs_hooks {

/// Swappable Stage-2 weight-source hooks: direct int8 (`L187`/`L213`) vs inline 4-bit HINT4L-G16.
struct Stage2Int8WeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S2_FG;
};

struct Stage2Hint4lWeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong m64_0,
        ulong m64_1,
        ulong m64_2,
        ulong m64_3,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t k_chunks16 = size_t(k_in >> 4);
        const size_t chunk_off = size_t(g * 16 + hk * 8) + size_t(c_in_row);
        const uint sh = (uint(hk * 8) + c_in_row) << 2;
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_dn_pack);

        const uint2 pw0 = w_pack2[row0 * k_chunks16 + chunk_off];
        const uint m4_0 = uint((m64_0 >> sh) & 0xFul);
        const uint2 pw1 = w_pack2[row1 * k_chunks16 + chunk_off];
        const uint m4_1 = uint((m64_1 >> sh) & 0xFul);
        const uint2 pw2 = w_pack2[row2 * k_chunks16 + chunk_off];
        const uint m4_2 = uint((m64_2 >> sh) & 0xFul);
        const uint2 pw3 = w_pack2[row3 * k_chunks16 + chunk_off];
        const uint m4_3 = uint((m64_3 >> sh) & 0xFul);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw0, m4_0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw1, m4_1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw2, m4_2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw3, m4_3);
    }
#endif
};

struct Stage2Hint4v2S16D16WeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t k_chunks16 = size_t(k_in >> 4);
        const size_t half_base = size_t(g * 16 + hk * 8);
        const size_t chunk_off = half_base + size_t(c_in_row);
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_dn_pack);
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms_dn);

        const size_t idx0 = row0 * k_chunks16 + chunk_off;
        const size_t idx1 = row1 * k_chunks16 + chunk_off;
        const size_t idx2 = row2 * k_chunks16 + chunk_off;
        const size_t idx3 = row3 * k_chunks16 + chunk_off;

        const uint2 pw0 = w_pack2[idx0];
        const uint2 pw1 = w_pack2[idx1];
        const uint2 pw2 = w_pack2[idx2];
        const uint2 pw3 = w_pack2[idx3];

        // 8 consecutive lanes (`c_in_row = 0..7`) issue one coalesced 8-byte load per row with
        // full MLP=4 (no branch or simd_shuffle serialization).
        const uint sel0 = uint(ms_u8[idx0]);
        const uint sel1 = uint(ms_u8[idx1]);
        const uint sel2 = uint(ms_u8[idx2]);
        const uint sel3 = uint(ms_u8[idx3]);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw0, sel0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw1, sel1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw2, sel2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw3, sel3);
    }
#endif
};

/// Width-parameterized Stage-2 inline `b256-plane` HINT v2 (`16s x 16d`, `Bits` in `{3, 5, 6}`) weight hook.
/// Inherits `C_loop` (`kMs8Bit = true`) in `MoeCoopStage2Det5B256Core` with zero core duplication.
template <qs_u32 Bits>
struct Stage2HintV2PlaneWeightHook {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t nb = size_t(k_in >> 8);
        const size_t k_row_bytes = nb * size_t(Plane::kBlockBytes);
        const size_t k_chunks16 = size_t(k_in >> 4);
        const uint sub = uint(hk * 8) + c_in_row;
        const size_t chunk_off = size_t(g * 16) + size_t(sub);
        const device uchar* w_base = b.qs__op_w_dn_pack;
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms_dn);

        const typename Plane::Pack16 pw0 = Plane::load16(w_base + row0 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw1 = Plane::load16(w_base + row1 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw2 = Plane::load16(w_base + row2 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw3 = Plane::load16(w_base + row3 * k_row_bytes, uint(g), sub);

        const uint sel0 = uint(ms_u8[row0 * k_chunks16 + chunk_off]);
        const uint sel1 = uint(ms_u8[row1 * k_chunks16 + chunk_off]);
        const uint sel2 = uint(ms_u8[row2 * k_chunks16 + chunk_off]);
        const uint sel3 = uint(ms_u8[row3 * k_chunks16 + chunk_off]);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw0, sel0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw1, sel1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw2, sel2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw3, sel3);
    }
#endif
};

struct Stage2Hint2v2G8M5WeightHook {
    typedef HalfBitsPlaneDecode<2u> Plane;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t nb = size_t(k_in >> 8);
        const size_t k_row_bytes = nb * size_t(Plane::kBlockBytes);
        const size_t ms_row_bytes = nb * size_t(Plane::kMsBlockBytes);
        const uint sub = uint(hk * 8) + c_in_row;
        const device uchar* w_base = b.qs__op_w_dn_pack;
        const device uchar* ms_base = reinterpret_cast<const device uchar*>(b.qs__op_ms_dn);

        const Plane::Pack16 pw0 = Plane::load16(w_base + row0 * k_row_bytes, uint(g), sub);
        const Plane::Pack16 pw1 = Plane::load16(w_base + row1 * k_row_bytes, uint(g), sub);
        const Plane::Pack16 pw2 = Plane::load16(w_base + row2 * k_row_bytes, uint(g), sub);
        const Plane::Pack16 pw3 = Plane::load16(w_base + row3 * k_row_bytes, uint(g), sub);

        const Plane::Sel16 sel0 = Plane::load_sel16(ms_base + row0 * ms_row_bytes, uint(g), sub);
        const Plane::Sel16 sel1 = Plane::load_sel16(ms_base + row1 * ms_row_bytes, uint(g), sub);
        const Plane::Sel16 sel2 = Plane::load_sel16(ms_base + row2 * ms_row_bytes, uint(g), sub);
        const Plane::Sel16 sel3 = Plane::load_sel16(ms_base + row3 * ms_row_bytes, uint(g), sub);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw0, sel0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw1, sel1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw2, sel2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw3, sel3);
    }
#endif
};

struct Stage2Hint5v2S16D16WeightHook {
    typedef Stage2HintV2PlaneWeightHook<5u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

struct Stage2Hint6v2S16D16WeightHook {
    typedef Stage2HintV2PlaneWeightHook<6u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

/// Swappable Stage-2 tile-height & weight-source policy hooks (`L187` BM=32 / SUB_N=2, `L213` BM=64 / SUB_N=1).
struct Stage2Bm32PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Int8WeightHook weight_t;
};

struct Stage2Bm64PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Int8WeightHook weight_t;
};

struct Stage2Bm32Hint4lPolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4lWeightHook weight_t;
};

struct Stage2Bm64Hint4lPolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4lWeightHook weight_t;
};

struct Stage2Bm32Hint4v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint4v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4v2S16D16WeightHook weight_t;
};

struct Stage2Bm32Hint2v2G8M5PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint2v2G8M5WeightHook weight_t;
};

struct Stage2Bm64Hint2v2G8M5PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint2v2G8M5WeightHook weight_t;
};

struct Stage2Bm32Hint5v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint5v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint5v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint5v2S16D16WeightHook weight_t;
};

struct Stage2Bm32Hint6v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint6v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint6v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint6v2S16D16WeightHook weight_t;
};

/// Input loader for Coop Stage-2 DET5 B256 (`act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores`).
struct MoeCoopStage2Det5Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kKIn = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kNOut = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S2_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S2_NSG;
    QS_STATIC_CONSTEXPR int kOtRows = TNX_COOP_S2_OT_ROWS;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S2_FG;
};

/// Input loader for inline 4-bit HINT4L-G16 Coop Stage-2 DET5 B256 (`w_dn_pack` + `ms_dn`).
struct MoeCoopStage2Det5Hint4lLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kKIn = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kNOut = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S2_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S2_NSG;
    QS_STATIC_CONSTEXPR int kOtRows = TNX_COOP_S2_OT_ROWS;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S2_FG;
};

/// Output store for Coop Stage-2 DET5 (`y [M, N_OUT] i32`, `ovf_idx [262144] u32`, `ovf_val [262144] i32`, `ovf_cnt [1] u32`).
struct MoeCoopStage2Det5Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device metal::atomic_int* y_atomic_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device metal::atomic_int*>(b.qs__op_y);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void det5_atomic_scatter(
        QS_CONST_REF(Bindings) b,
        device metal::atomic_int* y_ptr,
        float fv,
        bool hover
    ) {
        const bool is_ovf = hover || !(metal::abs(fv) < 32.0f);
        if (!metal::simd_any(is_ovf)) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (!is_ovf) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (hover || metal::isnan(fv)) {
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            metal::atomic_fetch_or_explicit(&ovf_cnt[0], 0x80000000u, metal::memory_order_relaxed);
        } else {
            const size_t idx = size_t(reinterpret_cast<const device int*>(y_ptr) - reinterpret_cast<const device int*>(b.qs__op_y));
            const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
            const int hi = int(metal::trunc(fc * 0.03125f));
            const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
            metal::atomic_fetch_add_explicit(y_ptr, lo, metal::memory_order_relaxed);
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            const uint pos = metal::atomic_fetch_add_explicit(&ovf_cnt[0], 1u, metal::memory_order_relaxed);
            if (pos < uint(TNX_COOP_S2_MAX_OVF)) {
                device metal::atomic_uint* ovf_idx = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_idx);
                device metal::atomic_int* ovf_val = reinterpret_cast<device metal::atomic_int*>(b.qs__op_ovf_val);
                metal::atomic_store_explicit(&ovf_idx[pos], uint(idx), metal::memory_order_relaxed);
                metal::atomic_store_explicit(&ovf_val[pos], hi, metal::memory_order_relaxed);
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_coop_s2_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage2Bm64PolicyHook bm_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_coop_s2_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi bm_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without unintended outlining).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_coop_s2_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

#endif // __METAL_VERSION__ >= 400

/// Composable Prefill Coop B256 Stage-2 DET5 Row-Checked Core (`L187` BM=32, `L213` BM=64).
struct MoeCoopStage2Det5B256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t BmHook;
        typedef typename BmHook::weight_t WeightHook;
        constexpr int BM = BmHook::kBM;
        constexpr int BN = TNX_COOP_S2_BN;
        constexpr int KG = TNX_SUPPORTED_INTER / TNX_COOP_S2_FG;
        constexpr int OTP = BN + 1;
        constexpr int OT_BYTES = TNX_COOP_S2_OT_ROWS * OTP * 4;
        constexpr int C_SC = (BM + BN) * KG * 4;
        constexpr int PHASE1_BYTES = WeightHook::uses_tgp_b ? (C_SC + BN * WeightHook::kBK) : OT_BYTES;
        constexpr int META_OFF = (PHASE1_BYTES > OT_BYTES) ? PHASE1_BYTES : OT_BYTES;
        return qs_u32(META_OFF + BM * 8);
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
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t BmHook;
        typedef typename BmHook::weight_t WeightHook;
        typedef typename Binding::store_t Store;

        constexpr int K_IN = Loader::kKIn;
        constexpr int N_OUT = Loader::kNOut;
        constexpr int TOPK = Loader::kTopK;
        constexpr int BM = BmHook::kBM;
        constexpr int SUB_N = BmHook::kSubN;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int BK = WeightHook::kBK;
        constexpr int KG = K_IN / FG;
        constexpr int CAP = (BM * BN) / NT;
        constexpr int OT_ROWS = Loader::kOtRows;
        constexpr int OTP = BN + 1;
        constexpr int OT_BYTES = OT_ROWS * OTP * 4;
        constexpr int C_SC = (BM + BN) * KG * 4;
        constexpr int PHASE1_BYTES = WeightHook::uses_tgp_b ? (C_SC + BN * BK) : OT_BYTES;
        constexpr int META_OFF = (PHASE1_BYTES > OT_BYTES) ? PHASE1_BYTES : OT_BYTES;
        constexpr int SMEM = META_OFF + BM * 8;
        constexpr int ROWS_PER_SG = OT_ROWS / NSG;

        static_assert(KG == 2 && BM <= NT && BN <= NT, "Served Coop Stage-2 B256 requires KG=2, BM<=NT, BN<=NT");
        static_assert(OT_BYTES >= C_SC && SMEM <= 32768, "Invalid Coop Stage-2 B256 SMEM layout");
        static_assert((C_SC % 16) == 0 && (META_OFF % 16) == 0, "Coop Stage-2 SMEM regions must be 16-byte aligned");
        static_assert(NSG < OT_ROWS && (OT_ROWS % NSG) == 0 && (BN % 32) == 0, "Invalid Coop Stage-2 scatter geometry");
        static_assert(BM == 32 || BM == 64, "Served Coop Stage-2 B256 supports BM in {32, 64}");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;
        const uint tc = b.qs__op_tcount[0];
        const uint tile_raw = qs_tgid3.x;
        const int n_blk = int(qs_tgid3.y);
        if (n_blk * BN >= N_OUT) return;
        const uint r_hi = tc * uint(SUB_N);
        if (tile_raw >= r_hi) return;

        const int m_rows = int(p.qs__op_total_pairs / uint(TOPK));
        const size_t xs_rows = size_t(p.qs__op_total_pairs);

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* ws_t = xs_t + BM * KG;
        threadgroup int* tok_t = reinterpret_cast<threadgroup int*>(smem + META_OFF);
        threadgroup float* wt_t = reinterpret_cast<threadgroup float*>(smem + META_OFF + BM * 4);

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

        if constexpr (!WeightHook::uses_tgp_b) {
            constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;

            bool hover = false;
            auto cT = op_m.template get_destination_cooperative_tensor<
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_act_q), metal::dextents<int32_t, 2>(K_IN, BM), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BM>(0, 0)),
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_w_dn), metal::dextents<int32_t, 2>(K_IN, BN), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BN>(0, 0)),
                int>();
            const ulong hm = qs_coop_s2_held_mask<CAP>(cT, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
            const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
            const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
            const int row_start = int(td.x) + sub_off;
            const uint ex = td.y;
            const int tile_rows = metal::min(BM, int(td.z + td.w) - sub_off);
            if (tile_rows <= 0) return;

            if (int(tid) < BM * 2) {
                const int g = int(tid) / BM;
                const int xr_raw = int(tid) % BM;
                const int xr = metal::min(xr_raw, tile_rows - 1);
                xs_t[g * BM + xr_raw] = b.qs__op_act_s[size_t(g) * xs_rows + size_t(row_start + xr)];
            }
            if (int(tid) < tile_rows) {
                const int orig_pair = int(b.qs__op_order[row_start + int(tid)]);
                tok_t[tid] = orig_pair / TOPK;
                const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
                wt_t[tid] = float(scores[orig_pair]);
            }

            const int n0 = n_blk * BN;
            if (int(tid) < BN) {
                const float2 wv = *reinterpret_cast<const device float2*>(
                    b.qs__op_ws_dn + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
                ws_t[tid] = wv.x;
                ws_t[BN + tid] = wv.y;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            mat_i8_t tX(
                const_cast<device int8_t*>(b.qs__op_act_q) + size_t(row_start) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, tile_rows),
                metal::array<int32_t, 2>({1, K_IN}));
            mat_i8_t tW(
                const_cast<device int8_t*>(b.qs__op_w_dn) + (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, BN),
                metal::array<int32_t, 2>({1, K_IN}));

            float acc[CAP];
            {
                auto sa0 = tX.template slice<FG, BM>(0, 0);
                auto sb0 = tW.template slice<FG, BN>(0, 0);
                auto sa1 = tX.template slice<FG, BM>(FG, 0);
                auto sb1 = tW.template slice<FG, BN>(FG, 0);
                auto cT1 = cT;
                op_m.run(sa0, sb0, cT);
                op_m.run(sa1, sb1, cT1);
                const threadgroup float* xsg0 = xs_t;
                const threadgroup float* wsg0 = ws_t;
                const threadgroup float* xsg1 = xs_t + BM;
                const threadgroup float* wsg1 = ws_t + BN;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                    }
                }
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
            device metal::atomic_int* y_base_all = Store::y_atomic_ptr(b);

#pragma clang loop unroll(full)
            for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
                if (OT_ROWS * h < tile_rows) {
                    if (h > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
                    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
                        const int lr = row_base + r_sub;
                        const int row = OT_ROWS * h + lr;
                        if (row < tile_rows) {
                            const int tok = tok_t[row];
                            if (tok >= 0 && tok < m_rows) {
                                const float w_row = wt_t[row];
                                const threadgroup float* ot_row = ot + lr * OTP + int(lane);
                                device metal::atomic_int* y_ptr = y_base_all + size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane);
                                const float v0 = ot_row[0] * w_row;
                                const float v1 = ot_row[32] * w_row;
                                const float v2 = ot_row[64] * w_row;
                                const float v3 = ot_row[96] * w_row;
                                const uint vmax_bits = metal::max(
                                    metal::max(as_type<uint>(v0) & 0x7FFFFFFFu, as_type<uint>(v1) & 0x7FFFFFFFu),
                                    metal::max(as_type<uint>(v2) & 0x7FFFFFFFu, as_type<uint>(v3) & 0x7FFFFFFFu));
                                const bool any_ovf = hover | (vmax_bits >= 0x42000000u);
                                if (!metal::simd_any(any_ovf)) {
                                    metal::atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), metal::memory_order_relaxed);
                                } else {
                                    Store::det5_atomic_scatter(b, &y_ptr[0], v0, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[32], v1, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[64], v2, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[96], v3, hover);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Inline 4-bit HINT4L-G16 -> threadgroup int8_t weight tile path (`Stage2Hint4lWeightHook`).
            // Splits each FG=256 group into 2 x BK=128 exact int32 NAX runs (multiply + multiply_accumulate),
            // preserving 0-ULP bit-exactness with `unpack(w2) + CoopStage2Det5B256` while eliminating `cT1`.
            static_assert(BK == 128 && FG == 256, "Inline HINT4L Stage-2 requires BK=128, FG=256");
            threadgroup int8_t* wb = reinterpret_cast<threadgroup int8_t*>(smem + C_SC);
            using b_tg_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>;
            b_tg_tensor sWb(wb, metal::extents<int, BK, BN>(), metal::array<int, 2>({1, BK}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto desc_ma = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            matmul2d<desc_ma, execution_simdgroups<NSG>> op_ma;

            bool hover = false;
            auto cT = op_m.template get_destination_cooperative_tensor<
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_act_q), metal::dextents<int32_t, 2>(K_IN, BM), metal::array<int32_t, 2>({1, K_IN})).template slice<BK, BM>(0, 0)),
                b_tg_tensor,
                int>();
            const ulong hm = qs_coop_s2_held_mask<CAP>(cT, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
            const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
            const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
            const int row_start = int(td.x) + sub_off;
            const uint ex = td.y;
            const int tile_rows = metal::min(BM, int(td.z + td.w) - sub_off);
            if (tile_rows <= 0) return;

            if (int(tid) < BM * 2) {
                const int g = int(tid) / BM;
                const int xr_raw = int(tid) % BM;
                const int xr = metal::min(xr_raw, tile_rows - 1);
                xs_t[g * BM + xr_raw] = b.qs__op_act_s[size_t(g) * xs_rows + size_t(row_start + xr)];
            }
            if (int(tid) < tile_rows) {
                const int orig_pair = int(b.qs__op_order[row_start + int(tid)]);
                tok_t[tid] = orig_pair / TOPK;
                const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
                wt_t[tid] = float(scores[orig_pair]);
            }

            const int n0 = n_blk * BN;
            if (int(tid) < BN) {
                const float2 wv = *reinterpret_cast<const device float2*>(
                    b.qs__op_ws_dn + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
                ws_t[tid] = wv.x;
                ws_t[BN + tid] = wv.y;
            }

            const uint c_in_row = tid & 7u;
            const uint r_local = tid >> 3;
            const size_t ex_row_base = size_t(ex) * size_t(N_OUT) + size_t(n0);
            const size_t row0 = ex_row_base + size_t(r_local);
            const size_t row1 = row0 + 32u;
            const size_t row2 = row0 + 64u;
            const size_t row3 = row0 + 96u;

            // Load g=0 metadata bitmaps once and piggyback (g=0, hk=0) unpack onto the initial barrier
            // for the unrolled HINT4L path; the rolled `kMs8Bit` (`s16d16`) path runs `(g=0, hk=0)` inside the loop.
            ulong m64_g0_0 = 0ul;
            ulong m64_g0_1 = 0ul;
            ulong m64_g0_2 = 0ul;
            ulong m64_g0_3 = 0ul;
            if constexpr (!WeightHook::kMs8Bit) {
                m64_g0_0 = b.qs__op_ms_dn[row0 * size_t(KG)];
                m64_g0_1 = b.qs__op_ms_dn[row1 * size_t(KG)];
                m64_g0_2 = b.qs__op_ms_dn[row2 * size_t(KG)];
                m64_g0_3 = b.qs__op_ms_dn[row3 * size_t(KG)];
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g0_0, m64_g0_1, m64_g0_2, m64_g0_3, r_local, c_in_row, 0, 0, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            mat_i8_t tX(
                const_cast<device int8_t*>(b.qs__op_act_q) + size_t(row_start) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, tile_rows),
                metal::array<int32_t, 2>({1, K_IN}));

            float acc[CAP];
            if constexpr (WeightHook::kMs8Bit) {
                // Keep the (g, hk) unpack+MMA loop rolled for 8-bit selector decode (`s16d16`)
                // so a single compact copy of `unpack_tile` executes across all 4 half-groups.
#pragma clang loop unroll(disable)
                for (int g = 0; g < KG; ++g) {
                    if (g > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(disable)
                    for (int hk = 0; hk < 2; ++hk) {
                        if (hk > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, 0ul, 0ul, 0ul, 0ul, r_local, c_in_row, g, hk, K_IN);
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        auto sa = tX.template slice<BK, BM>(g * FG + hk * BK, 0);
                        if (hk == 0) op_m.run(sa, sWb, cT);
                        else op_ma.run(sa, sWb, cT);
                    }
                    const threadgroup float* xsg = xs_t + g * BM;
                    const threadgroup float* wsg = ws_t + g * BN;
                    if (g == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                                acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                                acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                                acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                                acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
                            }
                        }
                    }
                }
            } else {

                // Group g=0 (k=0..255): hk=0 multiply + hk=1 multiply_accumulate -> exact int32 sum.
                auto sa00 = tX.template slice<BK, BM>(0, 0);
                op_m.run(sa00, sWb, cT);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g0_0, m64_g0_1, m64_g0_2, m64_g0_3, r_local, c_in_row, 0, 1, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa01 = tX.template slice<BK, BM>(BK, 0);
                op_ma.run(sa01, sWb, cT);

                const threadgroup float* xsg0 = xs_t;
                const threadgroup float* wsg0 = ws_t;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    }
                }

                // Group g=1 (k=256..511): load g=1 metadata once, hk=0 multiply + hk=1 multiply_accumulate.
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const ulong m64_g1_0 = b.qs__op_ms_dn[row0 * size_t(KG) + 1u];
                const ulong m64_g1_1 = b.qs__op_ms_dn[row1 * size_t(KG) + 1u];
                const ulong m64_g1_2 = b.qs__op_ms_dn[row2 * size_t(KG) + 1u];
                const ulong m64_g1_3 = b.qs__op_ms_dn[row3 * size_t(KG) + 1u];
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g1_0, m64_g1_1, m64_g1_2, m64_g1_3, r_local, c_in_row, 1, 0, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa10 = tX.template slice<BK, BM>(FG, 0);
                op_m.run(sa10, sWb, cT);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g1_0, m64_g1_1, m64_g1_2, m64_g1_3, r_local, c_in_row, 1, 1, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa11 = tX.template slice<BK, BM>(FG + BK, 0);
                op_ma.run(sa11, sWb, cT);

                const threadgroup float* xs_g1 = xs_t + BM;
                const threadgroup float* ws_g1 = ws_t + BN;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = metal::fma(float(cT[i]), xs_g1[r_c] * ws_g1[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = metal::fma(float(cT[i]), xs_g1[r_c] * ws_g1[n_c], acc[i]);
                    }
                }
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
            device metal::atomic_int* y_base_all = Store::y_atomic_ptr(b);

#pragma clang loop unroll(full)
            for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
                if (OT_ROWS * h < tile_rows) {
                    if (h > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
                    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
                        const int lr = row_base + r_sub;
                        const int row = OT_ROWS * h + lr;
                        if (row < tile_rows) {
                            const int tok = tok_t[row];
                            if (tok >= 0 && tok < m_rows) {
                                const float w_row = wt_t[row];
                                const threadgroup float* ot_row = ot + lr * OTP + int(lane);
                                device metal::atomic_int* y_ptr = y_base_all + size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane);
                                const float vh0 = ot_row[0] * w_row;
                                const float vh1 = ot_row[32] * w_row;
                                const float vh2 = ot_row[64] * w_row;
                                const float vh3 = ot_row[96] * w_row;
                                const uint vmax_bits = metal::max(
                                    metal::max(as_type<uint>(vh0) & 0x7FFFFFFFu, as_type<uint>(vh1) & 0x7FFFFFFFu),
                                    metal::max(as_type<uint>(vh2) & 0x7FFFFFFFu, as_type<uint>(vh3) & 0x7FFFFFFFu));
                                const bool any_ovf = hover | (vmax_bits >= 0x42000000u);
                                if (!metal::simd_any(any_ovf)) {
                                    metal::atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(vh0 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(vh1 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(vh2 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(vh3 * 4194304.0f)), metal::memory_order_relaxed);
                                } else {
                                    Store::det5_atomic_scatter(b, &y_ptr[0], vh0, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[32], vh1, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[64], vh2, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[96], vh3, hover);
                                }
                            }
                        }
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP
