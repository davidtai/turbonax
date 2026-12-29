// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wave 11 Hot HINT4L-G16 MoE Stage-1 BF16 NAX Core (`HINT4_MOE_MODE == 24`).
//
// Exact 0-ULP port of `hint4l_moe_hot_s1_ws_bf16` (`src/hint4l/moe.metal:8332-8575`):
//   - Weight-Stationary K-Outer / M-Inner BF16 NAX (W4A16, `HINT4_LUT_G16_BF16`, `K=2048`, `N=1024`, `K_TOP=8`).
//   - SMEM = 16,384 B exact (2 TGs/core = 8 SGs/core): `s_tok` aliased in prologue, zero `ws_t` SMEM.
//   - Accumulates 4x `BK=64` slices via `op_m` + 3x `op_a` and folds `WS` once per `FG=256` block.
//   - Writes disjoint hot rows `[0, EXP_OFF[num_hot])` directly into `y` (`[total_pairs, N]`, sorted layout).
//     Under Quicksilver's single-CB concurrent encoder + `memoryBarrierBuffers()`, no dummy `SYNC` buffer is needed.
//   - Grid: `(N / 64 = 16, max_hot_tiles, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).

#ifndef QS_HINT4L_MOE_HOT_S1_WS_BF16_CORE_QKH_HPP
#define QS_HINT4L_MOE_HOT_S1_WS_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_H4_DECODE_S1_K
#error "TNX_H4_DECODE_S1_K must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_K"
#endif
#ifndef TNX_H4_DECODE_S1_N
#error "TNX_H4_DECODE_S1_N must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_N"
#endif
#ifndef TNX_H4_DECODE_S1_TOPK
#error "TNX_H4_DECODE_S1_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_TOPK"
#endif

static_assert(TNX_H4_DECODE_S1_K == 2048 && TNX_H4_DECODE_S1_N == 1024 && TNX_H4_DECODE_S1_TOPK == 8,
              "Hint4lMoeHotS1WsBf16Core expects K=2048, N=1024, K_TOP=8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_UNUSED constant bfloat TNX_H4_HOT_S1_LUT_G16_BF16[256] = {
     bfloat(-36),  bfloat(-27),  bfloat(-21),  bfloat(-16),  bfloat(-12),   bfloat(-9),   bfloat(-5),   bfloat(-2),    bfloat(2),    bfloat(5),    bfloat(9),   bfloat(12),   bfloat(16),   bfloat(21),   bfloat(27),   bfloat(36),
     bfloat(-42),  bfloat(-32),  bfloat(-25),  bfloat(-19),  bfloat(-14),  bfloat(-10),   bfloat(-6),   bfloat(-2),    bfloat(2),    bfloat(6),   bfloat(10),   bfloat(14),   bfloat(19),   bfloat(25),   bfloat(32),   bfloat(42),
     bfloat(-48),  bfloat(-36),  bfloat(-28),  bfloat(-22),  bfloat(-16),  bfloat(-11),   bfloat(-7),   bfloat(-2),    bfloat(2),    bfloat(7),   bfloat(11),   bfloat(16),   bfloat(22),   bfloat(28),   bfloat(36),   bfloat(48),
     bfloat(-54),  bfloat(-41),  bfloat(-32),  bfloat(-25),  bfloat(-19),  bfloat(-13),   bfloat(-8),   bfloat(-3),    bfloat(3),    bfloat(8),   bfloat(13),   bfloat(19),   bfloat(25),   bfloat(32),   bfloat(41),   bfloat(54),
     bfloat(-60),  bfloat(-45),  bfloat(-35),  bfloat(-28),  bfloat(-21),  bfloat(-14),   bfloat(-9),   bfloat(-3),    bfloat(3),    bfloat(9),   bfloat(14),   bfloat(21),   bfloat(28),   bfloat(35),   bfloat(45),   bfloat(60),
     bfloat(-66),  bfloat(-50),  bfloat(-39),  bfloat(-30),  bfloat(-23),  bfloat(-16),   bfloat(-9),   bfloat(-3),    bfloat(3),    bfloat(9),   bfloat(16),   bfloat(23),   bfloat(30),   bfloat(39),   bfloat(50),   bfloat(66),
     bfloat(-72),  bfloat(-55),  bfloat(-43),  bfloat(-33),  bfloat(-25),  bfloat(-17),  bfloat(-10),   bfloat(-3),    bfloat(3),   bfloat(10),   bfloat(17),   bfloat(25),   bfloat(33),   bfloat(43),   bfloat(55),   bfloat(72),
     bfloat(-78),  bfloat(-59),  bfloat(-46),  bfloat(-36),  bfloat(-27),  bfloat(-19),  bfloat(-11),   bfloat(-4),    bfloat(4),   bfloat(11),   bfloat(19),   bfloat(27),   bfloat(36),   bfloat(46),   bfloat(59),   bfloat(78),
     bfloat(-83),  bfloat(-64),  bfloat(-50),  bfloat(-39),  bfloat(-29),  bfloat(-20),  bfloat(-12),   bfloat(-4),    bfloat(4),   bfloat(12),   bfloat(20),   bfloat(29),   bfloat(39),   bfloat(50),   bfloat(64),   bfloat(83),
     bfloat(-90),  bfloat(-68),  bfloat(-54),  bfloat(-42),  bfloat(-31),  bfloat(-22),  bfloat(-13),   bfloat(-4),    bfloat(4),   bfloat(13),   bfloat(22),   bfloat(31),   bfloat(42),   bfloat(54),   bfloat(68),   bfloat(90),
    bfloat(-100),  bfloat(-71),  bfloat(-57),  bfloat(-44),  bfloat(-33),  bfloat(-23),  bfloat(-14),   bfloat(-5),    bfloat(5),   bfloat(14),   bfloat(23),   bfloat(33),   bfloat(44),   bfloat(57),   bfloat(71),  bfloat(100),
     bfloat(-94),  bfloat(-78),  bfloat(-61),  bfloat(-47),  bfloat(-35),  bfloat(-25),  bfloat(-15),   bfloat(-5),    bfloat(5),   bfloat(15),   bfloat(25),   bfloat(35),   bfloat(47),   bfloat(61),   bfloat(78),   bfloat(94),
    bfloat(-110),  bfloat(-76),  bfloat(-64),  bfloat(-50),  bfloat(-37),  bfloat(-26),  bfloat(-15),   bfloat(-5),    bfloat(5),   bfloat(15),   bfloat(26),   bfloat(37),   bfloat(50),   bfloat(64),   bfloat(76),  bfloat(110),
    bfloat(-104),  bfloat(-84),  bfloat(-68),  bfloat(-53),  bfloat(-40),  bfloat(-28),  bfloat(-16),   bfloat(-5),    bfloat(5),   bfloat(16),   bfloat(28),   bfloat(40),   bfloat(53),   bfloat(68),   bfloat(84),  bfloat(104),
    bfloat(-117),  bfloat(-88),  bfloat(-73),  bfloat(-56),  bfloat(-42),  bfloat(-29),  bfloat(-17),   bfloat(-6),    bfloat(6),   bfloat(17),   bfloat(29),   bfloat(42),   bfloat(56),   bfloat(73),   bfloat(88),  bfloat(117),
    bfloat(-127),  bfloat(-91),  bfloat(-75),  bfloat(-58),  bfloat(-44),  bfloat(-31),  bfloat(-18),   bfloat(-6),    bfloat(6),   bfloat(18),   bfloat(31),   bfloat(44),   bfloat(58),   bfloat(75),   bfloat(91),  bfloat(127)
};
#endif

namespace qs_hooks {

struct Hint4lHotS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16HotS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint2v2G8M5HotS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16HotS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16HotS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4lHotS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_N + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeHotS1WsBf16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 16384u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP, typename C>
    static QS_DEVICE QS_FORCEINLINE ulong held_mask(thread C& c, thread bool& over) {
        static_assert(CAP <= 64, "one bit an element");
        over = over || short(c.get_capacity()) > CAP;
        ulong m = 0;
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
        return m;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 decode8_bf16_u4(constant bfloat* row, uint w32) {
        const metal::vec<bfloat, 4> lo(
            row[(w32 >>  0) & 0xFu], row[(w32 >>  4) & 0xFu],
            row[(w32 >>  8) & 0xFu], row[(w32 >> 12) & 0xFu]);
        const metal::vec<bfloat, 4> hi(
            row[(w32 >> 16) & 0xFu], row[(w32 >> 20) & 0xFu],
            row[(w32 >> 24) & 0xFu], row[(w32 >> 28) & 0xFu]);
        return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t Loader;
        constexpr int K = TNX_H4_DECODE_S1_K;         // 2048
        constexpr int N = TNX_H4_DECODE_S1_N;         // 1024
        constexpr int K_TOP = TNX_H4_DECODE_S1_TOPK;  // 8
        constexpr int BM_STEP = 16;
        constexpr int BN = 64;
        constexpr int BK = 64;
        constexpr int NSG = 4;
        constexpr int NT = 128;
        constexpr int CAP = (BM_STEP * BN) / NT;      // 8
        constexpr int FG = 256;
        constexpr int KG = K / FG;                    // 8
        constexpr int NSL = K / BK;                   // 32
        constexpr int OTP = BN + 4;                   // 68
        static_assert(CAP == 8, "MODE 24 CAP must be 8");

        const uint n_tile = uint(QS_BLOCK_IDX_X());
        const uint ht_idx = uint(QS_BLOCK_IDX_Y());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint num_ht = b.qs__op_hot_meta[1];
        if (ht_idx >= num_ht) return;

        const uint tb = ht_idx * 4u;
        const uint ex = b.qs__op_hot_tiles[tb];
        const uint p0 = b.qs__op_hot_tiles[tb + 1u];
        const int cnt = int(b.qs__op_hot_tiles[tb + 2u]);
        const int n0 = int(n_tile) * BN;
        if (cnt <= 0 || n0 >= N) return;
        const int n_msteps = (cnt + BM_STEP - 1) / BM_STEP;

        union HotS1Smem {
            struct {
                bfloat w_tg[BN * BK];   // 8,192 B
                bfloat x_tg[64 * BK];   // 8,192 B
            } comp;                     // 16,384 B
            uint s_tok[64];             //    256 B (prologue only)
            float ot[BM_STEP][OTP];     //  4,352 B (epilogue only)
        };
        static_assert(sizeof(HotS1Smem) == 16384u, "HINT4_MOE_MODE 24 SMEM must be 16384 B");
        threadgroup HotS1Smem& smem = *reinterpret_cast<threadgroup HotS1Smem*>(smem_raw);

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        const device uchar* W = b.qs__op_w;
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y);

        if (tid < 64u) {
            const uint rc = metal::min(tid, uint(cnt - 1));
            smem.s_tok[tid] = SORTED_PAIR[p0 + rc] / uint(K_TOP);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint x_r0 = tid >> 3;         // 0..15
        const uint x_c0 = (tid & 7u) * 8u;  // 0, 8, ..., 56
        const uint tok_r0 = smem.s_tok[0 * BM_STEP + int(x_r0)];
        const uint tok_r1 = smem.s_tok[1 * BM_STEP + int(x_r0)];
        const uint tok_r2 = smem.s_tok[2 * BM_STEP + int(x_r0)];
        const uint tok_r3 = smem.s_tok[3 * BM_STEP + int(x_r0)];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r_w = tid >> 1;          // 0..63
        const uint h_w = tid & 1u;          // 0..1
        constexpr size_t W_ROW_BYTES = (Loader::kBits == 4u) ? size_t(K / 2) : (size_t(KG) * size_t(32u * Loader::kBits));
        const device uchar* w_row_ptr = W + (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * W_ROW_BYTES;
        const size_t ms_row_base = (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(KG);
        const size_t ws_tile_base = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG);
        threadgroup uint4* wdst = reinterpret_cast<threadgroup uint4*>(smem.comp.w_tg + r_w * uint(BK) + h_w * 32u);

        constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
        using x_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BM_STEP>, tensor_inline>;
        using w_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>;
        w_tg_tensor sW(smem.comp.w_tg, extents<int, BK, BN>(), array<int, 2>({1, BK}));
        auto cT0 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
        auto cT1 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
        auto cT2 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
        auto cT3 = op_m.template get_destination_cooperative_tensor<x_tg_tensor, w_tg_tensor, float>();
        bool hover = false;
        const ulong hm = held_mask<CAP>(cT0, hover);
        const bool hfull = (hm == TNX_FULL_MASK(CAP));

        float acc0[CAP];
        float acc1[CAP];
        float acc2[CAP];
        float acc3[CAP];

        ulong m64_reg = 0ul;
        for (int sl = 0; sl < NSL; ++sl) {
            const int g = sl >> 2;
            const uint hk = uint(sl & 3);
            if constexpr (Loader::kHint4Format != 2u) {
                if (hk == 0u) {
                    m64_reg = ulong(b.qs__op_ms[ms_row_base + size_t(g)]);
                }
            }
            uint4 pw = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                pw = *reinterpret_cast<const device uint4*>(w_row_ptr + size_t(sl) * 32u + size_t(h_w) * 16u);
            }
            const uint chunk32 = (hk << 1) | h_w;
            if constexpr (Loader::kBits == 4u) {
                if constexpr (Loader::kHint4Format == 0u) {
                    const uint m_byte = uint((m64_reg >> (chunk32 * 8u)) & 0xFFul);
                    constant bfloat* r0 = TNX_H4_HOT_S1_LUT_G16_BF16 + ((m_byte & 0xFu) << 4);
                    constant bfloat* r1 = TNX_H4_HOT_S1_LUT_G16_BF16 + ((m_byte >> 4) << 4);
                    wdst[0] = decode8_bf16_u4(r0, pw.x);
                    wdst[1] = decode8_bf16_u4(r0, pw.y);
                    wdst[2] = decode8_bf16_u4(r1, pw.z);
                    wdst[3] = decode8_bf16_u4(r1, pw.w);
                } else {
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(g)) * 8u + size_t(chunk32)];
                    float s0, d0, s1, d1;
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 & 0xFFu), s0, d0);
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 >> 8u), s1, d1);
                    wdst[0] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw.x, s0, d0);
                    wdst[1] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw.y, s0, d0);
                    wdst[2] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw.z, s1, d1);
                    wdst[3] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw.w, s1, d1);
                }
            } else if constexpr (Loader::kBits == 2u) {
                typedef ::qs_hooks::HalfBitsPlaneDecode<2u> Plane;
                const typename Plane::Pack32 pw2 = Plane::load32(w_row_ptr, uint(g), chunk32);
                const typename Plane::Sel32 sel = Plane::load_sel32_at_blk(
                    reinterpret_cast<const device uchar*>(b.qs__op_ms) + (ms_row_base + size_t(g)) * size_t(Plane::kMsBlockBytes), chunk32
                );
                Plane::decode32_bf16_u4(pw2, sel, wdst);
            } else {
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                const typename Plane::Pack32 pw = Plane::load32(w_row_ptr, uint(g), chunk32);
                const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(g)) * 8u + size_t(chunk32)];
                Plane::decode32_bf16_u4(pw, uint(ms16 & 0xFFu), uint(ms16 >> 8u), wdst);
            }

            const size_t k_off = size_t(sl) * size_t(BK) + size_t(x_c0);
            *reinterpret_cast<threadgroup uint4*>(smem.comp.x_tg + size_t(0 * BM_STEP + int(x_r0)) * size_t(BK) + size_t(x_c0)) =
                *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r0) * size_t(K) + k_off);
            if (n_msteps > 1) {
                *reinterpret_cast<threadgroup uint4*>(smem.comp.x_tg + size_t(1 * BM_STEP + int(x_r0)) * size_t(BK) + size_t(x_c0)) =
                    *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r1) * size_t(K) + k_off);
            }
            if (n_msteps > 2) {
                *reinterpret_cast<threadgroup uint4*>(smem.comp.x_tg + size_t(2 * BM_STEP + int(x_r0)) * size_t(BK) + size_t(x_c0)) =
                    *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r2) * size_t(K) + k_off);
            }
            if (n_msteps > 3) {
                *reinterpret_cast<threadgroup uint4*>(smem.comp.x_tg + size_t(3 * BM_STEP + int(x_r0)) * size_t(BK) + size_t(x_c0)) =
                    *reinterpret_cast<const device uint4*>(X_ROT + size_t(tok_r3) * size_t(K) + k_off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            x_tg_tensor sX0(smem.comp.x_tg, extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
            if (hk == 0u) {
                op_m.run(sX0, sW, cT0);
                if (n_msteps > 1) {
                    x_tg_tensor sX1(smem.comp.x_tg + size_t(1 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_m.run(sX1, sW, cT1);
                }
                if (n_msteps > 2) {
                    x_tg_tensor sX2(smem.comp.x_tg + size_t(2 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_m.run(sX2, sW, cT2);
                }
                if (n_msteps > 3) {
                    x_tg_tensor sX3(smem.comp.x_tg + size_t(3 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_m.run(sX3, sW, cT3);
                }
            } else {
                op_a.run(sX0, sW, cT0);
                if (n_msteps > 1) {
                    x_tg_tensor sX1(smem.comp.x_tg + size_t(1 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_a.run(sX1, sW, cT1);
                }
                if (n_msteps > 2) {
                    x_tg_tensor sX2(smem.comp.x_tg + size_t(2 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_a.run(sX2, sW, cT2);
                }
                if (n_msteps > 3) {
                    x_tg_tensor sX3(smem.comp.x_tg + size_t(3 * BM_STEP * BK), extents<int, BK, BM_STEP>(), array<int, 2>({1, BK}));
                    op_a.run(sX3, sW, cT3);
                }
            }

            if (hk == 3u) {
                const size_t ws_g_off = ws_tile_base + size_t(g);
                if (g == 0) {
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = cT0[i] * ws_v;
                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = cT0[i] * ws_v;
                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                        }
                    }
                } else {
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                            if (n_msteps > 1) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
                            if (n_msteps > 2) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
                            if (n_msteps > 3) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                            if (n_msteps > 1) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
                            if (n_msteps > 2) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
                            if (n_msteps > 3) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int lr = int(x_r0);
        const int c0 = int(x_c0);
        auto flush_ms = [&](int ms, const thread float (&a_ms)[CAP]) __attribute__((always_inline)) {
            if (ms > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hover) {
                TNX_FOR_HELD(cT0, i, r_c, n_c) {
                    smem.ot[r_c][n_c] = TNX_NAN;
                }
            } else if (hfull) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                    smem.ot[r_c][n_c] = a_ms[i];
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                    smem.ot[r_c][n_c] = a_ms[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int row = ms * BM_STEP + lr;
            if (row < cnt) {
                const threadgroup float* src = &smem.ot[lr][c0];
                device bfloat* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);
                const vec<bfloat, 4> v0 = vec<bfloat, 4>(bfloat(src[0]), bfloat(src[1]), bfloat(src[2]), bfloat(src[3]));
                const vec<bfloat, 4> v1 = vec<bfloat, 4>(bfloat(src[4]), bfloat(src[5]), bfloat(src[6]), bfloat(src[7]));
                *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
            }
        };
        flush_ms(0, acc0);
        if (n_msteps > 1) flush_ms(1, acc1);
        if (n_msteps > 2) flush_ms(2, acc2);
        if (n_msteps > 3) flush_ms(3, acc3);
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_HOT_S1_WS_BF16_CORE_QKH_HPP
