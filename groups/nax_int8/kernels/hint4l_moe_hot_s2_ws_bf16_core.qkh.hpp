// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wave 11 Hot HINT4L-G16 MoE Stage-2 BF16 NAX Core (`HINT4_MOE_MODE == 25`).
//
// Exact 0-ULP port of `hint4l_moe_hot_s2_ws_bf16` (`src/hint4l/moe.metal:8577-8835`):
//   - Weight-Stationary K-Outer / M-Inner BF16 NAX (W4A16, DIRECT_X zero-SMEM input + double-buffered `w_tg[2]`).
//   - SMEM = 16,384 B exact (2 TGs/core = 8 SGs/core): zero `ws_t` SMEM.
//   - Reads contiguous `act_rot[p0..p0+cnt-1, 512]`, multiplies `scores[sorted_pair[p0+row]]` in epilogue,
//     and writes disjoint hot rows `[0, EXP_OFF[num_hot])` directly into `y` (`[total_pairs, 2048]`, sorted layout).
//     Under Quicksilver's single-CB concurrent encoder + `memoryBarrierBuffers()`, no dummy `SYNC` buffer is needed.
//   - Grid: `(N / 64 = 32, max_hot_tiles, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).

#ifndef QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP
#define QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_H4_DECODE_S2_INTER
#error "TNX_H4_DECODE_S2_INTER must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_INTER"
#endif
#ifndef TNX_H4_DECODE_S2_K_OUT
#error "TNX_H4_DECODE_S2_K_OUT must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_K_OUT"
#endif

static_assert(TNX_H4_DECODE_S2_INTER == 512 && TNX_H4_DECODE_S2_K_OUT == 2048,
              "Hint4lMoeHotS2WsBf16Core expects K=512, N=2048");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_UNUSED constant bfloat TNX_H4_HOT_S2_LUT_G16_BF16[256] = {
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

struct Hint4lHotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint2v2G8M5HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4lHotS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_K_OUT + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeHotS2WsBf16Core {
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
        constexpr int K = TNX_H4_DECODE_S2_INTER;   // 512
        constexpr int N = TNX_H4_DECODE_S2_K_OUT;   // 2048
        constexpr int BM_STEP = 16;
        constexpr int BN = 64;
        constexpr int BK = 64;
        constexpr int NSG = 4;
        constexpr int NT = 128;
        constexpr int CAP = (BM_STEP * BN) / NT;    // 8
        constexpr int FG = 256;
        constexpr int KG = K / FG;                  // 2
        constexpr int NSL = K / BK;                 // 8
        constexpr int OTP = BN + 4;                 // 68
        static_assert(CAP == 8, "MODE 25 CAP must be 8");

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

        union HotS2Smem {
            bfloat w_tg[2][BN * BK];   // 16,384 B double-buffered W
            struct {
                float ot[BM_STEP][OTP]; //  4,352 B
                float s_sc[64];         //    256 B
            } epi;
        };
        static_assert(sizeof(HotS2Smem) == 16384u, "HINT4_MOE_MODE 25 SMEM must be 16384 B");
        threadgroup HotS2Smem& smem = *reinterpret_cast<threadgroup HotS2Smem*>(smem_raw);

        const device bfloat* ACT_ROT_SORTED = reinterpret_cast<const device bfloat*>(b.qs__op_act_rot);
        const device uchar* W = b.qs__op_w;
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;
        const device bfloat* SCORES = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y);

        const uint r_w = tid >> 1;
        const uint h_w = tid & 1u;
        constexpr size_t W_ROW_BYTES = (Loader::kBits == 4u) ? size_t(K / 2) : (size_t(KG) * size_t(32u * Loader::kBits));
        const device uchar* w_row_ptr = W + (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * W_ROW_BYTES;
        const size_t ms_row_base = (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(KG);
        const size_t ws_tile_base = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG);
        ulong m64_0 = 0ul;
        ulong m64_1 = 0ul;
        if constexpr (Loader::kHint4Format != 2u) {
            m64_0 = ulong(b.qs__op_ms[ms_row_base]);
            m64_1 = ulong(b.qs__op_ms[ms_row_base + 1u]);
        }

        // Prologue unpack sl = 0 into smem.w_tg[0]
        {
            uint4 pw0 = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                pw0 = *reinterpret_cast<const device uint4*>(w_row_ptr + size_t(h_w) * 16u);
            }
            threadgroup uint4* wdst0 = reinterpret_cast<threadgroup uint4*>(smem.w_tg[0] + r_w * uint(BK) + h_w * 32u);
            if constexpr (Loader::kBits == 4u) {
                if constexpr (Loader::kHint4Format == 0u) {
                    const uint m_byte0 = uint((m64_0 >> (h_w * 8u)) & 0xFFul);
                    constant bfloat* r0 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte0 & 0xFu) << 4);
                    constant bfloat* r1 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte0 >> 4) << 4);
                    wdst0[0] = decode8_bf16_u4(r0, pw0.x);
                    wdst0[1] = decode8_bf16_u4(r0, pw0.y);
                    wdst0[2] = decode8_bf16_u4(r1, pw0.z);
                    wdst0[3] = decode8_bf16_u4(r1, pw0.w);
                } else {
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[ms_row_base * 8u + size_t(h_w)];
                    float s0, d0, s1, d1;
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 & 0xFFu), s0, d0);
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 >> 8u), s1, d1);
                    wdst0[0] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.x, s0, d0);
                    wdst0[1] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.y, s0, d0);
                    wdst0[2] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.z, s1, d1);
                    wdst0[3] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.w, s1, d1);
                }
            } else if constexpr (Loader::kBits == 2u) {
                typedef ::qs_hooks::HalfBitsPlaneDecode<2u> Plane;
                const typename Plane::Pack32 pw0_2 = Plane::load32(w_row_ptr, 0u, h_w);
                const typename Plane::Sel32 sel = Plane::load_sel32_at_blk(
                    reinterpret_cast<const device uchar*>(b.qs__op_ms) + ms_row_base * size_t(Plane::kMsBlockBytes), h_w
                );
                Plane::decode32_bf16_u4(pw0_2, sel, wdst0);
            } else {
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                const typename Plane::Pack32 pw0 = Plane::load32(w_row_ptr, 0u, h_w);
                const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[ms_row_base * 8u + size_t(h_w)];
                Plane::decode32_bf16_u4(pw0, uint(ms16 & 0xFFu), uint(ms16 >> 8u), wdst0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX(
            const_cast<device bfloat*>(ACT_ROT_SORTED) + size_t(p0) * size_t(K),
            dextents<int32_t, 2>(K, cnt),
            array<int32_t, 2>({1, K}));
        using w_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>;
        auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        bool hover = false;
        const ulong hm = held_mask<CAP>(cT0, hover);
        const bool hfull = (hm == TNX_FULL_MASK(CAP));

        float acc0[CAP];
        float acc1[CAP];
        float acc2[CAP];
        float acc3[CAP];

        for (int sl = 0; sl < NSL; ++sl) {
            const int cur = sl & 1;
            const int nxt = cur ^ 1;
            const int g = sl >> 2;
            const int hk = sl & 3;

            uint4 pw_nxt = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                if (sl + 1 < NSL) {
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row_ptr + size_t(sl + 1) * 32u + size_t(h_w) * 16u);
                }
            }
            struct EmptyPack32 {};
            using PlanePack32 = typename metal::conditional<
                Loader::kBits != 4u,
                typename ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u>::Pack32,
                EmptyPack32>::type;
            PlanePack32 p_nxt;
            if constexpr (Loader::kBits != 4u) {
                if (sl + 1 < NSL) {
                    const int sl_n = sl + 1;
                    const uint chunk32_n = (uint(sl_n & 3) << 1) | h_w;
                    p_nxt = ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits>::load32(w_row_ptr, uint(sl_n >> 2), chunk32_n);
                }
            }

            w_tg_tensor sW_cur(smem.w_tg[cur], extents<int, BK, BN>(), array<int, 2>({1, BK}));
            auto sX0 = tX.slice(sl * BK, 0);
            if (hk == 0) {
                op_m.run(sX0, sW_cur, cT0);
                if (n_msteps > 1) {
                    auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
                    op_m.run(sX1, sW_cur, cT1);
                }
                if (n_msteps > 2) {
                    auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
                    op_m.run(sX2, sW_cur, cT2);
                }
                if (n_msteps > 3) {
                    auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
                    op_m.run(sX3, sW_cur, cT3);
                }
            } else {
                op_a.run(sX0, sW_cur, cT0);
                if (n_msteps > 1) {
                    auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
                    op_a.run(sX1, sW_cur, cT1);
                }
                if (n_msteps > 2) {
                    auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
                    op_a.run(sX2, sW_cur, cT2);
                }
                if (n_msteps > 3) {
                    auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
                    op_a.run(sX3, sW_cur, cT3);
                }
            }

            if (sl + 1 < NSL) {
                const int sl_n = sl + 1;
                const uint chunk32_n = (uint(sl_n & 3) << 1) | h_w;
                threadgroup uint4* wdst_n = reinterpret_cast<threadgroup uint4*>(smem.w_tg[nxt] + r_w * uint(BK) + h_w * 32u);
                if constexpr (Loader::kBits == 4u) {
                    if constexpr (Loader::kHint4Format == 0u) {
                        const ulong m64_n = (sl_n < 4) ? m64_0 : m64_1;
                        const uint m_byte_n = uint((m64_n >> (chunk32_n * 8u)) & 0xFFul);
                        constant bfloat* r0 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte_n & 0xFu) << 4);
                        constant bfloat* r1 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte_n >> 4) << 4);
                        wdst_n[0] = decode8_bf16_u4(r0, pw_nxt.x);
                        wdst_n[1] = decode8_bf16_u4(r0, pw_nxt.y);
                        wdst_n[2] = decode8_bf16_u4(r1, pw_nxt.z);
                        wdst_n[3] = decode8_bf16_u4(r1, pw_nxt.w);
                    } else {
                        const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(sl_n >> 2)) * 8u + size_t(chunk32_n)];
                        float s0, d0, s1, d1;
                        ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 & 0xFFu), s0, d0);
                        ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 >> 8u), s1, d1);
                        wdst_n[0] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.x, s0, d0);
                        wdst_n[1] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.y, s0, d0);
                        wdst_n[2] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.z, s1, d1);
                        wdst_n[3] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.w, s1, d1);
                    }
                } else if constexpr (Loader::kBits == 2u) {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<2u> Plane;
                    const typename Plane::Sel32 sel = Plane::load_sel32_at_blk(
                        reinterpret_cast<const device uchar*>(b.qs__op_ms) + (ms_row_base + size_t(sl_n >> 2)) * size_t(Plane::kMsBlockBytes), chunk32_n
                    );
                    Plane::decode32_bf16_u4(p_nxt, sel, wdst_n);
                } else {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(sl_n >> 2)) * 8u + size_t(chunk32_n)];
                    Plane::decode32_bf16_u4(p_nxt, uint(ms16 & 0xFFu), uint(ms16 >> 8u), wdst_n);
                }
            }

            if (hk == 3) {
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

        if (int(tid) < cnt) {
            smem.epi.s_sc[tid] = float(SCORES[SORTED_PAIR[p0 + tid]]);
        }

        const int lr = int(tid >> 3);
        const int c0 = int((tid & 7u) * 8u);
        auto flush_ms = [&](int ms, const thread float (&a_ms)[CAP]) __attribute__((always_inline)) {
            if (ms > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hover) {
                TNX_FOR_HELD(cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = TNX_NAN;
                }
            } else if (hfull) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = a_ms[i];
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = a_ms[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int row = ms * BM_STEP + lr;
            if (row < cnt) {
                const float sc = smem.epi.s_sc[row];
                const threadgroup float* src = &smem.epi.ot[lr][c0];
                device bfloat* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);
                const vec<bfloat, 4> v0 = vec<bfloat, 4>(bfloat(src[0] * sc), bfloat(src[1] * sc), bfloat(src[2] * sc), bfloat(src[3] * sc));
                const vec<bfloat, 4> v1 = vec<bfloat, 4>(bfloat(src[4] * sc), bfloat(src[5] * sc), bfloat(src[6] * sc), bfloat(src[7] * sc));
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

#endif // QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP
