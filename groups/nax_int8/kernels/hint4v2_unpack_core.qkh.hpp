// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4v2 (16s x 16d) G16 -> INT8 Unpack Core (`Hint4v2UnpackG16Core`).
//
// Exact port of `Hint4lUnpackG16U64Core` (`UNPACK_V4=3`), swapping only the weight decoder to
// `qs_hooks::HalfBitsDecode::unpack_chunk16_scale_shift_i8`:
//   - `s16d16` (`16s x 16d`, 4.625 bpw): `[total_rows, K / 2]` u8 + `[total_rows, K / 16]` u8 (16B-aligned)
//     -> `[total_rows, K]` int8 via coalesced `uchar` selector loads (zero 64-bit shifts).
//
// Zero threadgroup memory (`0 B`), zero barriers, zero private stack allocas, 32 chunks16/thread
// (8192 chunks/TG), software-pipelined `pw_nxt`/`ms_nxt` prefetch, and optional persistent
// `grid_blocks` cap for co-scheduled prefill overlap (`S1: 5121..63488`, `S2: 7169..63488`).
// Grid: `(min(ceil((total_rows * (K / 16)) / 8192), grid_blocks), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP
#define QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

namespace qs_hooks {

struct Hint4v2S16D16UnpackLoader {
    QS_STATIC_CONSTEXPR bool kMs8Bit = Hint4v2S16D16Params::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint2 loadPack16(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uint2*>(b.qs__op_w_pack)[idx16];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uchar*>(b.qs__op_m_scales)[idx16];
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }
#endif
};

/// Width-parameterized `b256-plane` G16 -> INT8 unpack loader (`Bits` in `{3, 5, 6}`).
template <qs_u32 Bits>
struct HintV2PlaneUnpackLoader {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Bits;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uchar*>(b.qs__op_m_scales)[idx16];
    }
#endif
};

struct Hint2v2G8M5UnpackLoader {
    typedef HalfBitsPlaneDecode<2u> Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }
};

struct Hint5v2S16D16UnpackLoader {
    typedef HintV2PlaneUnpackLoader<5u> Impl;
    typedef Impl::Plane Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Impl::kBits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return Impl::loadMScaleU8(b, idx16);
    }
#endif
};

struct Hint6v2S16D16UnpackLoader {
    typedef HintV2PlaneUnpackLoader<6u> Impl;
    typedef Impl::Plane Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Impl::kBits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return Impl::loadMScaleU8(b, idx16);
    }
#endif
};

struct Hint4v2UnpackStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeI8x16(QS_CONST_REF(Bindings) b, size_t idx16, uint4 val) {
        reinterpret_cast<device uint4*>(b.qs__op_q_out)[idx16] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4v2UnpackG16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint tid = QS_HW_WARP_ID() * 32u + lane;
        const size_t total_chunks16 = size_t(p.qs__op_total_rows) * (size_t(p.qs__op_k_dim) >> 4);
        constexpr uint CHUNKS16_PER_THREAD = 32u;
        constexpr size_t CHUNKS16_PER_TG = 256u * CHUNKS16_PER_THREAD;
        const size_t total_blocks = (total_chunks16 + CHUNKS16_PER_TG - 1u) / CHUNKS16_PER_TG;
        const size_t grid_stride = (p.qs__op_grid_blocks > 0u) ? size_t(p.qs__op_grid_blocks) : total_blocks;

        for (size_t blk = size_t(QS_BLOCK_IDX_X()); blk < total_blocks; blk += grid_stride) {
            const size_t base16 = blk * CHUNKS16_PER_TG + size_t(tid);
            const size_t sg_base16 = base16 - size_t(lane);
            const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;

            if (fast_full) {
                if constexpr (Loader::kBits == 4u) {
                    const device uint2* w_base = reinterpret_cast<const device uint2*>(b.qs__op_w_pack) + base16;
                    const device uint4* ms_base = reinterpret_cast<const device uint4*>(b.qs__op_m_scales) + (sg_base16 >> 4);
                    device uint4* out_base = reinterpret_cast<device uint4*>(b.qs__op_q_out) + base16;
                    const ushort sg_half = ushort(lane >> 4);
                    const bool ms_hi_pair = (lane & 8u) != 0u;
                    const bool ms_hi_word = (lane & 4u) != 0u;
                    const uint ms_bsh = (lane & 3u) << 3u;
                    uint2 pw_cur = w_base[0];
                    uint4 ms_cur = (lane < 2u) ? ms_base[lane] : uint4(0u);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const uint off = u * 256u;
                        uint2 pw_nxt = uint2(0u);
                        uint4 ms_nxt = uint4(0u);
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            pw_nxt = w_base[off + 256u];
                            ms_nxt = (lane < 2u) ? ms_base[(u + 1u) * 16u + lane] : uint4(0u);
                        }
                        const uint4 ms_bcast = metal::simd_shuffle(ms_cur, sg_half);
                        const uint ms_w = ms_hi_pair
                            ? (ms_hi_word ? ms_bcast.w : ms_bcast.z)
                            : (ms_hi_word ? ms_bcast.y : ms_bcast.x);
                        const uint sel = (ms_w >> ms_bsh) & 0xFFu;
                        out_base[off] = Loader::unpack16(pw_cur, sel);
                        pw_cur = pw_nxt;
                        ms_cur = ms_nxt;
                    }
                } else if constexpr (Loader::kBits == 2u) {
                    typedef typename Loader::Plane Plane;
                    typedef typename Plane::Pack16 Pack16;
                    typedef typename Plane::Sel16 Sel16;
                    const uint sub = lane & 15u;
                    const size_t blk0 = base16 >> 4;
                    const device uchar* w_blk_base = b.qs__op_w_pack + blk0 * size_t(Plane::kBlockBytes);
                    const device uchar* ms_blk_base = b.qs__op_m_scales + blk0 * size_t(Plane::kMsBlockBytes);
                    constexpr uint W_STEP_BYTES = 16u * Plane::kBlockBytes;
                    constexpr uint MS_STEP_BYTES = 16u * Plane::kMsBlockBytes;
                    device uint4* out_base = reinterpret_cast<device uint4*>(b.qs__op_q_out) + base16;
                    Pack16 pw_cur = Plane::load16_at_blk(w_blk_base, sub);
                    Sel16 sel_cur = Plane::load_sel16_at_blk(ms_blk_base, sub);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const uint off = u * 256u;
                        Pack16 pw_nxt = Plane::zero16();
                        Sel16 sel_nxt = { 0u, 0u };
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            pw_nxt = Plane::load16_at_blk(w_blk_base + size_t(u + 1u) * size_t(W_STEP_BYTES), sub);
                            sel_nxt = Plane::load_sel16_at_blk(ms_blk_base + size_t(u + 1u) * size_t(MS_STEP_BYTES), sub);
                        }
                        out_base[off] = Plane::unpack16_i8(pw_cur, sel_cur);
                        pw_cur = pw_nxt;
                        sel_cur = sel_nxt;
                    }
                } else {
                    typedef typename Loader::Plane Plane;
                    typedef typename Plane::Pack16 Pack16;
                    const uint sub = lane & 15u;
                    const device uchar* w_blk_base = b.qs__op_w_pack + (base16 >> 4) * size_t(Plane::kBlockBytes);
                    constexpr uint BLK_STEP_BYTES = 16u * Plane::kBlockBytes;
                    const device uint4* ms_base = reinterpret_cast<const device uint4*>(b.qs__op_m_scales) + (sg_base16 >> 4);
                    device uint4* out_base = reinterpret_cast<device uint4*>(b.qs__op_q_out) + base16;
                    const ushort sg_half = ushort(lane >> 4);
                    const bool ms_hi_pair = (lane & 8u) != 0u;
                    const bool ms_hi_word = (lane & 4u) != 0u;
                    const uint ms_bsh = (lane & 3u) << 3u;
                    Pack16 pw_cur = Plane::load16_at_blk(w_blk_base, sub);
                    uint4 ms_cur = (lane < 2u) ? ms_base[lane] : uint4(0u);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const uint off = u * 256u;
                        Pack16 pw_nxt = Plane::zero16();
                        uint4 ms_nxt = uint4(0u);
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            pw_nxt = Plane::load16_at_blk(w_blk_base + size_t(u + 1u) * size_t(BLK_STEP_BYTES), sub);
                            ms_nxt = (lane < 2u) ? ms_base[(u + 1u) * 16u + lane] : uint4(0u);
                        }
                        const uint4 ms_bcast = metal::simd_shuffle(ms_cur, sg_half);
                        const uint ms_w = ms_hi_pair
                            ? (ms_hi_word ? ms_bcast.w : ms_bcast.z)
                            : (ms_hi_word ? ms_bcast.y : ms_bcast.x);
                        const uint sel = (ms_w >> ms_bsh) & 0xFFu;
                        out_base[off] = Plane::unpack16_i8(pw_cur, sel);
                        pw_cur = pw_nxt;
                        ms_cur = ms_nxt;
                    }
                }
            } else {
                for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                    const size_t idx16 = base16 + size_t(u) * 256u;
                    if (idx16 < total_chunks16) {
                        if constexpr (Loader::kBits == 4u) {
                            const uint2 pw = Loader::loadPack16(b, idx16);
                            const uint sel = uint(Loader::loadMScaleU8(b, idx16));
                            Store::storeI8x16(b, idx16, Loader::unpack16(pw, sel));
                        } else if constexpr (Loader::kBits == 2u) {
                            typedef typename Loader::Plane Plane;
                            const size_t b_idx = idx16 >> 4;
                            const uint sub = uint(idx16 & 15u);
                            const typename Plane::Pack16 pw = Plane::load16_at_blk(
                                b.qs__op_w_pack + b_idx * size_t(Plane::kBlockBytes), sub
                            );
                            const typename Plane::Sel16 sel = Plane::load_sel16_at_blk(
                                b.qs__op_m_scales + b_idx * size_t(Plane::kMsBlockBytes), sub
                            );
                            Store::storeI8x16(b, idx16, Plane::unpack16_i8(pw, sel));
                        } else {
                            typedef typename Loader::Plane Plane;
                            const typename Plane::Pack16 pw = Plane::load16_at_blk(
                                b.qs__op_w_pack + (idx16 >> 4) * size_t(Plane::kBlockBytes),
                                uint(idx16 & 15u)
                            );
                            const uint sel = uint(Loader::loadMScaleU8(b, idx16));
                            Store::storeI8x16(b, idx16, Plane::unpack16_i8(pw, sel));
                        }
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP
