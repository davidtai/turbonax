// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4v2 Scale+Shift G16 -> INT8 Unpack Core (`Hint4v2UnpackG16Core`).
//
// Exact port of `Hint4lUnpackG16U64Core` (`UNPACK_V4=3`), swapping only the weight decoder to
// `qs_hooks::HalfBitsDecode::unpack_chunk16_scale_shift_i8`:
//   - `s4d4` (`kMs8Bit = false`): `[total_rows, K / 2]` u8 + `[total_rows, K / 256]` u64 (8B-aligned)
//     -> `[total_rows, K]` int8 via `simd_shuffle` `uint2` micro-scale broadcast.
//   - `s16d16` (`kMs8Bit = true`): `[total_rows, K / 2]` u8 + `[total_rows, K / 16]` u8 (16B-aligned)
//     -> `[total_rows, K]` int8 via coalesced `uchar` selector loads (zero 64-bit shifts).
//
// Zero threadgroup memory (`0 B`), zero barriers, zero private stack allocas, 32 chunks16/thread
// (8192 chunks/TG), software-pipelined `pw_nxt`/`ms_nxt` prefetch, and optional persistent
// `grid_blocks` cap for co-scheduled prefill overlap (`M = 5121..18432`).
// Grid: `(min(ceil((total_rows * (K / 16)) / 8192), grid_blocks), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP
#define QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

namespace qs_hooks {

struct Hint4v2S4D4UnpackLoader {
    QS_STATIC_CONSTEXPR bool kMs8Bit = Hint4v2S4D4Params::kMs8Bit;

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
    static QS_DEVICE QS_FORCEINLINE ulong loadMScaleU64(QS_CONST_REF(Bindings) b, size_t word_idx) {
        return reinterpret_cast<const device ulong*>(b.qs__op_m_scales)[word_idx];
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S4D4Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }
#endif
};

struct Hint4v2S16D16UnpackLoader {
    QS_STATIC_CONSTEXPR bool kMs8Bit = Hint4v2S16D16Params::kMs8Bit;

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

        const ushort sg_half = ushort(lane >> 4);
        const uint m_sh = (lane & 15u) << 2;

        for (size_t blk = size_t(QS_BLOCK_IDX_X()); blk < total_blocks; blk += grid_stride) {
            const size_t base16 = blk * CHUNKS16_PER_TG + size_t(tid);
            const size_t sg_base16 = base16 - size_t(lane);
            const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;

            if (fast_full) {
                uint2 pw_cur = Loader::loadPack16(b, base16);
                if constexpr (!Loader::kMs8Bit) {
                    const size_t m_word0 = sg_base16 >> 4;
                    uint2 mu_cur = (lane < 2u) ? as_type<uint2>(Loader::loadMScaleU64(b, m_word0 + lane)) : uint2(0u);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const size_t idx16 = base16 + size_t(u) * 256u;
                        uint2 pw_nxt = uint2(0u);
                        uint2 mu_nxt = uint2(0u);
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            const size_t nxt16 = idx16 + 256u;
                            pw_nxt = Loader::loadPack16(b, nxt16);
                            const size_t m_word_nxt = (sg_base16 + size_t(u + 1u) * 256u) >> 4;
                            mu_nxt = (lane < 2u) ? as_type<uint2>(Loader::loadMScaleU64(b, m_word_nxt + lane)) : uint2(0u);
                        }
                        const uint2 mu_bcast = metal::simd_shuffle(mu_cur, sg_half);
                        const ulong m64 = as_type<ulong>(mu_bcast);
                        const uint sel = uint((m64 >> m_sh) & 0xFul);
                        Store::storeI8x16(b, idx16, Loader::unpack16(pw_cur, sel));
                        pw_cur = pw_nxt;
                        mu_cur = mu_nxt;
                    }
                } else {
                    uchar sel_cur = Loader::loadMScaleU8(b, base16);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const size_t idx16 = base16 + size_t(u) * 256u;
                        uint2 pw_nxt = uint2(0u);
                        uchar sel_nxt = 0u;
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            const size_t nxt16 = idx16 + 256u;
                            pw_nxt = Loader::loadPack16(b, nxt16);
                            sel_nxt = Loader::loadMScaleU8(b, nxt16);
                        }
                        Store::storeI8x16(b, idx16, Loader::unpack16(pw_cur, uint(sel_cur)));
                        pw_cur = pw_nxt;
                        sel_cur = sel_nxt;
                    }
                }
            } else {
                for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                    const size_t idx16 = base16 + size_t(u) * 256u;
                    const bool valid = (idx16 < total_chunks16);
                    if (valid) {
                        const uint2 pw = Loader::loadPack16(b, idx16);
                        uint sel = 0u;
                        if constexpr (!Loader::kMs8Bit) {
                            const ulong m64 = Loader::loadMScaleU64(b, idx16 >> 4);
                            sel = uint((m64 >> ((idx16 & 15u) << 2)) & 0xFul);
                        } else {
                            sel = uint(Loader::loadMScaleU8(b, idx16));
                        }
                        Store::storeI8x16(b, idx16, Loader::unpack16(pw, sel));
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
