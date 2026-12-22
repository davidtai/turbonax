// SPDX-License-Identifier: Apache-2.0
// Composable HINT4L G16-M8 -> INT8 Unpack Core with SPLIT2 Row-Slice Support (`Hint4lUnpackV43Core`).
//
// Matches TurboNAX v1 `src/hint4l/moe.metal` `HINT4_MOE_MODE == 1` (`HINT4_N_LUT == 256`, `GROUP_SIZE == 16`)
// bit-for-bit (0-ULP):
//   - Cooperative 4 KiB threadgroup LUT load from single-owner `qs_hint4_lut_g16_m8[4096]` (16-byte aligned).
//   - 8 software-pipelined 16-element chunks per thread on full threadgroups + exact tail loop.
//   - Full `SPLIT2` support via `row_off` (`w_off16 = size_t(row_off) * (size_t(k_dim) / 16u)`).
//   - Composes swappable `Binding::in_t` (`Hint4lG16M8PackLoader`) and `Binding::store_t` (`Hint4lUnpackI8Store`).
//
// Grid: (ceilDiv(total_rows * (k_dim / 16), 256 * 8), 1, 1), Threadgroup: (256, 1, 1).

#ifndef QS_NAX_INT8_HINT4L_UNPACK_CORE_QKH_HPP
#define QS_NAX_INT8_HINT4L_UNPACK_CORE_QKH_HPP

namespace qs_hooks {

/// `Binding::in_t` packed HINT4L G16-M8 loader (`w_pack` u8 [rows, K/2] as uint2 chunks + `m_scales` u8 [rows, K/16]).
struct Hint4lG16M8PackLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_chunk16(
        QS_CONST_REF(Bindings) b,
        size_t chunk_idx,
        thread uint2& out_pw,
        thread uint& out_m
    ) {
        const device uint2* w_u2 = reinterpret_cast<const device uint2*>(b.qs__op_w_pack);
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_m_scales);
        out_pw = w_u2[chunk_idx];
        out_m = uint(ms_u8[chunk_idx]);
    }
#endif
};

/// `Binding::store_t` unpacked INT8 16-byte chunk store (`q_out` i8 [total_rows, K] as uint4 chunks).
struct Hint4lUnpackI8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_chunk16(
        QS_CONST_REF(Bindings) b,
        size_t dst_chunk_idx,
        uint4 wr
    ) {
        device uint4* q_u4 = reinterpret_cast<device uint4*>(b.qs__op_q_out);
        q_u4[dst_chunk_idx] = wr;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE uint4 qs_hint4l_decode_pack16(
    uint2 pw,
    uint m_idx,
    const threadgroup uchar* lut_u8
) {
    const threadgroup uchar* r = lut_u8 + (m_idx << 4);
    const uint a = pw.x;
    const uint b = pw.y;
    const uint p0 = uint(r[a & 0xFu]) | (uint(r[(a >> 4) & 0xFu]) << 8)
                  | (uint(r[(a >> 8) & 0xFu]) << 16) | (uint(r[(a >> 12) & 0xFu]) << 24);
    const uint p1 = uint(r[(a >> 16) & 0xFu]) | (uint(r[(a >> 20) & 0xFu]) << 8)
                  | (uint(r[(a >> 24) & 0xFu]) << 16) | (uint(r[a >> 28]) << 24);
    const uint p2 = uint(r[b & 0xFu]) | (uint(r[(b >> 4) & 0xFu]) << 8)
                  | (uint(r[(b >> 8) & 0xFu]) << 16) | (uint(r[(b >> 12) & 0xFu]) << 24);
    const uint p3 = uint(r[(b >> 16) & 0xFu]) | (uint(r[(b >> 20) & 0xFu]) << 8)
                  | (uint(r[(b >> 24) & 0xFu]) << 16) | (uint(r[b >> 28]) << 24);
    return uint4(p0, p1, p2, p3);
}
#endif

/// Composable HINT4L G16-M8 -> INT8 Unpack Core with `SPLIT2` row-slice offset (`row_off`).
/// Grid: `(ceilDiv(total_rows * (k_dim / 16), 2048), 1, 1)`, TG: `(256, 1, 1)`, SMEM: `4096` bytes.
struct Hint4lUnpackV43Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t PackLoader;
        typedef typename Binding::store_t OutStore;

        constexpr uint CHUNKS16_PER_THREAD = 8u;
        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

        threadgroup uchar* lut_u8 = reinterpret_cast<threadgroup uchar*>(smem);
        reinterpret_cast<threadgroup uint4*>(lut_u8)[tid] =
            reinterpret_cast<const constant uint4*>(qs_hint4_lut_g16_m8)[tid];
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Invariant enforced by CBC op_contract: k_dim >= 256 && (k_dim % 256) == 0,
        // so k_dim / 16 is exact and every row starts on a 16-element (8-byte w_pack / 16-byte q_out) boundary.
        const size_t chunks_per_row = size_t(p.qs__op_k_dim) / 16u;
        const size_t total_chunks16 = size_t(p.qs__op_total_rows) * chunks_per_row;
        const size_t w_off16 = size_t(p.qs__op_row_off) * chunks_per_row;
        const size_t base16 = size_t(qs_tgid3.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);

        if (base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u < total_chunks16) {
            uint2 pw_cur;
            uint m_cur;
            PackLoader::load_chunk16(b, w_off16 + base16, pw_cur, m_cur);
#pragma clang loop unroll(full)
            for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                const size_t idx16 = base16 + size_t(u) * 256u;
                uint2 pw_nxt = uint2(0u);
                uint m_nxt = 0u;
                if (u + 1u < CHUNKS16_PER_THREAD) {
                    const size_t nxt16 = idx16 + 256u;
                    PackLoader::load_chunk16(b, w_off16 + nxt16, pw_nxt, m_nxt);
                }
                const uint4 wr = qs_hint4l_decode_pack16(pw_cur, m_cur, lut_u8);
                OutStore::store_chunk16(b, idx16, wr);
                pw_cur = pw_nxt;
                m_cur = m_nxt;
            }
        } else {
            for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                const size_t idx16 = base16 + size_t(u) * 256u;
                if (idx16 >= total_chunks16) break;
                uint2 pw;
                uint m_idx;
                PackLoader::load_chunk16(b, w_off16 + idx16, pw, m_idx);
                const uint4 wr = qs_hint4l_decode_pack16(pw, m_idx, lut_u8);
                OutStore::store_chunk16(b, idx16, wr);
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

#endif // QS_NAX_INT8_HINT4L_UNPACK_CORE_QKH_HPP
