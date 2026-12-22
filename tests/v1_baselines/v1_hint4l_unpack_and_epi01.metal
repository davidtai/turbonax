// SPDX-License-Identifier: Apache-2.0
// Verbatim v1 Metal baselines from TurboNAX 25b193e:
//   - src/hint4l/moe.metal (HINT4_MOE_MODE == 1, HINT4_N_LUT == 256, SPLIT2 row_off)
//   - src/qwen4/epilogue.metal (EPI_MODE == 2, attnGateMulRot BF16 & F16)
// Used exclusively as 0-ULP GPU reference oracles for TurboNAX v2 composable graphs.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Verbatim HINT4L G16-M8 -> INT8 unpack (`HINT4_MOE_MODE == 1`, `SPLIT2`)
// ---------------------------------------------------------------------------

struct V1Hint4lUnpackParams {
    uint total_rows;
    uint k_dim;
    uint row_off;
};

kernel void v1_hint4l_g16_m8_unpack_i8(
    device const uchar* W [[buffer(0)]],
    device const uchar* MS [[buffer(1)]],
    device const int8_t* LUT_M8 [[buffer(2)]],
    device int8_t* Q [[buffer(3)]],
    constant V1Hint4lUnpackParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint CHUNKS16_PER_THREAD = 8u;
    threadgroup uchar lut_u8[4096] __attribute__((aligned(16)));
    ((threadgroup uint4*)lut_u8)[tid] = ((const device uint4*)LUT_M8)[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t total_chunks16 = size_t(p.total_rows) * (size_t(p.k_dim) / 16u);
    const size_t w_off16 = size_t(p.row_off) * (size_t(p.k_dim) / 16u);
    const size_t base16 = size_t(tgid) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);

    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
        const size_t idx16 = base16 + size_t(u) * 256u;
        if (idx16 >= total_chunks16) break;
        const uint2 pw = ((const device uint2*)W)[w_off16 + idx16];
        const uint m_idx = uint(MS[w_off16 + idx16]);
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
        ((device uint4*)Q)[idx16] = uint4(p0, p1, p2, p3);
    }
}

// ---------------------------------------------------------------------------
// 2. Verbatim EPI-01 `attnGateMulRot` (`EPI_MODE == 2`) BF16 & F16
// ---------------------------------------------------------------------------

struct V1Epi01Params {
    uint h_cnt;
    uint m_rows;
    uint q_stride;
};

static inline float v1_splitmix_sign(ulong k_idx) {
    ulong z = k_idx + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}

template <typename OutT>
static inline void v1_epi01_body(
    device const bfloat* attn_out,
    device const bfloat* q_proj,
    device OutT* x_rot,
    constant V1Epi01Params& p,
    uint2 tgid,
    uint lane
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    const uint k_local = lane * 8u;

    const size_t a_off = (size_t(h) * size_t(p.m_rows) + size_t(m)) * 256u + size_t(k_local);
    const size_t q_off = size_t(m) * size_t(p.q_stride) + size_t(h) * 512u + 256u + size_t(k_local);

    const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(attn_out + a_off);
    const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(attn_out + a_off + 4u);
    const vec<bfloat, 4> g0 = *(const device vec<bfloat, 4>*)(q_proj + q_off);
    const vec<bfloat, 4> g1 = *(const device vec<bfloat, 4>*)(q_proj + q_off + 4u);

    const size_t k_global = size_t(h) * 256u + size_t(k_local);
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float sig0 = 1.0f / (1.0f + metal::exp(-float(g0[r])));
        const float sig1 = 1.0f / (1.0f + metal::exp(-float(g1[r])));
        v[r] = float(a0[r]) * sig0 * v1_splitmix_sign(k_global + size_t(r));
        v[4 + r] = float(a1[r]) * sig1 * v1_splitmix_sign(k_global + 4u + size_t(r));
    }

#pragma clang loop unroll(full)
    for (int bit = 1; bit < 256; bit <<= 1) {
        if (bit < 8) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                if ((r & bit) == 0) {
                    const float p0 = v[r];
                    const float q2 = v[r + bit];
                    v[r] = p0 + q2;
                    v[r + bit] = p0 - q2;
                }
            }
        } else {
            const ushort lb = ushort(bit / 8);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const float o = simd_shuffle_xor(v[r], lb);
                v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
            }
        }
    }
    const float inv_s256 = as_type<float>(0x3D800000u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) v[r] *= inv_s256;

    const size_t out_off = size_t(m) * size_t(p.h_cnt * 256u) + k_global;
    *(device vec<OutT, 4>*)(x_rot + out_off) = vec<OutT, 4>(OutT(v[0]), OutT(v[1]), OutT(v[2]), OutT(v[3]));
    *(device vec<OutT, 4>*)(x_rot + out_off + 4u) = vec<OutT, 4>(OutT(v[4]), OutT(v[5]), OutT(v[6]), OutT(v[7]));
}

kernel void v1_epi01_attn_gate_mul_rot_bf16(
    device const bfloat* attn_out [[buffer(0)]],
    device const bfloat* q_proj [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]],
    constant V1Epi01Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi01_body<bfloat>(attn_out, q_proj, x_rot, p, tgid, lane);
}

kernel void v1_epi01_attn_gate_mul_rot_f16(
    device const bfloat* attn_out [[buffer(0)]],
    device const bfloat* q_proj [[buffer(1)]],
    device half* x_rot [[buffer(2)]],
    constant V1Epi01Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi01_body<half>(attn_out, q_proj, x_rot, p, tgid, lane);
}
