// SPDX-License-Identifier: Apache-2.0
// Verbatim v1 Metal baselines from TurboNAX 25b193e `src/qwen4/epilogue.metal`:
//   - EPI_MODE == 1: gdnNormGateRot (BF16 & F16)
//   - EPI_MODE == 3: gdnNormGateQuantPrefill (production default NGQ_FAST=0, :365-437)
//   - EPI_MODE == 4: attnGateMulQuantPrefill (production default EPIQ_FAST=0, :548-590, strided q_proj)
//   - EPI_MODE == 9: rmsNormRotH256 (BF16 & F16)
// Used exclusively as 0-ULP GPU reference oracles for TurboNAX v2 composable graphs.

#include <metal_stdlib>
using namespace metal;

static inline float v1e_splitmix_sign(ulong k_idx) {
    ulong z = k_idx + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}

static inline void v1e_fwht256_unscaled(thread float (&v)[8], uint lane) {
#pragma clang loop unroll(full)
    for (int bit = 1; bit < 256; bit <<= 1) {
        if (bit < 8) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                if ((r & bit) == 0) {
                    const float p = v[r];
                    const float q2 = v[r + bit];
                    v[r] = p + q2;
                    v[r + bit] = p - q2;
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
}

static inline void v1e_fwht256(thread float (&v)[8], uint lane) {
    v1e_fwht256_unscaled(v, lane);
    const float inv_s256 = as_type<float>(0x3D800000u);
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) v[r] *= inv_s256;
}

// ---------------------------------------------------------------------------
// 1. EPI_MODE == 1: gdnNormGateRot (BF16 & F16)
// ---------------------------------------------------------------------------

struct V1GdnEpiParams {
    uint hv;
    uint m_rows;
    uint z_stride;
    uint z_off;
    uint eps_bits;
};

template <typename OutT>
static inline void v1_epi1_body(
    device const bfloat* y,
    device const bfloat* z_buf,
    device const bfloat* norm_w,
    device OutT* x_rot,
    constant V1GdnEpiParams& p,
    uint2 tgid,
    uint lane
) {
    const uint blk = tgid.x;
    const uint m = tgid.y;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint h = blk * 2u + half_sg;
    const uint d_base = sub * 8u;

    const size_t y_off = (size_t(m) * size_t(p.hv) + size_t(h)) * 128u + size_t(d_base);
    const size_t z_off = size_t(m) * size_t(p.z_stride) + size_t(p.z_off) + size_t(h) * 128u + size_t(d_base);

    const vec<bfloat, 4> y0 = *(const device vec<bfloat, 4>*)(y + y_off);
    const vec<bfloat, 4> y1 = *(const device vec<bfloat, 4>*)(y + y_off + 4u);
    const vec<bfloat, 4> z0 = *(const device vec<bfloat, 4>*)(z_buf + z_off);
    const vec<bfloat, 4> z1 = *(const device vec<bfloat, 4>*)(z_buf + z_off + 4u);
    const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(norm_w + d_base);
    const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(norm_w + d_base + 4u);

    float yf[8];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float a = float(y0[r]);
        const float b = float(y1[r]);
        yf[r] = a;
        yf[4 + r] = b;
        sum_sq = metal::fma(a, a, sum_sq);
        sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

    const float eps = as_type<float>(p.eps_bits);
    const float inv_rms = metal::rsqrt(sum_sq * 0.0078125f + eps);
    const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
        const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
        const float g0 = 1.0f / (1.0f + metal::exp(-float(z0[r])));
        const float g1 = 1.0f / (1.0f + metal::exp(-float(z1[r])));
        v[r] = float(bfloat(n0 * g0)) * v1e_splitmix_sign(k_blk + size_t(r));
        v[4 + r] = float(bfloat(n1 * g1)) * v1e_splitmix_sign(k_blk + 4u + size_t(r));
    }
    v1e_fwht256(v, lane);
    const size_t out_off = size_t(m) * size_t(p.hv) * 128u + k_blk;
    *(device vec<OutT, 4>*)(x_rot + out_off) = vec<OutT, 4>(OutT(v[0]), OutT(v[1]), OutT(v[2]), OutT(v[3]));
    *(device vec<OutT, 4>*)(x_rot + out_off + 4u) = vec<OutT, 4>(OutT(v[4]), OutT(v[5]), OutT(v[6]), OutT(v[7]));
}

kernel void v1_epi1_gdn_norm_gate_rot_bf16(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z_buf [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device bfloat* x_rot [[buffer(3)]],
    constant V1GdnEpiParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi1_body<bfloat>(y, z_buf, norm_w, x_rot, p, tgid, lane);
}

kernel void v1_epi1_gdn_norm_gate_rot_f16(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z_buf [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device half* x_rot [[buffer(3)]],
    constant V1GdnEpiParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi1_body<half>(y, z_buf, norm_w, x_rot, p, tgid, lane);
}

// ---------------------------------------------------------------------------
// 2. EPI_MODE == 3: gdnNormGateQuantPrefill (production default NGQ_FAST=0, 25b193e:365-437)
// ---------------------------------------------------------------------------

template <bool MUTANT_USE_ROUND>
static inline void v1_epi3_body(
    device const bfloat* y,
    device const bfloat* z_buf,
    device const bfloat* norm_w,
    device int8_t* xq,
    device float* xs,
    constant V1GdnEpiParams& p,
    uint2 tgid,
    uint lane
) {
    const uint blk = tgid.x;
    const uint m = tgid.y;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint h = blk * 2u + half_sg;
    const uint d_base = sub * 8u;

    const size_t y_off = (size_t(m) * size_t(p.hv) + size_t(h)) * 128u + size_t(d_base);
    const size_t z_off = size_t(m) * size_t(p.z_stride) + size_t(p.z_off) + size_t(h) * 128u + size_t(d_base);

    const vec<bfloat, 4> y0 = *(const device vec<bfloat, 4>*)(y + y_off);
    const vec<bfloat, 4> y1 = *(const device vec<bfloat, 4>*)(y + y_off + 4u);
    const vec<bfloat, 4> z0 = *(const device vec<bfloat, 4>*)(z_buf + z_off);
    const vec<bfloat, 4> z1 = *(const device vec<bfloat, 4>*)(z_buf + z_off + 4u);
    const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(norm_w + d_base);
    const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(norm_w + d_base + 4u);

    float yf[8];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float a = float(y0[r]);
        const float b = float(y1[r]);
        yf[r] = a;
        yf[4 + r] = b;
        sum_sq = metal::fma(a, a, sum_sq);
        sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
    sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

    const float eps = as_type<float>(p.eps_bits);
    const float inv_rms = metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps));
    const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
        const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
        const float g0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z0[r])));
        const float g1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z1[r])));
        v[r] = float(bfloat(n0 * g0)) * v1e_splitmix_sign(k_blk + size_t(r));
        v[4 + r] = float(bfloat(n1 * g1)) * v1e_splitmix_sign(k_blk + 4u + size_t(r));
    }

    v1e_fwht256(v, lane);
    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::fast::max(amax, metal::fast::abs(v[r]));
    amax = simd_max(amax);
    const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), 1e-20f);
    const float inv = metal::precise::divide(1.0f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float r0 = MUTANT_USE_ROUND ? metal::round(v[r] * inv) : metal::fast::rint(v[r] * inv);
        const float r1 = MUTANT_USE_ROUND ? metal::round(v[4 + r] * inv) : metal::fast::rint(v[4 + r] * inv);
        q0[r] = char(metal::fast::clamp(r0, -127.0f, 127.0f));
        q1[r] = char(metal::fast::clamp(r1, -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(p.hv) * 128u + k_blk;
    *(device uint2*)(xq + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (lane == 0u) xs[size_t(blk) * size_t(p.m_rows) + size_t(m)] = sv;
}

kernel void v1_epi3_gdn_norm_gate_quant(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z_buf [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device int8_t* xq [[buffer(3)]],
    device float* xs [[buffer(4)]],
    constant V1GdnEpiParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi3_body<false>(y, z_buf, norm_w, xq, xs, p, tgid, lane);
}

kernel void v1_epi3_gdn_norm_gate_quant_round_mutant(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z_buf [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device int8_t* xq [[buffer(3)]],
    device float* xs [[buffer(4)]],
    constant V1GdnEpiParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi3_body<true>(y, z_buf, norm_w, xq, xs, p, tgid, lane);
}

// ---------------------------------------------------------------------------
// 3. EPI_MODE == 4: attnGateMulQuantPrefill (production default EPIQ_FAST=0, 25b193e:548-590)
// ---------------------------------------------------------------------------

struct V1Epi4Params {
    uint h_cnt;
    uint m_rows;
    uint q_stride;
};

template <bool MUTANT_USE_ROUND>
static inline void v1_epi4_body(
    device const bfloat* attn_out,
    device const bfloat* q_proj,
    device int8_t* xq,
    device float* xs,
    constant V1Epi4Params& p,
    uint2 tgid,
    uint lane
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    const uint k_local = lane * 8u;
    const size_t k_global = size_t(h) * 256u + size_t(k_local);
    const size_t a_off = (size_t(h) * size_t(p.m_rows) + size_t(m)) * 256u + size_t(k_local);
    const size_t q_off = size_t(m) * size_t(p.q_stride) + size_t(h) * 512u + 256u + size_t(k_local);

    const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(attn_out + a_off);
    const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(attn_out + a_off + 4u);
    const vec<bfloat, 4> g0 = *(const device vec<bfloat, 4>*)(q_proj + q_off);
    const vec<bfloat, 4> g1 = *(const device vec<bfloat, 4>*)(q_proj + q_off + 4u);

    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float sig0 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[r])));
        const float sig1 = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[r])));
        v[r] = float(a0[r]) * sig0 * v1e_splitmix_sign(k_global + size_t(r));
        v[4 + r] = float(a1[r]) * sig1 * v1e_splitmix_sign(k_global + 4u + size_t(r));
    }

    v1e_fwht256(v, lane);
    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) amax = metal::fast::max(amax, metal::fast::abs(v[r]));
    amax = simd_max(amax);
    const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), 1e-20f);
    const float inv = metal::precise::divide(1.0f, sv);
    char4 q0, q1;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float r0 = MUTANT_USE_ROUND ? metal::round(v[r] * inv) : metal::fast::rint(v[r] * inv);
        const float r1 = MUTANT_USE_ROUND ? metal::round(v[4 + r] * inv) : metal::fast::rint(v[4 + r] * inv);
        q0[r] = char(metal::fast::clamp(r0, -127.0f, 127.0f));
        q1[r] = char(metal::fast::clamp(r1, -127.0f, 127.0f));
    }
    const size_t out_off = size_t(m) * size_t(p.h_cnt * 256u) + k_global;
    *(device char4*)(xq + out_off) = q0;
    *(device char4*)(xq + out_off + 4u) = q1;
    if (lane == 0u) xs[size_t(h) * size_t(p.m_rows) + size_t(m)] = sv;
}

kernel void v1_epi4_attn_gate_mul_quant(
    device const bfloat* attn_out [[buffer(0)]],
    device const bfloat* q_proj [[buffer(1)]],
    device int8_t* xq [[buffer(2)]],
    device float* xs [[buffer(3)]],
    constant V1Epi4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi4_body<false>(attn_out, q_proj, xq, xs, p, tgid, lane);
}

kernel void v1_epi4_attn_gate_mul_quant_round_mutant(
    device const bfloat* attn_out [[buffer(0)]],
    device const bfloat* q_proj [[buffer(1)]],
    device int8_t* xq [[buffer(2)]],
    device float* xs [[buffer(3)]],
    constant V1Epi4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_epi4_body<true>(attn_out, q_proj, xq, xs, p, tgid, lane);
}

// ---------------------------------------------------------------------------
// 4. EPI_MODE == 9: rmsNormRotH256 (BF16 & F16)
// ---------------------------------------------------------------------------

struct V1Epi9Params {
    uint m_rows;
    uint norm_dim;
    uint row_dim;
    uint eps_bits;
};

template <typename OutT>
static inline void v1_epi9_body(
    device const bfloat* x,
    device const bfloat* norm_w,
    device OutT* x_rot,
    constant V1Epi9Params& p,
    uint2 tgid,
    uint sgid,
    uint lane,
    threadgroup float* sg_sums,
    threadgroup float* inv_buf
) {
    const uint nsg = p.norm_dim / 256u;
    const uint blks_per_row = p.row_dim / 256u;
    const uint m = tgid.y;
    const size_t w_off = size_t(sgid) * 256u + size_t(lane) * 8u;
    const size_t x_off = size_t(m) * size_t(p.norm_dim) + w_off;

    const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x + x_off);
    const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x + x_off + 4u);
    const vec<bfloat, 4> w0 = *(const device vec<bfloat, 4>*)(norm_w + w_off);
    const vec<bfloat, 4> w1 = *(const device vec<bfloat, 4>*)(norm_w + w_off + 4u);

    float xf[8];
    float sum_sq = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float a = float(x0[r]);
        const float b = float(x1[r]);
        xf[r] = a;
        xf[4 + r] = b;
        sum_sq = metal::fma(a, a, sum_sq);
        sum_sq = metal::fma(b, b, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    if (lane == 0u) sg_sums[sgid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float tot = lane < nsg ? sg_sums[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) {
            const float eps = as_type<float>(p.eps_bits);
            inv_buf[0] = metal::precise::rsqrt(tot / float(p.norm_dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_buf[0];

    const uint row_blk = sgid % blks_per_row;
    const size_t k_local = size_t(row_blk) * 256u + size_t(lane) * 8u;
    float v[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const float p0 = float(bfloat(w0[r] * bfloat(xf[r] * inv)));
        const float p1 = float(bfloat(w1[r] * bfloat(xf[4 + r] * inv)));
        v[r] = p0 * v1e_splitmix_sign(k_local + size_t(r));
        v[4 + r] = p1 * v1e_splitmix_sign(k_local + 4u + size_t(r));
    }

    v1e_fwht256(v, lane);
    *(device vec<OutT, 4>*)(x_rot + x_off) = vec<OutT, 4>(OutT(v[0]), OutT(v[1]), OutT(v[2]), OutT(v[3]));
    *(device vec<OutT, 4>*)(x_rot + x_off + 4u) = vec<OutT, 4>(OutT(v[4]), OutT(v[5]), OutT(v[6]), OutT(v[7]));
}

kernel void v1_epi9_rms_norm_rot_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]],
    constant V1Epi9Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[32];
    threadgroup float inv_buf[1];
    v1_epi9_body<bfloat>(x, norm_w, x_rot, p, tgid, sgid, lane, sg_sums, inv_buf);
}

kernel void v1_epi9_rms_norm_rot_f16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device half* x_rot [[buffer(2)]],
    constant V1Epi9Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[32];
    threadgroup float inv_buf[1];
    v1_epi9_body<half>(x, norm_w, x_rot, p, tgid, sgid, lane, sg_sums, inv_buf);
}
