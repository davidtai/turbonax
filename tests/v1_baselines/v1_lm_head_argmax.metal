// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 reference kernels (`25b193e:src/w8a8/hint8_gemv.metal` `HINT8_STEP == 1`
// for H256 pure rotation bf16/f16; `25b193e:src/w8a8/hint8_decode.metal` for `HINT8_STEP == 6` HINT8 B256F LM-head
// block argmax), `HINT8_STEP == 10` (Q4-G64 LM-head block argmax), and `HINT8_STEP == 7`
// (shard reduction -> `pmass [M, SHARDS, 4] f32`).

#include <metal_stdlib>
using namespace metal;

static inline float v1_lm_splitmix_sign(size_t idx) {
    ulong z = ulong(idx) + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (z & 1ul) != 0ul ? -1.0f : 1.0f;
}

struct V1H256RotParams {
    uint m_rows;
    uint k_dim;
};

template <typename OT>
static inline void v1_step1_h256_rot_body(
    const device bfloat* x,
    device OT* x_rot,
    constant V1H256RotParams& p,
    uint3 tgid,
    uint sgi,
    uint lane
) {
    constexpr int NSG = 4;
    constexpr int H_BLK = 256;
    constexpr int RR = 8;
    const int M = int(p.m_rows);
    const int K = int(p.k_dim);
    const int nb = K / H_BLK;
    const int seg = int(tgid.x) * NSG + int(sgi);
    const int m = int(tgid.y);
    if (seg >= nb || m >= M) return;

    const size_t row = size_t(m) * size_t(K);
    const int k0 = seg * H_BLK + int(lane) * RR;

    float v[RR];
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) {
        v[r] = float(x[row + size_t(k0 + r)]) * v1_lm_splitmix_sign(size_t(k0 + r));
    }

#pragma clang loop unroll(full)
    for (int bit = 1; bit < H_BLK; bit <<= 1) {
        if (bit < RR) {
#pragma clang loop unroll(full)
            for (int r = 0; r < RR; ++r) {
                if ((r & bit) == 0) {
                    const float p0 = v[r];
                    const float q2 = v[r + bit];
                    v[r] = p0 + q2;
                    v[r + bit] = p0 - q2;
                }
            }
        } else {
            const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
            for (int r = 0; r < RR; ++r) {
                const float o = simd_shuffle_xor(v[r], lb);
                v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
            }
        }
    }

    const float c = 0.0625f;
#pragma clang loop unroll(full)
    for (int r = 0; r < RR; ++r) v[r] *= c;

#pragma clang loop unroll(full)
    for (int r = 0; r < RR; r += 2) {
        *(device vec<OT, 2>*)(x_rot + row + size_t(k0 + r)) = vec<OT, 2>(OT(v[r]), OT(v[r + 1]));
    }
}

kernel void v1_step1_h256_rot_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* x_rot [[buffer(1)]],
    constant V1H256RotParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_step1_h256_rot_body<bfloat>(x, x_rot, p, tgid, sgi, lane);
}

kernel void v1_step1_h256_rot_f16(
    const device bfloat* x [[buffer(0)]],
    device half* x_rot [[buffer(1)]],
    constant V1H256RotParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    v1_step1_h256_rot_body<half>(x, x_rot, p, tgid, sgi, lane);
}

struct V1LmHeadArgmaxParams {
    uint m_rows;
    uint vocab;
    uint k_dim;
    uint n_tot;
    uint num_tgs;
    uint has_mask;
    uint softcap_bits;
    uint inv_softcap_bits;
};

template <typename XT>
kernel void v1_step6_hint8_block_argmax_t(
    const device XT* x_rot [[buffer(0)]],
    const device int8_t* wq [[buffer(1)]],
    const device float* ws [[buffer(2)]],
    const device uchar* mask [[buffer(3)]],
    device float* out_v [[buffer(4)]],
    device int* out_i [[buffer(5)]],
    constant V1LmHeadArgmaxParams& p [[buffer(6)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int NSG = 8;
    constexpr int LPR = 16;
    constexpr int ROWS_SG = 2;
    constexpr int BN = NSG * ROWS_SG;
    const int BM = int(p.m_rows);
    const int VOCAB = int(p.vocab);
    const int K = int(p.k_dim);
    const int N_TOT = int(p.n_tot);
    const int NUM_TGS = int(p.num_tgs);
    const int nb = K / 256;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int tgid = int(tgid3.x);
    const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
    const bool live_n = n < VOCAB;
    const int n_safe = min(n, VOCAB - 1);
    const size_t w_off = size_t(n_safe) * size_t(K);
    const float softcap = as_type<float>(p.softcap_bits);
    const float inv_softcap = as_type<float>(p.inv_softcap_bits);

    float acc[16];
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        const int k_init = lk * 16;
        uint4 w4_cur = *(const device uint4*)(wq + w_off + k_init);
        float ws_cur = ws[size_t(n_safe)];
        for (int b = 0; b < nb; ++b) {
            uint4 w4_nxt = uint4(0);
            float ws_nxt = 0.0f;
            if (b + 1 < nb) {
                const int k_nxt = (b + 1) * 256 + k_init;
                w4_nxt = *(const device uint4*)(wq + w_off + k_nxt);
                ws_nxt = ws[size_t(b + 1) * size_t(N_TOT) + size_t(n_safe)];
            }
            const char4 c0 = as_type<char4>(w4_cur.x);
            const char4 c1 = as_type<char4>(w4_cur.y);
            const char4 c2 = as_type<char4>(w4_cur.z);
            const char4 c3 = as_type<char4>(w4_cur.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
            const int k = b * 256 + k_init;
            for (int m = 0; m < BM; ++m) {
                const device uint4* xu = (const device uint4*)(x_rot + size_t(m) * size_t(K) + k);
                const uint4 u0 = xu[0];
                const uint4 u1 = xu[1];
                const float4 x0 = float4(as_type<vec<XT, 4>>(u0.xy));
                const float4 x1 = float4(as_type<vec<XT, 4>>(u0.zw));
                const float4 x2 = float4(as_type<vec<XT, 4>>(u1.xy));
                const float4 x3 = float4(as_type<vec<XT, 4>>(u1.zw));
                const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                acc[m] = fma(d, ws_cur, acc[m]);
            }
            w4_cur = w4_nxt;
            ws_cur = ws_nxt;
        }
    }

    for (int m = 0; m < BM; ++m) {
        for (ushort off = 1; off < ushort(LPR); off <<= 1) {
            acc[m] += simd_shuffle_xor(acc[m], off);
        }
    }

    bool masked = false;
    if (lk == 0 && live_n && p.has_mask != 0u) masked = (mask[n] != 0u);
    const bool active = (lk == 0) && live_n && !masked;

    threadgroup float tg_v[16 * NSG];
    threadgroup int tg_i[16 * NSG];
    for (int m = 0; m < BM; ++m) {
        float bv = -INFINITY;
        int bi = VOCAB;
        if (active) {
            const float raw_v = float(bfloat(acc[m]));
            const float cval = (p.softcap_bits != 0u) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (!isnan(cval) && cval != -INFINITY) {
                bv = cval;
                bi = n;
            }
        }
        for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            tg_v[m * NSG + int(sgi)] = bv;
            tg_i[m * NSG + int(sgi)] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
        const uint m = tid;
        float gmx = tg_v[m * uint(NSG) + 0u];
        int gid = tg_i[m * uint(NSG) + 0u];
        for (uint s = 1u; s < uint(NSG); ++s) {
            const float ov = tg_v[m * uint(NSG) + s];
            const int oi = tg_i[m * uint(NSG) + s];
            if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
        }
        const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
        out_v[at] = gmx;
        out_i[at] = gid;
    }
}

template [[host_name("v1_step6_hint8_block_argmax")]]
kernel void v1_step6_hint8_block_argmax_t<bfloat>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

template [[host_name("v1_step6_hint8_block_argmax_f16")]]
kernel void v1_step6_hint8_block_argmax_t<half>(
    const device half*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

// Verbatim compile-time-specialized timing baseline matching `25b193e:src/w8a8/hint8_decode.metal`
// (`HINT8_STEP == 6`, default `BMAX_NSG=8, BMAX_RPT=1, BMAX_PAIR=0, B_BLK=256, IS_ROW_MODE=0`,
// compile-time `XT, BM, VOCAB, NUM_TGS, HAS_MASK=0, SOFTCAP_BITS=0` exactly as served in `hint8_decode.zig:1329-1337`).
template <typename XT, int BM, int VOCAB, int NUM_TGS>
kernel void v1_step6_hint8_block_argmax_bm_t(
    const device XT* x_rot [[buffer(0)]],
    const device int8_t* wq [[buffer(1)]],
    const device float* ws [[buffer(2)]],
    const device uchar* mask [[buffer(3)]],
    device float* out_v [[buffer(4)]],
    device int* out_i [[buffer(5)]],
    constant V1LmHeadArgmaxParams& p [[buffer(6)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)mask;
    constexpr int NSG = 8;
    constexpr int LPR = 16;
    constexpr int ROWS_SG = 2;
    constexpr int BN = NSG * ROWS_SG;
    const int K = int(p.k_dim);
    const int N_TOT = VOCAB;
    const int nb = K / 256;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int tgid = int(tgid3.x);
    const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
    const bool live_n = n < VOCAB;
    const int n_safe = min(n, VOCAB - 1);
    const size_t w_off = size_t(n_safe) * size_t(K);

    float acc[BM];
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        const int k_init = lk * 16;
        uint4 w4_cur = *(const device uint4*)(wq + w_off + k_init);
        float ws_cur = ws[size_t(n_safe)];
        for (int b = 0; b < nb; ++b) {
            uint4 w4_nxt = uint4(0);
            float ws_nxt = 0.0f;
            if (b + 1 < nb) {
                const int k_nxt = (b + 1) * 256 + k_init;
                w4_nxt = *(const device uint4*)(wq + w_off + k_nxt);
                ws_nxt = ws[size_t(b + 1) * size_t(N_TOT) + size_t(n_safe)];
            }
            const int k = b * 256 + k_init;
            if constexpr (BM == 1) {
                const device uint4* xu = (const device uint4*)(x_rot + k);
                const uint4 u0 = xu[0];
                const uint4 u1 = xu[1];
                const float4 x0 = float4(as_type<vec<XT, 4>>(u0.xy));
                const float4 x1 = float4(as_type<vec<XT, 4>>(u0.zw));
                const float4 x2 = float4(as_type<vec<XT, 4>>(u1.xy));
                const float4 x3 = float4(as_type<vec<XT, 4>>(u1.zw));
                const char4 c0 = as_type<char4>(w4_cur.x);
                const char4 c1 = as_type<char4>(w4_cur.y);
                const char4 c2 = as_type<char4>(w4_cur.z);
                const char4 c3 = as_type<char4>(w4_cur.w);
                const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
                const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                acc[0] = fma(d, ws_cur, acc[0]);
            } else {
                const char4 c0 = as_type<char4>(w4_cur.x);
                const char4 c1 = as_type<char4>(w4_cur.y);
                const char4 c2 = as_type<char4>(w4_cur.z);
                const char4 c3 = as_type<char4>(w4_cur.w);
                const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
#pragma clang loop unroll(full)
                for (int m = 0; m < BM; ++m) {
                    const device uint4* xu = (const device uint4*)(x_rot + size_t(m) * size_t(K) + k);
                    const uint4 u0 = xu[0];
                    const uint4 u1 = xu[1];
                    const float4 x0 = float4(as_type<vec<XT, 4>>(u0.xy));
                    const float4 x1 = float4(as_type<vec<XT, 4>>(u0.zw));
                    const float4 x2 = float4(as_type<vec<XT, 4>>(u1.xy));
                    const float4 x3 = float4(as_type<vec<XT, 4>>(u1.zw));
                    const float d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                    acc[m] = fma(d, ws_cur, acc[m]);
                }
            }
            w4_cur = w4_nxt;
            ws_cur = ws_nxt;
        }
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
        for (ushort off = 1; off < ushort(LPR); off <<= 1) {
            acc[m] += simd_shuffle_xor(acc[m], off);
        }
    }

    const bool active = (lk == 0) && live_n;

    threadgroup float tg_v[BM * NSG];
    threadgroup int tg_i[BM * NSG];
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
        float bv = -INFINITY;
        int bi = VOCAB;
        if (active) {
            const float cval = float(bfloat(acc[m]));
            if (!isnan(cval) && cval != -INFINITY) {
                bv = cval;
                bi = n;
            }
        }
#pragma clang loop unroll(full)
        for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            tg_v[m * NSG + int(sgi)] = bv;
            tg_i[m * NSG + int(sgi)] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
        const uint m = tid;
        float gmx = tg_v[m * uint(NSG) + 0u];
        int gid = tg_i[m * uint(NSG) + 0u];
#pragma clang loop unroll(full)
        for (uint s = 1u; s < uint(NSG); ++s) {
            const float ov = tg_v[m * uint(NSG) + s];
            const int oi = tg_i[m * uint(NSG) + s];
            if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
        }
        const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
        out_v[at] = gmx;
        out_i[at] = gid;
    }
}

// V=16384 (NUM_TGS=1024), bf16
template [[host_name("v1_step6_hint8_block_argmax_bm1")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 1, 16384, 1024>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_block_argmax_bm4")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 4, 16384, 1024>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_block_argmax_bm8")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 8, 16384, 1024>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_block_argmax_bm16")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 16, 16384, 1024>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
// Served V=248320 (NUM_TGS=15520), f16 (exact served x_rot dtype) AND bf16
template [[host_name("v1_step6_hint8_v248320_f16_bm1")]]
kernel void v1_step6_hint8_block_argmax_bm_t<half, 1, 248320, 15520>(
    const device half*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_f16_bm4")]]
kernel void v1_step6_hint8_block_argmax_bm_t<half, 4, 248320, 15520>(
    const device half*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_f16_bm8")]]
kernel void v1_step6_hint8_block_argmax_bm_t<half, 8, 248320, 15520>(
    const device half*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_f16_bm16")]]
kernel void v1_step6_hint8_block_argmax_bm_t<half, 16, 248320, 15520>(
    const device half*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_bf16_bm1")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 1, 248320, 15520>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_bf16_bm4")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 4, 248320, 15520>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_bf16_bm8")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 8, 248320, 15520>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step6_hint8_v248320_bf16_bm16")]]
kernel void v1_step6_hint8_block_argmax_bm_t<bfloat, 16, 248320, 15520>(
    const device bfloat*, const device int8_t*, const device float*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

template <typename XT>
kernel void v1_step10_q4_g64_block_argmax_t(
    const device XT* x_rot [[buffer(0)]],
    const device uchar* wq_q4 [[buffer(1)]],
    const device half* ws_q4 [[buffer(2)]],
    const device uchar* mask [[buffer(3)]],
    device float* out_v [[buffer(4)]],
    device int* out_i [[buffer(5)]],
    constant V1LmHeadArgmaxParams& p [[buffer(6)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int NSG = 8;
    constexpr int LPR = 8;
    constexpr int ROWS_SG = 4;
    constexpr int BN = NSG * ROWS_SG;
    const int BM = int(p.m_rows);
    const int VOCAB = int(p.vocab);
    const int K = int(p.k_dim);
    const int NUM_TGS = int(p.num_tgs);
    const int nb = K / 256;
    const int ng64 = K / 64;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int tgid = int(tgid3.x);
    const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
    const bool live_n = n < VOCAB;
    const int n_safe = min(n, VOCAB - 1);
    const float softcap = as_type<float>(p.softcap_bits);
    const float inv_softcap = as_type<float>(p.inv_softcap_bits);

    const device uchar* w_row = wq_q4 + size_t(n_safe) * size_t(K / 2);
    const device half* ws_row = ws_q4 + size_t(n_safe) * size_t(ng64);

    const ushort4 q4_mask_h = ushort4(0x6400u);
    const half4 q4_bias_h = half4(1032.0h);

    float acc[16];
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        const int k_init = lk * 32;
        uint4 pw_cur = *(const device uint4*)(w_row + (k_init >> 1));
        float ws_cur = float(ws_row[lk >> 1]);
        for (int b = 0; b < nb; ++b) {
            uint4 pw_nxt = uint4(0);
            float ws_nxt = 0.0f;
            if (b + 1 < nb) {
                const int k_nxt = (b + 1) * 256 + lk * 32;
                pw_nxt = *(const device uint4*)(w_row + (k_nxt >> 1));
                ws_nxt = float(ws_row[(b + 1) * 4 + (lk >> 1)]);
            }
            const uint u0 = pw_cur.x;
            const half4 w0 = as_type<half4>((ushort4(u0, u0 >> 4, u0 >> 8, u0 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w1 = as_type<half4>((ushort4(u0 >> 16, u0 >> 20, u0 >> 24, u0 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u1 = pw_cur.y;
            const half4 w2 = as_type<half4>((ushort4(u1, u1 >> 4, u1 >> 8, u1 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w3 = as_type<half4>((ushort4(u1 >> 16, u1 >> 20, u1 >> 24, u1 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u2 = pw_cur.z;
            const half4 w4 = as_type<half4>((ushort4(u2, u2 >> 4, u2 >> 8, u2 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w5 = as_type<half4>((ushort4(u2 >> 16, u2 >> 20, u2 >> 24, u2 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u3 = pw_cur.w;
            const half4 w6 = as_type<half4>((ushort4(u3, u3 >> 4, u3 >> 8, u3 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w7 = as_type<half4>((ushort4(u3 >> 16, u3 >> 20, u3 >> 24, u3 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const int k = b * 256 + lk * 32;
            for (int m = 0; m < BM; ++m) {
                const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
                half4 ha = w0 * half4(xp[0]);
                ha = fma(w1, half4(xp[1]), ha);
                ha = fma(w2, half4(xp[2]), ha);
                ha = fma(w3, half4(xp[3]), ha);
                ha = fma(w4, half4(xp[4]), ha);
                ha = fma(w5, half4(xp[5]), ha);
                ha = fma(w6, half4(xp[6]), ha);
                ha = fma(w7, half4(xp[7]), ha);
                const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
                acc[m] = fma(d, ws_cur, acc[m]);
            }
            pw_cur = pw_nxt;
            ws_cur = ws_nxt;
        }
    }

    for (int m = 0; m < BM; ++m) {
        for (ushort off = 1; off < ushort(LPR); off <<= 1) {
            acc[m] += simd_shuffle_xor(acc[m], off);
        }
    }

    bool masked = false;
    if (lk == 0 && live_n && p.has_mask != 0u) masked = (mask[n] != 0u);
    const bool active = (lk == 0) && live_n && !masked;

    threadgroup float tg_v[16 * NSG];
    threadgroup int tg_i[16 * NSG];
    for (int m = 0; m < BM; ++m) {
        float bv = -INFINITY;
        int bi = VOCAB;
        if (active) {
            const float raw_v = float(bfloat(acc[m]));
            const float cval = (p.softcap_bits != 0u) ? (softcap * precise::tanh(raw_v * inv_softcap)) : raw_v;
            if (!isnan(cval) && cval != -INFINITY) {
                bv = cval;
                bi = n;
            }
        }
        for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            tg_v[m * NSG + int(sgi)] = bv;
            tg_i[m * NSG + int(sgi)] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
        const uint m = tid;
        float gmx = tg_v[m * uint(NSG) + 0u];
        int gid = tg_i[m * uint(NSG) + 0u];
        for (uint s = 1u; s < uint(NSG); ++s) {
            const float ov = tg_v[m * uint(NSG) + s];
            const int oi = tg_i[m * uint(NSG) + s];
            if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
        }
        const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
        out_v[at] = gmx;
        out_i[at] = gid;
    }
}

struct V1ReducePmassParams {
    uint m_rows;
    uint num_tgs;
    uint shards;
    uint vocab;
};


template [[host_name("v1_step10_q4_g64_block_argmax")]]
kernel void v1_step10_q4_g64_block_argmax_t<bfloat>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

template [[host_name("v1_step10_q4_g64_block_argmax_f16")]]
kernel void v1_step10_q4_g64_block_argmax_t<half>(
    const device half*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

// Verbatim compile-time-specialized timing baseline matching `25b193e:src/w8a8/hint8_decode.metal`
// (`HINT8_STEP == 10`, compile-time `XT, BM, VOCAB, NUM_TGS, HAS_MASK=0, SOFTCAP_BITS=0`, `hint8_decode.zig:1475-1482`).
template <typename XT, int BM, int VOCAB, int NUM_TGS>
kernel void v1_step10_q4_g64_block_argmax_bm_t(
    const device XT* x_rot [[buffer(0)]],
    const device uchar* wq_q4 [[buffer(1)]],
    const device half* ws_q4 [[buffer(2)]],
    const device uchar* mask [[buffer(3)]],
    device float* out_v [[buffer(4)]],
    device int* out_i [[buffer(5)]],
    constant V1LmHeadArgmaxParams& p [[buffer(6)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)mask;
    constexpr int NSG = 8;
    constexpr int LPR = 8;
    constexpr int ROWS_SG = 4;
    constexpr int BN = NSG * ROWS_SG;
    const int K = int(p.k_dim);
    const int nb = K / 256;
    const int ng64 = K / 64;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int tgid = int(tgid3.x);
    const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
    const bool live_n = n < VOCAB;
    const int n_safe = min(n, VOCAB - 1);

    const device uchar* w_row = wq_q4 + size_t(n_safe) * size_t(K / 2);
    const device half* ws_row = ws_q4 + size_t(n_safe) * size_t(ng64);

    const ushort4 q4_mask_h = ushort4(0x6400u);
    const half4 q4_bias_h = half4(1032.0h);

    float acc[BM];
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        const int k_init = lk * 32;
        uint4 pw_cur = *(const device uint4*)(w_row + (k_init >> 1));
        float ws_cur = float(ws_row[lk >> 1]);
        for (int b = 0; b < nb; ++b) {
            uint4 pw_nxt = uint4(0);
            float ws_nxt = 0.0f;
            if (b + 1 < nb) {
                const int k_nxt = (b + 1) * 256 + lk * 32;
                pw_nxt = *(const device uint4*)(w_row + (k_nxt >> 1));
                ws_nxt = float(ws_row[(b + 1) * 4 + (lk >> 1)]);
            }
            const uint u0 = pw_cur.x;
            const half4 w0 = as_type<half4>((ushort4(u0, u0 >> 4, u0 >> 8, u0 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w1 = as_type<half4>((ushort4(u0 >> 16, u0 >> 20, u0 >> 24, u0 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u1 = pw_cur.y;
            const half4 w2 = as_type<half4>((ushort4(u1, u1 >> 4, u1 >> 8, u1 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w3 = as_type<half4>((ushort4(u1 >> 16, u1 >> 20, u1 >> 24, u1 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u2 = pw_cur.z;
            const half4 w4 = as_type<half4>((ushort4(u2, u2 >> 4, u2 >> 8, u2 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w5 = as_type<half4>((ushort4(u2 >> 16, u2 >> 20, u2 >> 24, u2 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const uint u3 = pw_cur.w;
            const half4 w6 = as_type<half4>((ushort4(u3, u3 >> 4, u3 >> 8, u3 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const half4 w7 = as_type<half4>((ushort4(u3 >> 16, u3 >> 20, u3 >> 24, u3 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
            const int k = b * 256 + lk * 32;
#pragma clang loop unroll(full)
            for (int m = 0; m < BM; ++m) {
                const device vec<XT, 4>* xp = (const device vec<XT, 4>*)(x_rot + size_t(m) * size_t(K) + k);
                half4 ha = w0 * half4(xp[0]);
                ha = fma(w1, half4(xp[1]), ha);
                ha = fma(w2, half4(xp[2]), ha);
                ha = fma(w3, half4(xp[3]), ha);
                ha = fma(w4, half4(xp[4]), ha);
                ha = fma(w5, half4(xp[5]), ha);
                ha = fma(w6, half4(xp[6]), ha);
                ha = fma(w7, half4(xp[7]), ha);
                const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
                acc[m] = fma(d, ws_cur, acc[m]);
            }
            pw_cur = pw_nxt;
            ws_cur = ws_nxt;
        }
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
        for (ushort off = 1; off < ushort(LPR); off <<= 1) {
            acc[m] += simd_shuffle_xor(acc[m], off);
        }
    }

    const bool active = (lk == 0) && live_n;

    threadgroup float tg_v[BM * NSG];
    threadgroup int tg_i[BM * NSG];
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
        float bv = -INFINITY;
        int bi = VOCAB;
        if (active) {
            const float cval = float(bfloat(acc[m]));
            if (!isnan(cval) && cval != -INFINITY) {
                bv = cval;
                bi = n;
            }
        }
#pragma clang loop unroll(full)
        for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            tg_v[m * NSG + int(sgi)] = bv;
            tg_i[m * NSG + int(sgi)] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
        const uint m = tid;
        float gmx = tg_v[m * uint(NSG) + 0u];
        int gid = tg_i[m * uint(NSG) + 0u];
#pragma clang loop unroll(full)
        for (uint s = 1u; s < uint(NSG); ++s) {
            const float ov = tg_v[m * uint(NSG) + s];
            const int oi = tg_i[m * uint(NSG) + s];
            if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
        }
        const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
        out_v[at] = gmx;
        out_i[at] = gid;
    }
}

// V=16384 (NUM_TGS=512), bf16
template [[host_name("v1_step10_q4_g64_block_argmax_bm1")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 1, 16384, 512>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_block_argmax_bm4")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 4, 16384, 512>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_block_argmax_bm8")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 8, 16384, 512>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_block_argmax_bm16")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 16, 16384, 512>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
// Served V=248320 (NUM_TGS=7760), f16 (exact served x_rot dtype) AND bf16
template [[host_name("v1_step10_q4_g64_v248320_f16_bm1")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<half, 1, 248320, 7760>(
    const device half*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_f16_bm4")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<half, 4, 248320, 7760>(
    const device half*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_f16_bm8")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<half, 8, 248320, 7760>(
    const device half*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_f16_bm16")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<half, 16, 248320, 7760>(
    const device half*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_bf16_bm1")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 1, 248320, 7760>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_bf16_bm4")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 4, 248320, 7760>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_bf16_bm8")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 8, 248320, 7760>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);
template [[host_name("v1_step10_q4_g64_v248320_bf16_bm16")]]
kernel void v1_step10_q4_g64_block_argmax_bm_t<bfloat, 16, 248320, 7760>(
    const device bfloat*, const device uchar*, const device half*, const device uchar*,
    device float*, device int*, constant V1LmHeadArgmaxParams&, uint3, uint, uint, uint);

kernel void v1_step7_reduce_pmass(
    const device float* out_v [[buffer(0)]],
    const device int* out_i [[buffer(1)]],
    device float* pmass [[buffer(2)]],
    constant V1ReducePmassParams& p [[buffer(3)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid3.y;
    const uint shard = tgid3.x;
    const uint chunk = (p.num_tgs + p.shards - 1u) / p.shards;
    const uint lo = shard * chunk;
    const uint hi = min(p.num_tgs, lo + chunk);
    const size_t row_off = size_t(m) * size_t(p.num_tgs);

    float bv = -INFINITY;
    int bi = int(p.vocab);
    for (uint col = lo + tid; col < hi; col += 256u) {
        const float v = out_v[row_off + col];
        const int id = out_i[row_off + col];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }

    for (ushort off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    threadgroup float tg_mx[8];
    threadgroup int tg_id[8];
    if (lane == 0u) {
        tg_mx[sg] = bv;
        tg_id[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gmx = tg_mx[0];
        int gid = tg_id[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                gmx = tg_mx[s];
                gid = tg_id[s];
            }
        }
        const size_t at = (size_t(m) * size_t(p.shards) + size_t(shard)) * 4u;
        pmass[at + 0u] = gmx;
        pmass[at + 1u] = 0.0f;
        pmass[at + 2u] = 0.0f;
        pmass[at + 3u] = as_type<float>(gid);
    }
}

// Verbatim compile-time-specialized STEP=7 reduce (`25b193e:src/w8a8/hint8_decode.zig:1225-1227`),
// served config `NUM_TGS=15520, SHARDS=1, VOCAB=248320`.
template <int NUM_TGS, int SHARDS, int VOCAB>
kernel void v1_step7_reduce_pmass_ct(
    const device float* out_v [[buffer(0)]],
    const device int* out_i [[buffer(1)]],
    device float* pmass [[buffer(2)]],
    constant V1ReducePmassParams& p [[buffer(3)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)p;
    const uint m = tgid3.y;
    const uint shard = tgid3.x;
    constexpr uint chunk = (uint(NUM_TGS) + uint(SHARDS) - 1u) / uint(SHARDS);
    const uint lo = shard * chunk;
    const uint hi = min(uint(NUM_TGS), lo + chunk);
    const size_t row_off = size_t(m) * size_t(NUM_TGS);

    float bv = -INFINITY;
    int bi = VOCAB;
    for (uint col = lo + tid; col < hi; col += 256u) {
        const float v = out_v[row_off + col];
        const int id = out_i[row_off + col];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }

#pragma clang loop unroll(full)
    for (ushort off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    threadgroup float tg_mx[8];
    threadgroup int tg_id[8];
    if (lane == 0u) {
        tg_mx[sg] = bv;
        tg_id[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gmx = tg_mx[0];
        int gid = tg_id[0];
#pragma clang loop unroll(full)
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                gmx = tg_mx[s];
                gid = tg_id[s];
            }
        }
        const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
        pmass[at + 0u] = gmx;
        pmass[at + 1u] = 0.0f;
        pmass[at + 2u] = 0.0f;
        pmass[at + 3u] = as_type<float>(gid);
    }
}

template [[host_name("v1_step7_reduce_pmass_v248320_s1")]]
kernel void v1_step7_reduce_pmass_ct<15520, 1, 248320>(
    const device float*, const device int*, device float*, constant V1ReducePmassParams&, uint3, uint, uint, uint);
