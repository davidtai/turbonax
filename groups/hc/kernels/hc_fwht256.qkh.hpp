// SPDX-License-Identifier: Apache-2.0
// Single-owner scaled 256-point FWHT over 8 floats per lane x 32 lanes, shared by the prefill
// Hyper-Connection cores. Same loop shape and operation order as v1's `TNX_FWHT256`
// (`src/qwen4/hc.metal`): three in-register butterfly stages, five `simd_shuffle_xor` stages, then
// the 1/16 scale.

#ifndef TNX_HC_FWHT256_QKH_HPP
#define TNX_HC_FWHT256_QKH_HPP

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Array-based FWHT256 kept for L211 (`hc_l2_u2v_bm1`) and L133 (`hc_prefill_write_down_split_inj_f16`),
// where scalarizing regressed M5 Ultra latency (tracked in davidtai/turbonax#187).
static QS_DEVICE QS_FORCEINLINE void tnx_hc_fwht256_scaled(thread float (&v)[8], uint lane) {
    #pragma clang loop unroll(full)
    for (int bit = 1; bit < 256; bit <<= 1) {
        if (bit < 8) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                if ((r & bit) == 0) {
                    const float p = v[r];
                    const float q = v[r + bit];
                    v[r] = p + q;
                    v[r + bit] = p - q;
                }
            }
        } else {
            const ushort lb = ushort(bit / 8);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const float o = metal::simd_shuffle_xor(v[r], lb);
                v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
            }
        }
    }
    const float inv_s256 = as_type<float>(0x3D800000u);
    #pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) v[r] *= inv_s256;
}

static QS_DEVICE QS_FORCEINLINE void tnx_hc_fwht256_bfly(thread float& a, thread float& b) {
    const float p = a;
    const float q = b;
    a = p + q;
    b = p - q;
}

template <ushort LB>
static QS_DEVICE QS_FORCEINLINE void tnx_hc_fwht256_shuf_stage(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3,
    thread float& v4, thread float& v5, thread float& v6, thread float& v7,
    uint lane
) {
    const bool neg = (lane & uint(LB)) != 0u;
    const float o0 = metal::simd_shuffle_xor(v0, LB); v0 = neg ? (o0 - v0) : (v0 + o0);
    const float o1 = metal::simd_shuffle_xor(v1, LB); v1 = neg ? (o1 - v1) : (v1 + o1);
    const float o2 = metal::simd_shuffle_xor(v2, LB); v2 = neg ? (o2 - v2) : (v2 + o2);
    const float o3 = metal::simd_shuffle_xor(v3, LB); v3 = neg ? (o3 - v3) : (v3 + o3);
    const float o4 = metal::simd_shuffle_xor(v4, LB); v4 = neg ? (o4 - v4) : (v4 + o4);
    const float o5 = metal::simd_shuffle_xor(v5, LB); v5 = neg ? (o5 - v5) : (v5 + o5);
    const float o6 = metal::simd_shuffle_xor(v6, LB); v6 = neg ? (o6 - v6) : (v6 + o6);
    const float o7 = metal::simd_shuffle_xor(v7, LB); v7 = neg ? (o7 - v7) : (v7 + o7);
}

static QS_DEVICE QS_FORCEINLINE void tnx_hc_fwht256_scaled(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3,
    thread float& v4, thread float& v5, thread float& v6, thread float& v7,
    uint lane
) {
    // 3 explicit in-register butterfly stages (bit = 1, 2, 4).
    tnx_hc_fwht256_bfly(v0, v1); tnx_hc_fwht256_bfly(v2, v3);
    tnx_hc_fwht256_bfly(v4, v5); tnx_hc_fwht256_bfly(v6, v7);

    tnx_hc_fwht256_bfly(v0, v2); tnx_hc_fwht256_bfly(v1, v3);
    tnx_hc_fwht256_bfly(v4, v6); tnx_hc_fwht256_bfly(v5, v7);

    tnx_hc_fwht256_bfly(v0, v4); tnx_hc_fwht256_bfly(v1, v5);
    tnx_hc_fwht256_bfly(v2, v6); tnx_hc_fwht256_bfly(v3, v7);

    // 5 explicit simd_shuffle_xor stages (lb = 1, 2, 4, 8, 16).
    tnx_hc_fwht256_shuf_stage<1>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    tnx_hc_fwht256_shuf_stage<2>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    tnx_hc_fwht256_shuf_stage<4>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    tnx_hc_fwht256_shuf_stage<8>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    tnx_hc_fwht256_shuf_stage<16>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
}
#endif

} // namespace qs_hooks

#endif // TNX_HC_FWHT256_QKH_HPP
