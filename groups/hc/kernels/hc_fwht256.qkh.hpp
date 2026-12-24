// SPDX-License-Identifier: Apache-2.0
// Single-owner scaled 256-point FWHT over 8 floats per lane x 32 lanes, shared by the prefill
// Hyper-Connection cores. Same loop shape and operation order as v1's `TNX_FWHT256`
// (`src/qwen4/hc.metal`): three in-register butterfly stages, five `simd_shuffle_xor` stages, then
// the 1/16 scale.

#ifndef TNX_HC_FWHT256_QKH_HPP
#define TNX_HC_FWHT256_QKH_HPP

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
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
#endif

} // namespace qs_hooks

#endif // TNX_HC_FWHT256_QKH_HPP
