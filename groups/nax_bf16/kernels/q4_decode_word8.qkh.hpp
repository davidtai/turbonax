// SPDX-License-Identifier: Apache-2.0
// Single-owner affine Q4 packed uint32 -> 2 x 4-element nibble-decode primitive shared by
// `Q4G64RowInvariantGemvCore` (`nax_bf16`, `OutVecT = metal::float4`) and
// `Hint8Q4G64AffineGemvCore` (`nax_int8`, `OutVecT = half4`).

#ifndef QS_Q4_DECODE_WORD8_QKH_HPP
#define QS_Q4_DECODE_WORD8_QKH_HPP

#if defined(__METAL_VERSION__)
template <typename OutVecT>
struct qs_q4_word8_pair {
    OutVecT lo;
    OutVecT hi;
};

template <typename OutVecT>
static QS_DEVICE QS_FORCEINLINE qs_q4_word8_pair<OutVecT> qs_q4_decode_word8(
    uint uv,
    ushort4 q4_mask_h,
    half4 q4_bias_h
) {
    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
    return {
        OutVecT(as_type<half4>(nl | q4_mask_h) - q4_bias_h),
        OutVecT(as_type<half4>(nh | q4_mask_h) - q4_bias_h)
    };
}
#endif

#endif // QS_Q4_DECODE_WORD8_QKH_HPP
