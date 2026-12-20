// SPDX-License-Identifier: Apache-2.0
// Swappable 2D 128x128 block-scale OCP FP8 E4M3FN weight loader for quickgroup-nax-bf16.
// Layout:
//   - w_fp8:    row-major [N, K] (or [E, N, K] for MoE) u8 FP8 E4M3FN weights
//   - w_scales: row-major [ceil(N/128), ceil(K/128)] (or [E, ceil(N/128), ceil(K/128)]) f32 block scales
//   - dequant:  w_bf16 = bfloat(fp8_e4m3_to_f32(w_fp8[e, n, k]) * w_scales[e, n / 128, k / 128])
// Plugs cleanly into NaxBf16MatmulCore, NaxBf16NarrowDecodeCore, and NaxBf16MoeCore with zero core edits.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

QS_FUNC QS_FORCEINLINE float qs_fp8_b128_e4m3_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const qs_u32 mag_bits = qs_f32_to_bits((float)mant * 0.001953125f);
        return qs_bits_to_f32(sign | mag_bits);
    }
    return qs_bits_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

namespace qs_hooks {

/// Swappable 2D 128x128 block-scale FP8 E4M3FN weight loader (`.weight` slot, `in_arity = 0`, `fp8_e4m3 -> bf16`).
struct Fp8Block128Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;
    QS_STATIC_CONSTEXPR qs_u32 block_n = 128u;
    QS_STATIC_CONSTEXPR qs_u32 block_k = 128u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const float v = qs_fp8_b128_e4m3_to_f32(ctx.qs__op_w_fp8[ctx.col_idx]) * ctx.qs__op_w_scales[ctx.group_idx];
        return qs_f32_to_bf16_rne(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        int row;
        int col_base;
        size_t row_off;
        size_t scale_row_off;
        bool valid;
        bool w_al16;
    };

    struct Reg {
        uint4 w4;
        float block_scale;
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BK == 32u, "Fp8Block128Bf16Loader requires BK == 32");
        QS_STATIC_ASSERT(NT == BN * 2u, "Fp8Block128Bf16Loader requires NT == 2 * BN");
        (void)BM;
        State s;
        s.row = tid >> 1;
        s.col_base = (tid & 1) << 4;
        const int global_n = n0 + s.row;
        s.valid = (global_n < N);
        s.w_al16 = ((reinterpret_cast<qs_u64>(b.qs__op_w_fp8) & 15ull) == 0ull);
        s.row_off = s.valid ? ((size_t)global_n * (size_t)K + (size_t)s.col_base) : 0u;

        // Derive per-expert N and expert index cleanly for both dense (N == expert_n) and MoE (N == (e + 1) * expert_n).
        const int expert_n = (int)p.qs__op_n_dim;
        const int expert_idx = (expert_n > 0 && N > expert_n) ? (n0 / expert_n) : 0;
        const int local_n = (n0 - expert_idx * expert_n) + s.row;
        const size_t nb_n = (size_t)((expert_n + 127) >> 7);
        const size_t nb_k = (size_t)((K + 127) >> 7);
        const size_t scale_row = (size_t)expert_idx * nb_n + (size_t)(local_n >> 7);
        s.scale_row_off = s.valid ? (scale_row * nb_k) : 0u;
        return s;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Reg fetch(
        const thread State& s,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        (void)BM;
        (void)BN;
        (void)NT;
        Reg r;
        if (s.valid) {
            const device qs_u8* src = b.qs__op_w_fp8 + s.row_off + (size_t)step * (size_t)BK;
            r.block_scale = b.qs__op_w_scales[s.scale_row_off + (size_t)(step >> 2)];
            if (s.w_al16) {
                r.w4 = *reinterpret_cast<const device uint4*>(src);
            } else {
                const qs_u32 w0 = (qs_u32)src[0] | ((qs_u32)src[1] << 8u) | ((qs_u32)src[2] << 16u) | ((qs_u32)src[3] << 24u);
                const qs_u32 w1 = (qs_u32)src[4] | ((qs_u32)src[5] << 8u) | ((qs_u32)src[6] << 16u) | ((qs_u32)src[7] << 24u);
                const qs_u32 w2 = (qs_u32)src[8] | ((qs_u32)src[9] << 8u) | ((qs_u32)src[10] << 16u) | ((qs_u32)src[11] << 24u);
                const qs_u32 w3 = (qs_u32)src[12] | ((qs_u32)src[13] << 8u) | ((qs_u32)src[14] << 16u) | ((qs_u32)src[15] << 24u);
                r.w4 = uint4(w0, w1, w2, w3);
            }
        } else {
            r.block_scale = 0.0f;
            r.w4 = uint4(0u);
        }
        return r;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& s,
        const thread Reg& r,
        threadgroup bfloat* smB
    ) {
        QS_STATIC_ASSERT((SMB_STRIDE & 7u) == 0u, "Fp8Block128Bf16Loader requires SMB_STRIDE multiple of 8 bfloats");
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(
            smB + (size_t)s.row * (size_t)SMB_STRIDE + (size_t)s.col_base
        );
        if (s.valid) {
            const float sc = r.block_scale;
            const uchar4 c0 = as_type<uchar4>(r.w4.x);
            const uchar4 c1 = as_type<uchar4>(r.w4.y);
            const uchar4 c2 = as_type<uchar4>(r.w4.z);
            const uchar4 c3 = as_type<uchar4>(r.w4.w);
            const vec<bfloat, 4> b0(
                bfloat(qs_fp8_b128_e4m3_to_f32(c0.x) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c0.y) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c0.z) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c0.w) * sc)
            );
            const vec<bfloat, 4> b1(
                bfloat(qs_fp8_b128_e4m3_to_f32(c1.x) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c1.y) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c1.z) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c1.w) * sc)
            );
            const vec<bfloat, 4> b2(
                bfloat(qs_fp8_b128_e4m3_to_f32(c2.x) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c2.y) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c2.z) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c2.w) * sc)
            );
            const vec<bfloat, 4> b3(
                bfloat(qs_fp8_b128_e4m3_to_f32(c3.x) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c3.y) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c3.z) * sc),
                bfloat(qs_fp8_b128_e4m3_to_f32(c3.w) * sc)
            );
            dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        } else {
            dst_u4[0] = uint4(0u);
            dst_u4[1] = uint4(0u);
        }
    }
#endif
};

} // namespace qs_hooks
