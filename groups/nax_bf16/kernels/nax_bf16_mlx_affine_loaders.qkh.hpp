// SPDX-License-Identifier: Apache-2.0
// Single-owner parameterized MLX affine quantized weight unpacker
// (`BITS in {4, 6, 8}`, `GROUP_SIZE in {32, 64, 128}`) for `turbonax_nax_bf16`.
//
// Packing contract (matches Apple MLX `quantized.h` `affine_dequantize` bit-for-bit):
//   - w_q:      [V, K * BITS / 32] uint32 packed LSB-first along K
//               (Q6 packs 4 values into 3 consecutive bytes / 16 values into 3 uint32 words)
//   - w_scales: [V, K / GROUP_SIZE] bfloat16 per-group scale
//   - w_biases: [V, K / GROUP_SIZE] bfloat16 per-group bias
//   - dequant:  embed = scale * d + bias (`affine_dequantize` expression in bfloat)
//
// Used by `MlxAffineEmbedGatherCore` (`dequant_embed_pack`).

#ifndef QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
#define QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP

namespace qs_mlx_affine_detail {

template <qs_u32 BITS, qs_u32 GROUP_SIZE>
struct MlxAffineLoaderImpl {
    QS_STATIC_CONSTEXPR qs_u32 bits = BITS;
    QS_STATIC_CONSTEXPR qs_u32 group_size = GROUP_SIZE;
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = (BITS == 6u) ? 4u : (32u / BITS);
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = (BITS == 6u) ? 3u : 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_scales[0];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Row-Selective Embedding Gather Unpacker (matches MLX `affine_dequantize` bit-for-bit).
    // Unpacks `pack_factor_32` elements (`Q8 -> 4` via `uint32_t`, `Q6 -> 4` via 3 bytes,
    // `Q4 -> 8` via `uint32_t`) using MLX's exact `bfloat` `affine_dequantize` expression.
    static QS_DEVICE QS_FORCEINLINE void dequant_embed_pack(
        const device uint8_t* w_byte,
        bfloat scale,
        bfloat bias,
        device bfloat* out
    ) {
        if constexpr (BITS == 6u) {
            const uint8_t b0 = w_byte[0];
            const uint8_t b1 = w_byte[1];
            const uint8_t b2 = w_byte[2];
            out[0] = (b0 & 0x3fu) * scale + bias;
            out[1] = (((b0 >> 6) & 0x03u) + ((b1 & 0x0fu) << 2)) * scale + bias;
            out[2] = (((b1 >> 4) & 0x0fu) + ((b2 & 0x03u) << 4)) * scale + bias;
            out[3] = ((b2 >> 2) & 0x3fu) * scale + bias;
        } else if constexpr (BITS == 4u) {
            const uint32_t word = *reinterpret_cast<const device uint32_t*>(w_byte);
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < 8u; ++i) {
                const uint8_t q = static_cast<uint8_t>((word >> (i * 4u)) & 0x0fu);
                out[i] = scale * q + bias;
            }
        } else if constexpr (BITS == 8u) {
            const uchar4 d = as_type<uchar4>(*reinterpret_cast<const device uint32_t*>(w_byte));
            out[0] = scale * d.x + bias;
            out[1] = scale * d.y + bias;
            out[2] = scale * d.z + bias;
            out[3] = scale * d.w + bias;
        }
    }
#endif
};

} // namespace qs_mlx_affine_detail

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_MLX_AFFINE_EMBED_METAL4_METHODS(ImplT)                                                      \
    static QS_DEVICE QS_FORCEINLINE void dequant_embed_pack(                                           \
        const device uint8_t* w_byte,                                                                  \
        bfloat scale,                                                                                  \
        bfloat bias,                                                                                   \
        device bfloat* out                                                                             \
    ) {                                                                                                \
        ImplT::dequant_embed_pack(w_byte, scale, bias, out);                                           \
    }
#else
#define QS_MLX_AFFINE_EMBED_METAL4_METHODS(ImplT)
#endif

#define QS_MLX_AFFINE_LOADER_BODY(BITS_VAL, GS_VAL)                                                    \
    typedef ::qs_mlx_affine_detail::MlxAffineLoaderImpl<BITS_VAL, GS_VAL> Impl;                        \
    QS_STATIC_CONSTEXPR qs_u32 bits = Impl::bits;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 group_size = Impl::group_size;                                          \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = Impl::pack_factor_32;                                  \
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = Impl::bytes_per_pack_32;                            \
    template <typename CtxT>                                                                           \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                            \
        return Impl::apply(ctx);                                                                       \
    }                                                                                                  \
    QS_MLX_AFFINE_EMBED_METAL4_METHODS(Impl)

namespace qs_hooks {

// Parameterized MLX affine weight loader family: bits in {4, 6, 8} x group_size in {32, 64, 128}.
struct MlxAffineQ4G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(4u, 32u)  };
struct MlxAffineQ4G64WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(4u, 64u)  };
struct MlxAffineQ4G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(4u, 128u) };
struct MlxAffineQ6G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(6u, 32u)  };
struct MlxAffineQ6G64WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(6u, 64u)  };
struct MlxAffineQ6G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(6u, 128u) };
struct MlxAffineQ8G32WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(8u, 32u)  };
struct MlxAffineQ8G64WeightLoader  { QS_MLX_AFFINE_LOADER_BODY(8u, 64u)  };
struct MlxAffineQ8G128WeightLoader { QS_MLX_AFFINE_LOADER_BODY(8u, 128u) };

} // namespace qs_hooks

#undef QS_MLX_AFFINE_EMBED_METAL4_METHODS
#undef QS_MLX_AFFINE_LOADER_BODY

#endif // QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
