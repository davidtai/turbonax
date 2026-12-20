// SPDX-License-Identifier: Apache-2.0
// Swappable MLX affine quantized weight loaders (Q4_G64, Q8_G64, Q2_G64) for NaxBf16MatmulCore.
// Matches the MLX affine packing contract:
//   - w_q:      [N, K / (32 / bits)] uint32 packed LSB-first along K
//   - w_scales: [N, K / 64] bfloat16 per-group scale (group_size = 64)
//   - w_biases: [N, K / 64] bfloat16 per-group bias  (group_size = 64)
//   - dequant:  w_bf16 = bfloat(fma(float(q), float(scale), float(bias)))
// Stages dequantized BF16 tiles into double-buffered padded threadgroup SRAM (stride = BK + 8).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

namespace qs_mlx_affine_detail {

template <qs_u32 BITS>
struct MlxAffineG64LoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 64u;
    QS_STATIC_CONSTEXPR qs_u32 bits = BITS;
    QS_STATIC_CONSTEXPR qs_u32 group_size = 64u;
    QS_STATIC_CONSTEXPR qs_u32 pack_factor = 32u / BITS;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 mask = (1u << BITS) - 1u;
        const qs_u32 word = ctx.qs__op_w_q[ctx.k_idx / pack_factor];
        const qs_u32 q = (word >> ((ctx.k_idx % pack_factor) * BITS)) & mask;
        const float ws = qs_bf16_to_f32(ctx.qs__op_w_scales[ctx.group_idx]);
        const float wb = qs_bf16_to_f32(ctx.qs__op_w_biases[ctx.group_idx]);
        return qs_f32_to_bf16_rne((float)q * ws + wb);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        qs_u32 row_b;
        qs_u32 k_off;
        int K;
        int ng64;
        bool valid_n;
        bool w_al16;
        const device qs_u32* w_row;
        const device bfloat* s_row;
        const device bfloat* b_row;
    };

    template <qs_u32 WPT>
    struct RegTile {
        qs_u32 words[WPT];
        float ws;
        float wb;
        bool valid;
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
        QS_STATIC_ASSERT(BITS == 2u || BITS == 4u || BITS == 8u, "MLX affine G64 loader supports 2, 4, or 8 bits");
        QS_STATIC_ASSERT((BN * BK) % NT == 0u, "BN * BK must be divisible by NT");
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        QS_STATIC_ASSERT(ELEMS_PER_THREAD >= 16u && (ELEMS_PER_THREAD % 16u) == 0u, "ELEMS_PER_THREAD must be a multiple of 16");
        QS_STATIC_ASSERT((BK % ELEMS_PER_THREAD) == 0u, "BK must be divisible by ELEMS_PER_THREAD");
        QS_STATIC_ASSERT(ELEMS_PER_THREAD <= group_size, "Per-thread weight slice must lie within a single group of 64");
        constexpr qs_u32 THREADS_PER_ROW = BK / ELEMS_PER_THREAD;

        const qs_u32 row_b = (qs_u32)tid / THREADS_PER_ROW;
        const qs_u32 col_chunk = (qs_u32)tid % THREADS_PER_ROW;
        const qs_u32 k_off = col_chunk * ELEMS_PER_THREAD;
        const int gn = n0 + (int)row_b;
        const bool valid_n = (gn < N);
        const int ng64 = K >> 6;
        const int k_words = K / (int)pack_factor;
        const int safe_gn = valid_n ? gn : 0;

        State st;
        st.row_b = row_b;
        st.k_off = k_off;
        st.K = K;
        st.ng64 = ng64;
        st.valid_n = valid_n;
        st.w_al16 = ((reinterpret_cast<qs_u64>(b.qs__op_w_q) & 15ull) == 0ull);
        st.w_row = b.qs__op_w_q + (size_t)safe_gn * (size_t)k_words + (size_t)(k_off / pack_factor);
        st.s_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) + (size_t)safe_gn * (size_t)ng64;
        st.b_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) + (size_t)safe_gn * (size_t)ng64;
        (void)p;
        (void)BM;
        return st;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RegTile<((BN * BK) / NT) / pack_factor> fetch(
        const thread State& st,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 WORDS_PER_THREAD = ELEMS_PER_THREAD / pack_factor;
        RegTile<WORDS_PER_THREAD> reg;

        const int k_base = step * (int)BK + (int)st.k_off;
        const int g = k_base >> 6;
        const bool valid = st.valid_n && (k_base + (int)ELEMS_PER_THREAD <= st.K) && (g < st.ng64);
        reg.valid = valid;

        if (valid) {
            reg.ws = float(st.s_row[g]);
            reg.wb = float(st.b_row[g]);
            const device qs_u32* wp = st.w_row + (size_t)((step * (int)BK) / (int)pack_factor);
            if constexpr (WORDS_PER_THREAD == 4u && (BK % 32u) == 0u) {
                const uint4 w4 = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
                reg.words[0] = w4.x;
                reg.words[1] = w4.y;
                reg.words[2] = w4.z;
                reg.words[3] = w4.w;
            } else if constexpr (WORDS_PER_THREAD == 8u && (BK % 16u) == 0u) {
                const uint4 w4a = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
                const uint4 w4b = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp + 4u))
                    : uint4(wp[4], wp[5], wp[6], wp[7]);
                reg.words[0] = w4a.x;
                reg.words[1] = w4a.y;
                reg.words[2] = w4a.z;
                reg.words[3] = w4a.w;
                reg.words[4] = w4b.x;
                reg.words[5] = w4b.y;
                reg.words[6] = w4b.z;
                reg.words[7] = w4b.w;
            } else if constexpr (WORDS_PER_THREAD == 2u && (BK % 32u) == 0u) {
                const uint2 w2 = st.w_al16
                    ? (*reinterpret_cast<const device uint2*>(wp))
                    : uint2(wp[0], wp[1]);
                reg.words[0] = w2.x;
                reg.words[1] = w2.y;
            } else {
                #pragma clang loop unroll(full)
                for (qs_u32 i = 0u; i < WORDS_PER_THREAD; ++i) {
                    reg.words[i] = wp[i];
                }
            }
        } else {
            reg.ws = 0.0f;
            reg.wb = 0.0f;
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < WORDS_PER_THREAD; ++i) {
                reg.words[i] = 0u;
            }
        }
        (void)b;
        (void)BM;
        return reg;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& st,
        const thread RegTile<((BN * BK) / NT) / pack_factor>& reg,
        threadgroup bfloat* dst
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 WORDS_PER_THREAD = ELEMS_PER_THREAD / pack_factor;
        constexpr qs_u32 U4_STORES = ELEMS_PER_THREAD / 8u;
        QS_STATIC_ASSERT((SMB_STRIDE & 7u) == 0u, "SMB_STRIDE must be a multiple of 8 bfloat elements (16 bytes)");

        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(
            dst + (size_t)st.row_b * (size_t)SMB_STRIDE + (size_t)st.k_off
        );
        if (reg.valid) {
            const float ws = reg.ws;
            const float wb = reg.wb;
            const ushort4 q_mask = ushort4(0x6400u);
            const half4 q_bias = half4(1024.0h);
            if constexpr (BITS == 4u) {
                #pragma clang loop unroll(full)
                for (qs_u32 wi = 0u; wi < WORDS_PER_THREAD; ++wi) {
                    const uint uv = reg.words[wi];
                    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                    const float4 q0 = float4(as_type<half4>(nl | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(nh | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else if constexpr (BITS == 8u) {
                #pragma clang loop unroll(full)
                for (qs_u32 si = 0u; si < U4_STORES; ++si) {
                    const uchar4 c0 = as_type<uchar4>(reg.words[2u * si]);
                    const uchar4 c1 = as_type<uchar4>(reg.words[2u * si + 1u]);
                    const float4 q0 = float4(as_type<half4>(ushort4(c0) | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(ushort4(c1) | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    dst_u4[si] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else if constexpr (BITS == 2u) {
                #pragma clang loop unroll(full)
                for (qs_u32 wi = 0u; wi < WORDS_PER_THREAD; ++wi) {
                    const uint uv = reg.words[wi];
                    const ushort4 n0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(0x3u);
                    const ushort4 n1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(0x3u);
                    const ushort4 n2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(0x3u);
                    const ushort4 n3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(0x3u);
                    const float4 q0 = float4(as_type<half4>(n0 | q_mask) - q_bias);
                    const float4 q1 = float4(as_type<half4>(n1 | q_mask) - q_bias);
                    const float4 q2 = float4(as_type<half4>(n2 | q_mask) - q_bias);
                    const float4 q3 = float4(as_type<half4>(n3 | q_mask) - q_bias);
                    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
                    const vec<bfloat, 4> b2 = vec<bfloat, 4>(metal::fma(q2, ws, wb));
                    const vec<bfloat, 4> b3 = vec<bfloat, 4>(metal::fma(q3, ws, wb));
                    dst_u4[2u * wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                    dst_u4[2u * wi + 1u] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (qs_u32 si = 0u; si < U4_STORES; ++si) {
                dst_u4[si] = uint4(0u);
            }
        }
        (void)BM;
    }
#endif
};

} // namespace qs_mlx_affine_detail

#define QS_MLX_AFFINE_G64_BODY(BITS_VAL)                                                               \
    typedef ::qs_mlx_affine_detail::MlxAffineG64LoaderImpl<BITS_VAL> Impl;                             \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;                                \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;                                \
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = Impl::k_quantum;                                            \
    QS_STATIC_CONSTEXPR qs_u32 bits = Impl::bits;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 group_size = Impl::group_size;                                          \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor = Impl::pack_factor;                                        \
    static constexpr qs_u32 tgp_stride(qs_u32 bk) {                                                    \
        return Impl::tgp_stride(bk);                                                                   \
    }                                                                                                  \
    template <typename CtxT>                                                                           \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {                            \
        return Impl::apply(ctx);                                                                       \
    }                                                                                                  \
    QS_MLX_AFFINE_METAL4_METHODS(Impl)

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_MLX_AFFINE_METAL4_METHODS(ImplT)                                                            \
    typedef typename ImplT::State State;                                                               \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>         \
    static QS_DEVICE QS_FORCEINLINE State init(                                                        \
        QS_CONST_REF(Bindings) b,                                                                      \
        QS_PARAM_REF(Params) p,                                                                        \
        int n0,                                                                                        \
        int N,                                                                                         \
        int K,                                                                                         \
        int tid                                                                                        \
    ) {                                                                                                \
        return ImplT::template init<BM, BN, BK, NT>(b, p, n0, N, K, tid);                              \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>                           \
    static QS_DEVICE QS_FORCEINLINE                                                                    \
    typename ImplT::template RegTile<((BN * BK) / NT) / ImplT::pack_factor> fetch(                     \
        const thread State& st,                                                                        \
        QS_CONST_REF(Bindings) b,                                                                      \
        int step                                                                                       \
    ) {                                                                                                \
        return ImplT::template fetch<BM, BN, BK, NT>(st, b, step);                                     \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>                           \
    static QS_DEVICE QS_FORCEINLINE void store_tgp(                                                    \
        const thread State& st,                                                                        \
        const thread typename ImplT::template RegTile<((BN * BK) / NT) / ImplT::pack_factor>& reg,     \
        threadgroup bfloat* dst                                                                        \
    ) {                                                                                                \
        ImplT::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(st, reg, dst);                           \
    }
#else
#define QS_MLX_AFFINE_METAL4_METHODS(ImplT)
#endif

namespace qs_hooks {

/// MLX affine Q4_G64 weight tile source loader (4-bit packed u32, 8 weights/u32, group size 64).
struct MlxAffineQ4G64WeightLoader {
    QS_MLX_AFFINE_G64_BODY(4u)
};

/// MLX affine Q8_G64 weight tile source loader (8-bit packed u32, 4 weights/u32, group size 64).
struct MlxAffineQ8G64WeightLoader {
    QS_MLX_AFFINE_G64_BODY(8u)
};

/// MLX affine Q2_G64 weight tile source loader (2-bit packed u32, 16 weights/u32, group size 64).
struct MlxAffineQ2G64WeightLoader {
    QS_MLX_AFFINE_G64_BODY(2u)
};

} // namespace qs_hooks

#undef QS_MLX_AFFINE_METAL4_METHODS
#undef QS_MLX_AFFINE_G64_BODY
