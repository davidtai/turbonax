// SPDX-License-Identifier: Apache-2.0
// Single-owner parameterized MLX affine quantized weight loader family
// (`BITS in {4, 6, 8}`, `GROUP_SIZE in {32, 64, 128}`) for `turbonax_nax_bf16`.
//
// Packing contract (matches Apple MLX `quantized.h` / `quantized_nax.h` bit-for-bit):
//   - w_q:      [N, K * BITS / 32] uint32 packed LSB-first along K
//               (Q6 packs 4 values into 3 consecutive bytes / 16 values into 3 uint32 words)
//   - w_scales: [N, K / GROUP_SIZE] bfloat16 per-group scale
//   - w_biases: [N, K / GROUP_SIZE] bfloat16 per-group bias
//   - dequant:  w_bf16 = bfloat(float(q) * float(scale) + float(bias))  (QMM/QMV NAX)
//               qdot   = scale * accum + sum * bias                     (QMV fast/general)
//               embed  = scale * d + bias                               (affine_dequantize)
//
// Shared across all four composable cores:
//   1. `NaxBf16MatmulCore` (Prefill NAX staged & TGP: `init`, `fetch`, `store_tgp`)
//   2. `MlxAffineQmvFastCore` / `MlxAffineQmvGeneralCore` (`load_x_qmv`, `qdot_qmv`)
//   3. `MlxAffineQmvWideCore` (`dequant_sub8_f32`)
//   4. `MlxAffineQmvNaxCore` (`dequant_nax_frag4`)
//   5. `MlxAffineEmbedGatherCore` (`dequant_embed_pack`)

#ifndef QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
#define QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP

namespace qs_nax_bf16_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Struct-scoped Metal 4.0 16x32x16 NAX BF16xBF16->F32 MMA & fragment store helpers.
// Struct-scoped (not free `static inline` functions) so cores that do not instantiate
// NAX MMA (`qmv_fast`, `qmv_general`, `qmv_wide`, `embed_gather`) emit zero unused-function warnings.
struct Nax16x32Ops {
    static QS_DEVICE QS_FORCEINLINE short2 frag_coord(ushort lane_id) {
        const short qid = static_cast<short>(lane_id >> 2);
        const short fm = ((qid & 4) | (static_cast<short>(lane_id >> 1) & 3));
        const short fn = ((qid & 2) | (static_cast<short>(lane_id) & 1)) * 4;
        return short2(fn, fm);
    }

    static QS_DEVICE QS_FORCEINLINE void mma_16x32x16_nt(
        thread metal::vec<float, 8>& cn0,
        thread metal::vec<float, 8>& cn1,
        const thread metal::vec<bfloat, 8>& a,
        const thread metal::vec<bfloat, 8>& bn0,
        const thread metal::vec<bfloat, 8>& bn1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16,
            32,
            16,
            false,
            true,
            true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            float>();

        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_a[i] = a[i];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_b[i] = bn0[i];
            ct_b[8 + i] = bn1[i];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_c[i] = cn0[i];
            ct_c[8 + i] = cn1[i];
        }

        gemm_op.run(ct_a, ct_b, ct_c);

        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cn0[i] = ct_c[i];
            cn1[i] = ct_c[8 + i];
        }
    }

    template <typename OutT>
    static QS_DEVICE QS_FORCEINLINE void store_frag(
        const thread metal::vec<float, 8>& f,
        device OutT* dst,
        int ldd,
        short2 sc
    ) {
        dst += static_cast<size_t>(sc.y) * static_cast<size_t>(ldd) + static_cast<size_t>(sc.x);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[j] = static_cast<OutT>(f[j]);
        }
        dst += static_cast<size_t>(8) * static_cast<size_t>(ldd);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[j] = static_cast<OutT>(f[4 + j]);
        }
    }

    template <typename OutT>
    static QS_DEVICE QS_FORCEINLINE void store_frag_safe(
        const thread metal::vec<float, 8>& f,
        device OutT* dst,
        int ldd,
        short2 sc,
        int lim_m,
        int lim_n
    ) {
        const int r0 = static_cast<int>(sc.y);
        const int r1 = r0 + 8;
        const int c0 = static_cast<int>(sc.x);
        if (r0 < lim_m) {
            device OutT* p0 = dst + static_cast<size_t>(r0) * static_cast<size_t>(ldd) + static_cast<size_t>(c0);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                if (c0 + j < lim_n) p0[j] = static_cast<OutT>(f[j]);
            }
        }
        if (r1 < lim_m) {
            device OutT* p1 = dst + static_cast<size_t>(r1) * static_cast<size_t>(ldd) + static_cast<size_t>(c0);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                if (c0 + j < lim_n) p1[j] = static_cast<OutT>(f[4 + j]);
            }
        }
    }
};
#endif

} // namespace qs_nax_bf16_detail

namespace qs_mlx_affine_detail {

template <qs_u32 BITS, qs_u32 GROUP_SIZE>
struct MlxAffineLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 bits = BITS;
    QS_STATIC_CONSTEXPR qs_u32 group_size = GROUP_SIZE;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = GROUP_SIZE;

    // MLX pack geometry (matches `get_pack_factor<bits, 8/32>()` & `get_bytes_per_pack<bits, 8/32>()`):
    //   - 8-bit byte-pack unit:  Q4 -> 2 vals / 1 byte; Q6 -> 4 vals / 3 bytes; Q8 -> 1 val / 1 byte
    //   - 32-bit qmv pack unit:  Q4 -> 8 vals / 4 bytes; Q6 -> 4 vals / 3 bytes; Q8 -> 4 vals / 4 bytes
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_8 = (BITS == 6u) ? 4u : (8u / BITS);
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_8 = (BITS == 6u) ? 3u : 1u;
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = (BITS == 6u) ? 4u : (32u / BITS);
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = (BITS == 6u) ? 3u : 4u;
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_packs_per_thread = 2u;
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_vpt = pack_factor_32 * qmv_fast_packs_per_thread;
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_block_size = qmv_fast_vpt * 32u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 bit_off = ctx.k_idx * BITS;
        const qs_u32 wi = bit_off >> 5;
        const qs_u32 sh = bit_off & 31u;
        qs_u32 q = ctx.qs__op_w_q[wi] >> sh;
        if (sh + BITS > 32u) {
            q |= ctx.qs__op_w_q[wi + 1u] << (32u - sh);
        }
        q &= ((1u << BITS) - 1u);
        const float ws = qs_bf16_to_f32(ctx.qs__op_w_scales[ctx.group_idx]);
        const float wb = qs_bf16_to_f32(ctx.qs__op_w_biases[ctx.group_idx]);
        return qs_f32_to_bf16_rne((float)q * ws + wb);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // ── Shared Q6 / Q4 / Q8 Register Unpack Helpers ─────────────────────────
    // Unpacks 4 consecutive elements into `bfloat4` using MLX's exact `float(q) * s + b` formula.
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> dequant4_from_q(
        qs_u32 q0,
        qs_u32 q1,
        qs_u32 q2,
        qs_u32 q3,
        float s,
        float b
    ) {
        metal::vec<bfloat, 4> out;
        out[0] = static_cast<bfloat>(s * static_cast<float>(q0) + b);
        out[1] = static_cast<bfloat>(s * static_cast<float>(q1) + b);
        out[2] = static_cast<bfloat>(s * static_cast<float>(q2) + b);
        out[3] = static_cast<bfloat>(s * static_cast<float>(q3) + b);
        return out;
    }

    struct Sub8F32 {
        float4 lo;
        float4 hi;
    };

    struct QmvXRegs {
        float4 v0;
        float4 v1;
        float4 v2;
        float4 v3;
    };

    // Unpacks 8 consecutive values starting at byte-aligned `wc` into register `Sub8F32`
    // in MLX's exact `dequantize<float, 8, BITS>` order (`quantized.h:342-448`).
    static QS_DEVICE QS_FORCEINLINE Sub8F32 dequant_sub8_f32(
        const device uint8_t* wc,
        float s,
        float b
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 6u || BITS == 8u, "BITS must be 4, 6, or 8");
        Sub8F32 out;
        if constexpr (BITS == 4u) {
            const float s0 = s;
            const float s1 = s / 16.0f;
            const uint8_t c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
            out.lo = float4(
                s0 * static_cast<float>(c0 & 0x0fu) + b,
                s1 * static_cast<float>(c0 & 0xf0u) + b,
                s0 * static_cast<float>(c1 & 0x0fu) + b,
                s1 * static_cast<float>(c1 & 0xf0u) + b
            );
            out.hi = float4(
                s0 * static_cast<float>(c2 & 0x0fu) + b,
                s1 * static_cast<float>(c2 & 0xf0u) + b,
                s0 * static_cast<float>(c3 & 0x0fu) + b,
                s1 * static_cast<float>(c3 & 0xf0u) + b
            );
        } else if constexpr (BITS == 6u) {
            // MLX Q6: 4 values per 3 bytes, LSB-first (`quantized.h:429-439`).
            const uint8_t a0 = wc[0], a1 = wc[1], a2 = wc[2];
            const uint8_t b0 = wc[3], b1 = wc[4], b2 = wc[5];
            out.lo = float4(
                static_cast<float>(a0 & 0x3fu) * s + b,
                static_cast<float>(((a0 >> 6) & 0x03u) + ((a1 & 0x0fu) << 2)) * s + b,
                static_cast<float>(((a1 >> 4) & 0x0fu) + ((a2 & 0x03u) << 4)) * s + b,
                static_cast<float>((a2 >> 2) & 0x3fu) * s + b
            );
            out.hi = float4(
                static_cast<float>(b0 & 0x3fu) * s + b,
                static_cast<float>(((b0 >> 6) & 0x03u) + ((b1 & 0x0fu) << 2)) * s + b,
                static_cast<float>(((b1 >> 4) & 0x0fu) + ((b2 & 0x03u) << 4)) * s + b,
                static_cast<float>((b2 >> 2) & 0x3fu) * s + b
            );
        } else if constexpr (BITS == 8u) {
            out.lo = float4(
                s * static_cast<float>(wc[0]) + b,
                s * static_cast<float>(wc[1]) + b,
                s * static_cast<float>(wc[2]) + b,
                s * static_cast<float>(wc[3]) + b
            );
            out.hi = float4(
                s * static_cast<float>(wc[4]) + b,
                s * static_cast<float>(wc[5]) + b,
                s * static_cast<float>(wc[6]) + b,
                s * static_cast<float>(wc[7]) + b
            );
        }
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 dequant_q4_word_u4(uint uv, float s, float s1, float b) {
        const uint b0 = uv & 0xFFu;
        const uint b1 = (uv >> 8) & 0xFFu;
        const uint b2 = (uv >> 16) & 0xFFu;
        const uint b3 = (uv >> 24) & 0xFFu;
        metal::vec<bfloat, 4> v0;
        v0[0] = static_cast<bfloat>(s * static_cast<float>(b0 & 0x0Fu) + b);
        v0[1] = static_cast<bfloat>(s1 * static_cast<float>(b0 & 0xF0u) + b);
        v0[2] = static_cast<bfloat>(s * static_cast<float>(b1 & 0x0Fu) + b);
        v0[3] = static_cast<bfloat>(s1 * static_cast<float>(b1 & 0xF0u) + b);
        metal::vec<bfloat, 4> v1;
        v1[0] = static_cast<bfloat>(s * static_cast<float>(b2 & 0x0Fu) + b);
        v1[1] = static_cast<bfloat>(s1 * static_cast<float>(b2 & 0xF0u) + b);
        v1[2] = static_cast<bfloat>(s * static_cast<float>(b3 & 0x0Fu) + b);
        v1[3] = static_cast<bfloat>(s1 * static_cast<float>(b3 & 0xF0u) + b);
        return uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    }

    // ── 1. Prefill NAX Staged / TGP Tile Loader (`NaxBf16MatmulCore`) ───────
    struct State {
        qs_u32 row_b;
        qs_u32 k_off;
        int K;
        int ng;
        bool valid_n;
        bool w_al16;
        const device qs_u32* w_row;
        const device bfloat* s_row;
        const device bfloat* b_row;
    };

    struct RegTile {
        uint4 w0;
        uint4 w1;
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
        int k_start,
        int tid
    ) {
        QS_STATIC_ASSERT(BITS == 4u || BITS == 6u || BITS == 8u, "MLX affine loader supports 4, 6, or 8 bits");
        QS_STATIC_ASSERT(GROUP_SIZE == 32u || GROUP_SIZE == 64u || GROUP_SIZE == 128u, "MLX affine loader supports group_size 32, 64, or 128");
        QS_STATIC_ASSERT((BN * BK) % NT == 0u, "BN * BK must be divisible by NT");
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        QS_STATIC_ASSERT(ELEMS_PER_THREAD == 32u, "NAX tile loader expects 32 elements/thread (BN=64, BK=64, NT=128)");
        QS_STATIC_ASSERT(ELEMS_PER_THREAD <= GROUP_SIZE, "Per-thread weight slice must lie within a single group");
        QS_STATIC_ASSERT((BK % ELEMS_PER_THREAD) == 0u, "BK must be divisible by ELEMS_PER_THREAD");
        constexpr qs_u32 THREADS_PER_ROW = BK / ELEMS_PER_THREAD;

        const qs_u32 row_b = (qs_u32)tid / THREADS_PER_ROW;
        const qs_u32 col_chunk = (qs_u32)tid % THREADS_PER_ROW;
        const qs_u32 k_off = col_chunk * ELEMS_PER_THREAD;
        const int gn = n0 + (int)row_b;
        const bool valid_n = (gn < N);
        const int ng = K / (int)GROUP_SIZE;
        const int k_words = (K / 32) * (int)BITS;
        const int safe_gn = valid_n ? gn : 0;

        State st;
        st.row_b = row_b;
        st.k_off = k_off;
        st.K = K;
        st.ng = ng;
        st.valid_n = valid_n;
        st.w_al16 = ((reinterpret_cast<qs_u64>(b.qs__op_w_q) & 15ull) == 0ull);
        st.w_row = b.qs__op_w_q +
            (size_t)safe_gn * (size_t)k_words +
            (size_t)(((k_start + (int)k_off) / 32) * (int)BITS);
        st.s_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) +
            (size_t)safe_gn * (size_t)ng +
            (size_t)(k_start / (int)GROUP_SIZE);
        st.b_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) +
            (size_t)safe_gn * (size_t)ng +
            (size_t)(k_start / (int)GROUP_SIZE);
        (void)p;
        (void)BM;
        return st;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RegTile fetch(
        State st,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 WORDS_PER_THREAD = (ELEMS_PER_THREAD * BITS) / 32u;
        RegTile reg;
        reg.w0 = uint4(0u);
        reg.w1 = uint4(0u);
        reg.ws = 0.0f;
        reg.wb = 0.0f;

        const int k_rel = step * (int)BK + (int)st.k_off;
        const int g = k_rel / (int)GROUP_SIZE;
        const bool valid = st.valid_n;
        reg.valid = valid;

        if (valid) {
            reg.ws = static_cast<float>(st.s_row[g]);
            reg.wb = static_cast<float>(st.b_row[g]);
            const device qs_u32* wp = st.w_row + (size_t)((step * (int)BK / 32) * (int)BITS);
            if constexpr (WORDS_PER_THREAD == 4u) {
                reg.w0 = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
            } else if constexpr (WORDS_PER_THREAD == 6u) {
                reg.w0 = uint4(wp[0], wp[1], wp[2], wp[3]);
                reg.w1 = uint4(wp[4], wp[5], 0u, 0u);
            } else if constexpr (WORDS_PER_THREAD == 8u) {
                reg.w0 = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp))
                    : uint4(wp[0], wp[1], wp[2], wp[3]);
                reg.w1 = st.w_al16
                    ? (*reinterpret_cast<const device uint4*>(wp + 4u))
                    : uint4(wp[4], wp[5], wp[6], wp[7]);
            }
        }
        (void)b;
        (void)BM;
        return reg;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        State st,
        RegTile reg,
        threadgroup bfloat* dst
    ) {
        constexpr qs_u32 ELEMS_PER_THREAD = (BN * BK) / NT;
        constexpr qs_u32 U4_STORES = ELEMS_PER_THREAD / 8u;
        QS_STATIC_ASSERT((SMB_STRIDE & 7u) == 0u, "SMB_STRIDE must be a multiple of 8 bfloat elements (16 bytes)");

        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(
            dst + (size_t)st.row_b * (size_t)SMB_STRIDE + (size_t)st.k_off
        );
        if (reg.valid) {
            const float s = reg.ws;
            const float b = reg.wb;
            if constexpr (BITS == 4u) {
                // Exact MLX `dequantize<bfloat16_t, 2, 4>`: `sc[0]=s, sc[1]=s/16.0f` (`quantized_nax.h:411-416`).
                const float s1 = s / 16.0f;
                dst_u4[0] = dequant_q4_word_u4(reg.w0.x, s, s1, b);
                dst_u4[1] = dequant_q4_word_u4(reg.w0.y, s, s1, b);
                dst_u4[2] = dequant_q4_word_u4(reg.w0.z, s, s1, b);
                dst_u4[3] = dequant_q4_word_u4(reg.w0.w, s, s1, b);
            } else if constexpr (BITS == 6u) {
                // Exact MLX Q6: 32 values = 2 groups of 3 uint32 words (16 values each = 2 uint4 stores each).
                const uint w0a = reg.w0.x, w1a = reg.w0.y, w2a = reg.w0.z;
                const uint w0b = reg.w0.w, w1b = reg.w1.x, w2b = reg.w1.y;
                {
                    const metal::vec<bfloat, 4> v0 = dequant4_from_q(w0a & 0x3Fu, (w0a >> 6) & 0x3Fu, (w0a >> 12) & 0x3Fu, (w0a >> 18) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v1 = dequant4_from_q((w0a >> 24) & 0x3Fu, ((w0a >> 30) & 0x03u) | ((w1a & 0x0Fu) << 2), (w1a >> 4) & 0x3Fu, (w1a >> 10) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v2 = dequant4_from_q((w1a >> 16) & 0x3Fu, (w1a >> 22) & 0x3Fu, ((w1a >> 28) & 0x0Fu) | ((w2a & 0x03u) << 4), (w2a >> 2) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v3 = dequant4_from_q((w2a >> 8) & 0x3Fu, (w2a >> 14) & 0x3Fu, (w2a >> 20) & 0x3Fu, (w2a >> 26) & 0x3Fu, s, b);
                    dst_u4[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
                    dst_u4[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
                }
                {
                    const metal::vec<bfloat, 4> v0 = dequant4_from_q(w0b & 0x3Fu, (w0b >> 6) & 0x3Fu, (w0b >> 12) & 0x3Fu, (w0b >> 18) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v1 = dequant4_from_q((w0b >> 24) & 0x3Fu, ((w0b >> 30) & 0x03u) | ((w1b & 0x0Fu) << 2), (w1b >> 4) & 0x3Fu, (w1b >> 10) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v2 = dequant4_from_q((w1b >> 16) & 0x3Fu, (w1b >> 22) & 0x3Fu, ((w1b >> 28) & 0x0Fu) | ((w2b & 0x03u) << 4), (w2b >> 2) & 0x3Fu, s, b);
                    const metal::vec<bfloat, 4> v3 = dequant4_from_q((w2b >> 8) & 0x3Fu, (w2b >> 14) & 0x3Fu, (w2b >> 20) & 0x3Fu, (w2b >> 26) & 0x3Fu, s, b);
                    dst_u4[2] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
                    dst_u4[3] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
                }
            } else if constexpr (BITS == 8u) {
                const uchar4 c0 = as_type<uchar4>(reg.w0.x);
                const uchar4 c1 = as_type<uchar4>(reg.w0.y);
                const uchar4 c2 = as_type<uchar4>(reg.w0.z);
                const uchar4 c3 = as_type<uchar4>(reg.w0.w);
                const uchar4 c4 = as_type<uchar4>(reg.w1.x);
                const uchar4 c5 = as_type<uchar4>(reg.w1.y);
                const uchar4 c6 = as_type<uchar4>(reg.w1.z);
                const uchar4 c7 = as_type<uchar4>(reg.w1.w);
                dst_u4[0] = uint4(as_type<uint2>(dequant4_from_q(c0.x, c0.y, c0.z, c0.w, s, b)), as_type<uint2>(dequant4_from_q(c1.x, c1.y, c1.z, c1.w, s, b)));
                dst_u4[1] = uint4(as_type<uint2>(dequant4_from_q(c2.x, c2.y, c2.z, c2.w, s, b)), as_type<uint2>(dequant4_from_q(c3.x, c3.y, c3.z, c3.w, s, b)));
                dst_u4[2] = uint4(as_type<uint2>(dequant4_from_q(c4.x, c4.y, c4.z, c4.w, s, b)), as_type<uint2>(dequant4_from_q(c5.x, c5.y, c5.z, c5.w, s, b)));
                dst_u4[3] = uint4(as_type<uint2>(dequant4_from_q(c6.x, c6.y, c6.z, c6.w, s, b)), as_type<uint2>(dequant4_from_q(c7.x, c7.y, c7.z, c7.w, s, b)));
            }
        } else {
            #pragma clang loop unroll(full)
            for (qs_u32 si = 0u; si < U4_STORES; ++si) {
                dst_u4[si] = uint4(0u);
            }
        }
        (void)BM;
    }

    // ── 2. QMV Fast / General (zero-alloca SSA `QmvXRegs`, matching MLX `quantized.h:28-235`) ──
    static QS_DEVICE QS_FORCEINLINE float4 load_qmv_quad(const device bfloat* x, thread float& sum) {
        const float x0 = static_cast<float>(x[0]);
        const float x1 = static_cast<float>(x[1]);
        const float x2 = static_cast<float>(x[2]);
        const float x3 = static_cast<float>(x[3]);
        if constexpr (BITS == 4u) {
            sum += x0 + x1 + x2 + x3;
            return float4(x0, x1 / 16.0f, x2 / 256.0f, x3 / 4096.0f);
        } else if constexpr (BITS == 6u) {
            sum += x0 + x1 + x2 + x3;
            return float4(x0, x1 / 64.0f, x2 / 16.0f, x3 / 4.0f);
        } else {
            sum += x0;
            sum += x1;
            sum += x2;
            sum += x3;
            return float4(x0, x1, x2, x3);
        }
    }

    static QS_DEVICE QS_FORCEINLINE float qdot_qmv_quad(const device uint8_t* w, float4 xv) {
        if constexpr (BITS == 4u) {
            const uint16_t v = *reinterpret_cast<const device uint16_t*>(w);
            return xv.x * static_cast<float>(v & 0x000Fu) +
                xv.y * static_cast<float>(v & 0x00F0u) +
                xv.z * static_cast<float>(v & 0x0F00u) +
                xv.w * static_cast<float>(v & 0xF000u);
        } else if constexpr (BITS == 6u) {
            const uint8_t b0 = w[0];
            const uint8_t b1 = w[1];
            const uint8_t b2 = w[2];
            float a = static_cast<float>(b0 & 0x3Fu) * xv.x;
            a += static_cast<float>(b0 & 0xC0u) * xv.y;
            a += static_cast<float>(b1 & 0x0Fu) * (xv.y * 256.0f);
            a += static_cast<float>(b1 & 0xF0u) * xv.z;
            a += static_cast<float>(b2 & 0x03u) * (xv.z * 256.0f);
            a += static_cast<float>(b2 & 0xFCu) * xv.w;
            return a;
        } else {
            float a = xv.x * static_cast<float>(w[0]);
            a += xv.y * static_cast<float>(w[1]);
            a += xv.z * static_cast<float>(w[2]);
            a += xv.w * static_cast<float>(w[3]);
            return a;
        }
    }

    template <qs_u32 VPT>
    static QS_DEVICE QS_FORCEINLINE QmvXRegs load_vector_qmv(
        const device bfloat* x,
        thread float& out_sum
    ) {
        QmvXRegs xr;
        xr.v0 = float4(0.0f);
        xr.v1 = float4(0.0f);
        xr.v2 = float4(0.0f);
        xr.v3 = float4(0.0f);
        float sum = 0.0f;
        xr.v0 = load_qmv_quad(x + 0, sum);
        if constexpr (VPT >= 8u) xr.v1 = load_qmv_quad(x + 4, sum);
        if constexpr (VPT >= 12u) xr.v2 = load_qmv_quad(x + 8, sum);
        if constexpr (VPT >= 16u) xr.v3 = load_qmv_quad(x + 12, sum);
        out_sum = sum;
        return xr;
    }

    template <qs_u32 VPT>
    static QS_DEVICE QS_FORCEINLINE float qdot_qmv(
        const device uint8_t* w,
        QmvXRegs xr,
        float scale,
        float bias,
        float sum
    ) {
        constexpr qs_u32 BYTES_PER_QUAD = (BITS == 6u) ? 3u : (BITS == 4u ? 2u : 4u);
        float accum = 0.0f;
        if constexpr (BITS == 8u) {
            accum += xr.v0.x * static_cast<float>(w[0]);
            accum += xr.v0.y * static_cast<float>(w[1]);
            accum += xr.v0.z * static_cast<float>(w[2]);
            accum += xr.v0.w * static_cast<float>(w[3]);
            if constexpr (VPT >= 8u) {
                accum += xr.v1.x * static_cast<float>(w[4]);
                accum += xr.v1.y * static_cast<float>(w[5]);
                accum += xr.v1.z * static_cast<float>(w[6]);
                accum += xr.v1.w * static_cast<float>(w[7]);
            }
        } else if constexpr (BITS == 6u) {
            const uint8_t b0 = w[0], b1 = w[1], b2 = w[2];
            accum += static_cast<float>(b0 & 0x3Fu) * xr.v0.x;
            accum += static_cast<float>(b0 & 0xC0u) * xr.v0.y;
            accum += static_cast<float>(b1 & 0x0Fu) * (xr.v0.y * 256.0f);
            accum += static_cast<float>(b1 & 0xF0u) * xr.v0.z;
            accum += static_cast<float>(b2 & 0x03u) * (xr.v0.z * 256.0f);
            accum += static_cast<float>(b2 & 0xFCu) * xr.v0.w;
            if constexpr (VPT >= 8u) {
                const uint8_t c0 = w[3], c1 = w[4], c2 = w[5];
                accum += static_cast<float>(c0 & 0x3Fu) * xr.v1.x;
                accum += static_cast<float>(c0 & 0xC0u) * xr.v1.y;
                accum += static_cast<float>(c1 & 0x0Fu) * (xr.v1.y * 256.0f);
                accum += static_cast<float>(c1 & 0xF0u) * xr.v1.z;
                accum += static_cast<float>(c2 & 0x03u) * (xr.v1.z * 256.0f);
                accum += static_cast<float>(c2 & 0xFCu) * xr.v1.w;
            }
        } else {
            accum += qdot_qmv_quad(w + 0u * BYTES_PER_QUAD, xr.v0);
            if constexpr (VPT >= 8u) accum += qdot_qmv_quad(w + 1u * BYTES_PER_QUAD, xr.v1);
            if constexpr (VPT >= 12u) accum += qdot_qmv_quad(w + 2u * BYTES_PER_QUAD, xr.v2);
            if constexpr (VPT >= 16u) accum += qdot_qmv_quad(w + 3u * BYTES_PER_QUAD, xr.v3);
        }
        return scale * accum + sum * bias;
    }

    // ── 3. QMV NAX Register Fragment Unpacker (matches MLX `affine_qmv_nax` bit-for-bit) ──
    // Extracts 4 consecutive `BITS`-bit weights at step `f` (`0..7`) from a thread's `BITS` words
    // and dequantizes to `bfloat` using `static_cast<bfloat>(s * float(q) + b)`.
    template <qs_u32 F_IDX>
    static QS_DEVICE QS_FORCEINLINE void dequant_nax_frag4_u4(
        uint4 w_lo,
        uint4 w_hi,
        float s,
        float b,
        thread metal::vec<bfloat, 8>& dst,
        qs_u32 dst_off
    ) {
        constexpr qs_u32 bit_pos = 4u * F_IDX * BITS;
        constexpr qs_u32 word_idx = bit_pos / 32u;
        constexpr qs_u32 shift = bit_pos % 32u;
        constexpr uint mask = (1u << BITS) - 1u;
        const uint w_cur = (word_idx < 4u) ? w_lo[word_idx] : w_hi[word_idx - 4u];
        uint q = w_cur >> shift;
        if constexpr (shift + 4u * BITS > 32u) {
            constexpr qs_u32 next_idx = word_idx + 1u;
            const uint w_nxt = (next_idx < 4u) ? w_lo[next_idx] : w_hi[next_idx - 4u];
            q |= w_nxt << (32u - shift);
        }
        #pragma clang loop unroll(full)
        for (qs_u32 j = 0u; j < 4u; ++j) {
            dst[dst_off + j] = static_cast<bfloat>(s * static_cast<float>((q >> (BITS * j)) & mask) + b);
        }
    }

    // ── 4. Row-Selective Embedding Gather Unpacker (matches MLX `affine_dequantize` bit-for-bit) ──
    // Unpacks `pack_factor_8` elements from `bytes_per_pack_8` bytes at `w_byte` using
    // MLX's exact `bfloat` `affine_dequantize` expression (`quantized.h:2909-2929`).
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
            const uint val = static_cast<uint>(w_byte[0]);
            out[0] = scale * static_cast<uint8_t>(val & 0x0fu) + bias;
            out[1] = scale * static_cast<uint8_t>((val >> 4) & 0x0fu) + bias;
        } else if constexpr (BITS == 8u) {
            const uint8_t d = w_byte[0];
            out[0] = scale * d + bias;
        }
    }
#endif
};

} // namespace qs_mlx_affine_detail

#define QS_MLX_AFFINE_LOADER_BODY(BITS_VAL, GS_VAL)                                                    \
    typedef ::qs_mlx_affine_detail::MlxAffineLoaderImpl<BITS_VAL, GS_VAL> Impl;                        \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;                                \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;                                \
    QS_STATIC_CONSTEXPR qs_u32 bits = Impl::bits;                                                      \
    QS_STATIC_CONSTEXPR qs_u32 group_size = Impl::group_size;                                          \
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = Impl::k_quantum;                                            \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_8 = Impl::pack_factor_8;                                    \
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_8 = Impl::bytes_per_pack_8;                              \
    QS_STATIC_CONSTEXPR qs_u32 pack_factor_32 = Impl::pack_factor_32;                                  \
    QS_STATIC_CONSTEXPR qs_u32 bytes_per_pack_32 = Impl::bytes_per_pack_32;                            \
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_packs_per_thread = Impl::qmv_fast_packs_per_thread;            \
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_vpt = Impl::qmv_fast_vpt;                                      \
    QS_STATIC_CONSTEXPR qs_u32 qmv_fast_block_size = Impl::qmv_fast_block_size;                        \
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
    typedef typename ImplT::RegTile RegTile;                                                           \
    typedef typename ImplT::Sub8F32 Sub8F32;                                                           \
    typedef typename ImplT::QmvXRegs QmvXRegs;                                                         \
    static QS_DEVICE QS_FORCEINLINE Sub8F32 dequant_sub8_f32(                                          \
        const device uint8_t* wc,                                                                      \
        float s,                                                                                       \
        float b                                                                                        \
    ) {                                                                                                \
        return ImplT::dequant_sub8_f32(wc, s, b);                                                      \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>         \
    static QS_DEVICE QS_FORCEINLINE State init(                                                        \
        QS_CONST_REF(Bindings) b,                                                                      \
        QS_PARAM_REF(Params) p,                                                                        \
        int n0,                                                                                        \
        int N,                                                                                         \
        int K,                                                                                         \
        int k_start,                                                                                   \
        int tid                                                                                        \
    ) {                                                                                                \
        return ImplT::template init<BM, BN, BK, NT>(b, p, n0, N, K, k_start, tid);                     \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>                           \
    static QS_DEVICE QS_FORCEINLINE RegTile fetch(                                                     \
        State st,                                                                                      \
        QS_CONST_REF(Bindings) b,                                                                      \
        int step                                                                                       \
    ) {                                                                                                \
        return ImplT::template fetch<BM, BN, BK, NT>(st, b, step);                                     \
    }                                                                                                  \
    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>                           \
    static QS_DEVICE QS_FORCEINLINE void store_tgp(                                                    \
        State st,                                                                                      \
        RegTile reg,                                                                                   \
        threadgroup bfloat* dst                                                                        \
    ) {                                                                                                \
        ImplT::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(st, reg, dst);                           \
    }                                                                                                  \
    template <qs_u32 VPT>                                                                              \
    static QS_DEVICE QS_FORCEINLINE QmvXRegs load_vector_qmv(                                          \
        const device bfloat* x,                                                                        \
        thread float& out_sum                                                                          \
    ) {                                                                                                \
        return ImplT::template load_vector_qmv<VPT>(x, out_sum);                                       \
    }                                                                                                  \
    template <qs_u32 VPT>                                                                              \
    static QS_DEVICE QS_FORCEINLINE float qdot_qmv(                                                    \
        const device uint8_t* w,                                                                       \
        QmvXRegs xr,                                                                                   \
        float scale,                                                                                   \
        float bias,                                                                                    \
        float sum                                                                                      \
    ) {                                                                                                \
        return ImplT::template qdot_qmv<VPT>(w, xr, scale, bias, sum);                                 \
    }                                                                                                  \
    template <qs_u32 F_IDX>                                                                            \
    static QS_DEVICE QS_FORCEINLINE void dequant_nax_frag4_u4(                                         \
        uint4 w_lo,                                                                                    \
        uint4 w_hi,                                                                                    \
        float s,                                                                                       \
        float b,                                                                                       \
        thread metal::vec<bfloat, 8>& dst,                                                             \
        qs_u32 dst_off                                                                                 \
    ) {                                                                                                \
        ImplT::template dequant_nax_frag4_u4<F_IDX>(w_lo, w_hi, s, b, dst, dst_off);                   \
    }                                                                                                  \
    static QS_DEVICE QS_FORCEINLINE void dequant_embed_pack(                                           \
        const device uint8_t* w_byte,                                                                  \
        bfloat scale,                                                                                  \
        bfloat bias,                                                                                   \
        device bfloat* out                                                                             \
    ) {                                                                                                \
        ImplT::dequant_embed_pack(w_byte, scale, bias, out);                                           \
    }
#else
#define QS_MLX_AFFINE_METAL4_METHODS(ImplT)
#endif

namespace qs_hooks {

/// Dense BF16 activation tile source loader (`.act` / `.in` slot, `in_arity = 0`, `bf16 -> bf16`).
struct NaxBf16ActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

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

#undef QS_MLX_AFFINE_METAL4_METHODS
#undef QS_MLX_AFFINE_LOADER_BODY

#endif // QS_NAX_BF16_MLX_AFFINE_LOADERS_QKH_HPP
