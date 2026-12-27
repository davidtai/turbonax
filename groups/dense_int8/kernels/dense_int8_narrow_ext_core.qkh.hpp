// SPDX-License-Identifier: Apache-2.0
// Extended Narrow INT8 NAX GEMM (`DenseInt8NarrowExtCore`, 18 graphs) and Fused H256 Rot+Quant+NAX
// Narrow GEMM (`DenseInt8NarrowFusedCore`, 2 graphs: MAX_M=8 and MAX_M=16) for `groups/dense_int8/`:
//   - BM=16 single & Multi3 (B256F + RF): shares `run_mma_32_dev<BN>` + single fully-unrolled
//     `apply_rf_scales<CAP>` helper; `NSG == 1` is refused at contract time.
//   - BM=32/64 B256F: calls `DenseInt8FoldCore::run_fold_tile` directly via `DirectNarrowScaleSrc`
//     (zero SMEM, zero duplicate MMA/fold loop).
//   - BM=32/64 RF: calls `DenseInt8RfGemmCore::run_whole_k` directly via `NarrowRfXsLoader` with
//     `kCheckOver = true` (zero duplicate scale+cast epilogue).
//   - NarrowFused (`NARROW_OP == 3`, `bf16 -> bf16`, `16x64_sg4`): scalar-SSA `rot_quant_b256_u2`
//     using `tnx_sign_mask8` (0 stack arrays) + `run_mma_32_tg` + cross-SG float reduce.
//   - Standalone header: none of the 33 served `dense_int8` shaders on `main` include it.

#ifndef QS_DENSE_INT8_NARROW_EXT_CORE_QKH_HPP
#define QS_DENSE_INT8_NARROW_EXT_CORE_QKH_HPP

#include "dense_int8/dense_int8_rf_core.qkh.hpp"
#include "dense_int8/dense_int8_fold_core.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant bool tnx_fc_di8_is_block [[function_constant(107)]];
constant bool tnx_fc_di8_ws_bm    [[function_constant(109)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Direct per-element B256F scale reader for `DenseInt8NarrowExtCore` BM=32/64 calling
/// `DenseInt8FoldCore::run_fold_tile` (0 SMEM, supports single + Multi3, row/blk-major xs/ws).
template <typename Loader>
struct DirectNarrowScaleSrc {
    struct Ctx {
        int xs_seg;
    };
    struct Block {
        int xs_seg;
        int g;
    };

    static QS_DEVICE QS_FORCEINLINE Block prepare_block(Ctx ctx, int g) {
        return { ctx.xs_seg, g };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float scale(
        QS_CONST_REF(Bindings) b,
        Block blk,
        int r,
        int col,
        int m0,
        int n0,
        int m_rows,
        int n_cols,
        int nb
    ) {
        const float xsv = Loader::load_xs_blk(b, blk.xs_seg, blk.g, m0 + r, m_rows, nb);
        const float wsv = Loader::load_ws_blk(b, blk.g, n0 + col, n_cols, nb);
        return xsv * wsv;
    }
};

/// Row-factor activation scale reader for `DenseInt8NarrowExtCore` BM=32/64 calling
/// `DenseInt8RfGemmCore::run_whole_k` (supports single + Multi3 `xs_seg`).
template <typename Loader>
struct NarrowRfXsLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_xs(QS_CONST_REF(Bindings) b, int xs_seg, int m) {
        return Loader::read_xs_idx(b, xs_seg, size_t(m));
    }
};

/// Scalar-SSA H=256 sign-flip + FWHT-256 + symmetric INT8 quantizer for `DenseInt8NarrowFusedCore`
/// (`src/w8a8/hint8_decode_narrow.metal` NARROW_OP 3, zero stack arrays).
static QS_DEVICE QS_FORCEINLINE uint2 qs_di8_rot_quant_b256_u2(
    uint mask8,
    uint lane,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    thread float& out_scale
) {
    v0 = ((mask8 & (1u << 0u)) != 0u) ? -v0 : v0;
    v1 = ((mask8 & (1u << 1u)) != 0u) ? -v1 : v1;
    v2 = ((mask8 & (1u << 2u)) != 0u) ? -v2 : v2;
    v3 = ((mask8 & (1u << 3u)) != 0u) ? -v3 : v3;
    v4 = ((mask8 & (1u << 4u)) != 0u) ? -v4 : v4;
    v5 = ((mask8 & (1u << 5u)) != 0u) ? -v5 : v5;
    v6 = ((mask8 & (1u << 6u)) != 0u) ? -v6 : v6;
    v7 = ((mask8 & (1u << 7u)) != 0u) ? -v7 : v7;

    // Local 8-point FWHT (bits 1, 2, 4)
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v4, b = v5; v4 = a + b; v5 = a - b; }
    { float a = v6, b = v7; v6 = a + b; v7 = a - b; }

    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
    { float a = v4, b = v6; v4 = a + b; v6 = a - b; }
    { float a = v5, b = v7; v5 = a + b; v7 = a - b; }

    { float a = v0, b = v4; v0 = a + b; v4 = a - b; }
    { float a = v1, b = v5; v1 = a + b; v5 = a - b; }
    { float a = v2, b = v6; v2 = a + b; v6 = a - b; }
    { float a = v3, b = v7; v3 = a + b; v7 = a - b; }

    // 5 SIMD shuffle stages (bits 8, 16, 32, 64, 128 -> lb = 1, 2, 4, 8, 16)
#define QS_DI8_SHUF_STAGE(LB_) do { \
    const bool hi_ = ((lane & (LB_)) != 0u); \
    { float o_ = metal::simd_shuffle_xor(v0, ushort(LB_)); v0 = hi_ ? (o_ - v0) : (v0 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v1, ushort(LB_)); v1 = hi_ ? (o_ - v1) : (v1 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v2, ushort(LB_)); v2 = hi_ ? (o_ - v2) : (v2 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v3, ushort(LB_)); v3 = hi_ ? (o_ - v3) : (v3 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v4, ushort(LB_)); v4 = hi_ ? (o_ - v4) : (v4 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v5, ushort(LB_)); v5 = hi_ ? (o_ - v5) : (v5 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v6, ushort(LB_)); v6 = hi_ ? (o_ - v6) : (v6 + o_); } \
    { float o_ = metal::simd_shuffle_xor(v7, ushort(LB_)); v7 = hi_ ? (o_ - v7) : (v7 + o_); } \
} while (0)
    QS_DI8_SHUF_STAGE(1u);
    QS_DI8_SHUF_STAGE(2u);
    QS_DI8_SHUF_STAGE(4u);
    QS_DI8_SHUF_STAGE(8u);
    QS_DI8_SHUF_STAGE(16u);
#undef QS_DI8_SHUF_STAGE

    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;

    float t = qs_max_nan_f32(qs_max_nan_f32(metal::abs(v0), metal::abs(v1)), qs_max_nan_f32(metal::abs(v2), metal::abs(v3)));
    t = qs_max_nan_f32(t, qs_max_nan_f32(qs_max_nan_f32(metal::abs(v4), metal::abs(v5)), qs_max_nan_f32(metal::abs(v6), metal::abs(v7))));
    const float a = qs_simd_max_nan_f32(t);
    const float sv = qs_max_nan_f32(metal::precise::divide(a, 127.0f), 1e-20f);
    const float inv = metal::precise::divide(1.0f, sv);
    out_scale = sv;

    char4 q0(
        char(qs_clamp_nan_f32(metal::rint(v0 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v1 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v2 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v3 * inv), -127.0f, 127.0f))
    );
    char4 q1(
        char(qs_clamp_nan_f32(metal::rint(v4 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v5 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v6 * inv), -127.0f, 127.0f)),
        char(qs_clamp_nan_f32(metal::rint(v7 * inv), -127.0f, 127.0f))
    );
    return uint2(as_type<uint>(q0), as_type<uint>(q1));
}
#endif

template <int BM_V, int BN_V, int NSG_V, bool MULTI3_V>
struct DenseNarrowExtLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kMulti3 = MULTI3_V;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr_for(QS_CONST_REF(Bindings) b, int xs_seg) {
        if constexpr (kMulti3) {
            return reinterpret_cast<const device int8_t*>(
                (xs_seg == 0) ? b.qs__op_xq0 : ((xs_seg == 1) ? b.qs__op_xq1 : b.qs__op_xq2));
        } else {
            (void)xs_seg;
            return reinterpret_cast<const device int8_t*>(b.qs__op_xq);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_xs_idx(QS_CONST_REF(Bindings) b, int xs_seg, size_t idx) {
        if constexpr (kMulti3) {
            return (xs_seg == 0) ? float(b.qs__op_xs0[idx])
                : ((xs_seg == 1) ? float(b.qs__op_xs1[idx]) : float(b.qs__op_xs2[idx]));
        } else {
            (void)xs_seg;
            return float(b.qs__op_xs[idx]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs_blk(
        QS_CONST_REF(Bindings) b,
        int xs_seg,
        int g,
        int row,
        int m_rows,
        int nb
    ) {
        if (row >= m_rows) return 0.0f;
        const size_t idx = size_t(row) * size_t(nb) + size_t(g);
        return read_xs_idx(b, xs_seg, idx);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_blk(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int n_cols,
        int nb
    ) {
        if (col >= n_cols) return 0.0f;
        const size_t idx = tnx_fc_di8_ws_bm
            ? (size_t(g) * size_t(n_cols) + size_t(col))
            : (size_t(col) * size_t(nb) + size_t(g));
        return float(b.qs__op_ws[idx]);
    }
#endif
};

#define QS_DEFINE_NARROW_EXT_LOADER(NAME, BM_V, BN_V, NSG_V, M3_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = (BM_V == 16); \
    typedef DenseNarrowExtLoaderImpl<BM_V, BN_V, NSG_V, M3_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (M3_V) return float(ctx.qs__op_xq0[0]); \
        else return float(ctx.qs__op_xq[0]); \
    } \
};

// 9 single-input + 3 Multi3 live-caller narrow loaders (`NSG in {2, 4}`; `NSG == 1` refused)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt16x32Sg4Loader,   16,  32, 4, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt16x64Sg4Loader,   16,  64, 4, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt16x128Sg2Loader,  16, 128, 2, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt32x32Sg2Loader,   32,  32, 2, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt32x64Sg4Loader,   32,  64, 4, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt32x128Sg2Loader,  32, 128, 2, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt64x32Sg2Loader,   64,  32, 2, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt64x64Sg4Loader,   64,  64, 4, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt64x128Sg4Loader,  64, 128, 4, false)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt16x64Sg4M3Loader, 16,  64, 4, true)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt32x64Sg4M3Loader, 32,  64, 4, true)
QS_DEFINE_NARROW_EXT_LOADER(DenseNarrowExt64x64Sg4M3Loader, 64,  64, 4, true)
#undef QS_DEFINE_NARROW_EXT_LOADER

/// Fused H256 rot+quant+NAX narrow loader (`NARROW_OP == 3`, `bf16 -> bf16`, `MAX_M in {8, 16}`).
template <int MAX_M_V>
struct DenseNarrowFusedBf16LoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = 16;
    QS_STATIC_CONSTEXPR int kBn = 64;
    QS_STATIC_CONSTEXPR int kNsg = 4;
    QS_STATIC_CONSTEXPR int kMaxM = MAX_M_V;
    QS_STATIC_CONSTEXPR int kSgStride = 272;
    QS_STATIC_CONSTEXPR qs_u32 kTgXqBytes = qs_u32(kNsg * kMaxM * kSgStride);
    QS_STATIC_CONSTEXPR qs_u32 kTgXsBytes = qs_u32(kNsg * kMaxM * 4);
    QS_STATIC_CONSTEXPR qs_u32 kTgP1Bytes = kTgXqBytes + kTgXsBytes;
    QS_STATIC_CONSTEXPR qs_u32 kTgP2Bytes = qs_u32((kNsg - 1) * 1024 * 4);
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = (kTgP1Bytes > kTgP2Bytes) ? kTgP1Bytes : kTgP2Bytes;
};

struct DenseNarrowFusedM8Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowFusedBf16LoaderImpl<8> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return qs_bf16_to_f32(ctx.qs__op_x[0]); }
};

struct DenseNarrowFusedM16Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowFusedBf16LoaderImpl<16> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return qs_bf16_to_f32(ctx.qs__op_x[0]); }
};

/// BF16 output store for `DenseInt8NarrowFusedCore` (applies per-row RF weight scale `ws[n]`).
struct DenseNarrowFusedBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[0] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP_V, typename CT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        thread CT& ct_c,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int n0,
        int m_rows,
        int n_cols
    ) {
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        if (over) {
            TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) y[size_t(uint(row_)) * size_t(uint(n_cols)) + size_t(uint(n0 + col_))] = bfloat(TNX_NAN);
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP_V, ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) {
                    y[size_t(uint(row_)) * size_t(uint(n_cols)) + size_t(uint(n0 + col_))] = bfloat(acc[idx_] * float(b.qs__op_ws[n0 + col_]));
                }
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP_V, ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) {
                    y[size_t(uint(row_)) * size_t(uint(n_cols)) + size_t(uint(n0 + col_))] = bfloat(acc[idx_] * float(b.qs__op_ws[n0 + col_]));
                }
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct DenseInt8NarrowExtCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kBm == 16) {
            return qs_u32(Loader::kNsg - 1) * qs_u32(Loader::kBm * Loader::kBn) * 4u;
        } else {
            return 0u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single 16xBNx32 NAX MMA step reading activations from device memory (`pa`/`pb`),
    /// shared across BM=16 B256F and RF paths.
    template <int BN, typename CtAT, typename MmT, typename CtCT>
    static QS_DEVICE QS_FORCEINLINE void run_mma_32_dev(
        const device int8_t* pa,
        const device int8_t* pb,
        bool live0,
        bool live1,
        int k_b,
        int k_dim,
        device int8_t* wq,
        int n0,
        thread CtAT& ct_a,
        thread MmT& mm,
        thread CtCT& ct_c
    ) {
        using namespace mpp::tensor_ops;
        using b_extents = extents<int, 32, BN>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        const uint a_lo0 = live0 ? *(const device uint*)(pa + k_b) : 0u;
        const uint a_hi0 = live0 ? *(const device uint*)(pa + k_b + 16) : 0u;
        const uint a_lo1 = live1 ? *(const device uint*)(pb + k_b) : 0u;
        const uint a_hi1 = live1 ? *(const device uint*)(pb + k_b + 16) : 0u;
        const char4 c_lo0 = as_type<char4>(a_lo0);
        const char4 c_hi0 = as_type<char4>(a_hi0);
        const char4 c_lo1 = as_type<char4>(a_lo1);
        const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[c] = c_lo0[c];
            ct_a[4 + c] = c_lo1[c];
            ct_a[8 + c] = c_hi0[c];
            ct_a[12 + c] = c_hi1[c];
        }
        b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k_b, b_extents(), array<int, 2>{1, k_dim});
        mm.run(ct_a, tB, ct_c);
    }

    /// Single collapsed, fully-unrolled BM=16 RF scale helper (replaces duplicate all_held / !all_held loops).
    template <int CAP, typename Loader, typename Bindings, typename CT, typename AccT>
    static QS_DEVICE QS_FORCEINLINE void apply_rf_scales(
        QS_CONST_REF(Bindings) b,
        thread CT& ct_c,
        ulong hm,
        bool all_held,
        thread AccT& acc,
        int xs_seg,
        int m0,
        int n0,
        int m_rows,
        int n_cols
    ) {
        if (all_held) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                    acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                    acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;

        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        static_assert(NSG == 2 || NSG == 4, "DenseInt8NarrowExtCore refuses NSG == 1");

        const uint u_m = p.qs__op_m_rows;
        const uint u_n = p.qs__op_n_cols;
        const uint u_k = p.qs__op_k_dim;
        const int m_rows = int(u_m);
        const int n_cols = int(u_n);
        const int k_dim = int(u_k);
        const uint tm_tot = (u_m + uint(BM - 1)) / uint(BM);
        const uint tg_id = QS_BLOCK_IDX_X();
        const uint tm = tg_id % tm_tot;
        const uint tn = tg_id / tm_tot;
        const int m0 = int(tm) * BM;
        const int n0 = int(tn) * BN;
        if (m0 >= m_rows || n0 >= n_cols) return;

        int xs_seg = 0;
        if constexpr (Loader::kMulti3) {
            const int n0_s = int(p.qs__op_n0_split);
            const int n01_s = int(p.qs__op_n01_split);
            xs_seg = (n0 < n0_s) ? 0 : ((n0 < n01_s) ? 1 : 2);
        }
        const device int8_t* xq = Loader::xq_ptr_for(b, xs_seg);
        device int8_t* wq = Loader::wq_ptr(b);

        if constexpr (BM == 16) {
            constexpr int TILE_ELEMS = 16 * BN;
            constexpr int CAP = TILE_ELEMS / 32;
            const uint sg = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const short qid = short(lane >> 2);
            const short fm = short((qid & 4) | ((lane >> 1) & 3));
            const short fn = short(((qid & 2) | (lane & 1)) * 4);

            const int xr0 = m0 + int(fm);
            const int xr1 = xr0 + 8;
            const bool live0 = xr0 < m_rows;
            const bool live1 = xr1 < m_rows;
            const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
            const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;

            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN, 32, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate
            );
            matmul2d<mm_desc, metal::execution_simdgroup> mm;
            using b_extents = extents<int, 32, BN>;
            using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
            auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
            auto ct_c = mm.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

            bool over = false;
            const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
            const bool all_held = (hm == TNX_FULL_MASK(CAP));
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

            ::qs_hooks::qs_dense_i8_acc<CAP> acc;
            ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

            if (tnx_fc_di8_is_block) {
                const uint u_nb = u_k / 256u;
                const uint u_per = (u_nb + uint(NSG - 1)) / uint(NSG);
                const int nb = int(u_nb);
                const int g0 = int(sg * u_per);
                const int g1 = DenseInt8RfGemmCore::rf_imin(nb, g0 + int(u_per));

                for (int g = g0; g < g1; ++g) {
                    for (int st = 0; st < 8; ++st) {
                        run_mma_32_dev<BN>(pa, pb, live0, live1, g * 256 + st * 32, k_dim, wq, n0, ct_a, mm, ct_c);
                    }
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                            const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                            acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                            ct_c[idx_] = 0;
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                            const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                            acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                            ct_c[idx_] = 0;
                        }
                    }
                }

                threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
                if (sg > 0u) {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = acc[idx_];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg != 0u) return;
#pragma clang loop unroll(full)
                for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) acc[idx_] = acc[idx_] + red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                }
                Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
            } else {
                const uint u_nsteps = u_k / 32u;
                const int per = int(u_nsteps / uint(NSG));
                const int s0 = int(sg) * per;
                const int s1 = s0 + per;
                for (int st = s0; st < s1; ++st) {
                    run_mma_32_dev<BN>(pa, pb, live0, live1, st * 32, k_dim, wq, n0, ct_a, mm, ct_c);
                }
                threadgroup int32_t* red = reinterpret_cast<threadgroup int32_t*>(smem_raw);
                if (sg > 0u) {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = ct_c[idx_];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg != 0u) return;
#pragma clang loop unroll(full)
                for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                }
                apply_rf_scales<CAP, Loader>(b, ct_c, hm, all_held, acc, xs_seg, m0, n0, m_rows, n_cols);
                Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
            }
        } else {
            // BM in {32, 64}: zero SMEM, delegates directly to DenseInt8FoldCore::run_fold_tile (B256F)
            // and DenseInt8RfGemmCore::run_whole_k (RF).
            (void)smem_raw;
            const int rows = DenseInt8RfGemmCore::rf_imin(BM, m_rows - m0);
            const int cols = DenseInt8RfGemmCore::rf_imin(BN, n_cols - n0);
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                const_cast<device int8_t*>(xq) + size_t(uint(m0)) * size_t(uint(k_dim)),
                dextents<int32_t, 2>(k_dim, rows),
                array<int32_t, 2>({1, k_dim})
            );
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                wq + size_t(uint(n0)) * size_t(uint(k_dim)),
                dextents<int32_t, 2>(k_dim, cols),
                array<int32_t, 2>({1, k_dim})
            );

            if (tnx_fc_di8_is_block) {
                constexpr auto mm_desc = matmul2d_descriptor(BM, BN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
                typedef ::qs_hooks::DirectNarrowScaleSrc<Loader> ScaleSrc;
                typename ScaleSrc::Ctx sctx = { xs_seg };
                DenseInt8FoldCore::template run_fold_tile<BM, BN, NSG, 256, false, 0, false, ScaleSrc, ::qs_hooks::DenseFoldBf16Store>(
                    b, mm, tA, tB, sctx, nullptr, nullptr, 0, m0, n0, rows, cols, m_rows, n_cols, int(u_k / 256u), 0, false);
            } else {
                DenseInt8RfGemmCore::template run_whole_k<
                    BM, BN, NSG, true, 0, bfloat,
                    ::qs_hooks::NarrowRfXsLoader<Loader>, true>(
                    b, tA, tB, 0, m0, n0, rows, cols, m_rows, n_cols, xs_seg);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

struct DenseInt8NarrowFusedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::Impl::kSmemBytes;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename CtAT, typename MmT, typename CtCT>
    static QS_DEVICE QS_FORCEINLINE void run_mma_32_tg(
        const threadgroup int8_t* pa,
        const threadgroup int8_t* pb,
        bool live0,
        bool live1,
        int k_loc,
        int k_b,
        int k_dim,
        device int8_t* wq,
        int n0,
        thread CtAT& ct_a,
        thread MmT& mm,
        thread CtCT& ct_c
    ) {
        using namespace mpp::tensor_ops;
        using b_extents = extents<int, 32, 64>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        const uint a_lo0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc) : 0u;
        const uint a_hi0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc + 16) : 0u;
        const uint a_lo1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc) : 0u;
        const uint a_hi1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc + 16) : 0u;
        const char4 c_lo0 = as_type<char4>(a_lo0);
        const char4 c_hi0 = as_type<char4>(a_hi0);
        const char4 c_lo1 = as_type<char4>(a_lo1);
        const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[c] = c_lo0[c];
            ct_a[4 + c] = c_lo1[c];
            ct_a[8 + c] = c_hi0[c];
            ct_a[12 + c] = c_hi1[c];
        }
        b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k_b, b_extents(), array<int, 2>{1, k_dim});
        mm.run(ct_a, tB, ct_c);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;

        constexpr int NSG = Loader::kNsg;        // 4
        constexpr int MAX_M = Loader::kMaxM;     // 8 or 16
        constexpr int SG_STRIDE = Loader::kSgStride; // 272
        constexpr int CAP = 32;

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);
        const int n0 = int(QS_BLOCK_IDX_X()) * 64;
        if (m_rows <= 0 || n0 >= n_cols) return;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        threadgroup int8_t* sg_xq_base = reinterpret_cast<threadgroup int8_t*>(smem_raw) + size_t(sg) * size_t(MAX_M) * size_t(SG_STRIDE);
        threadgroup float* sg_xs_base = reinterpret_cast<threadgroup float*>(reinterpret_cast<threadgroup int8_t*>(smem_raw) + Loader::kTgXqBytes) + size_t(sg) * size_t(MAX_M);

        const int xr0 = int(fm);
        const int xr1 = xr0 + 8;
        const bool live0 = xr0 < m_rows;
        const bool live1 = xr1 < m_rows;
        const threadgroup int8_t* pa = sg_xq_base + size_t(live0 ? xr0 : 0) * size_t(SG_STRIDE) + fn;
        const threadgroup int8_t* pb = sg_xq_base + size_t(live1 ? xr1 : 0) * size_t(SG_STRIDE) + fn;
        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        device int8_t* wq = const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));

        constexpr auto mm_desc = matmul2d_descriptor(
            16, 64, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<mm_desc, metal::execution_simdgroup> mm;
        using b_extents = extents<int, 32, 64>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = mm.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

        const uint u_nb = uint(k_dim) / 256u;
        const uint u_per = (u_nb + uint(NSG - 1)) / uint(NSG);
        const int g0 = int(sg * u_per);
        const int g1 = DenseInt8RfGemmCore::rf_imin(int(u_nb), g0 + int(u_per));

        ::qs_hooks::qs_dense_i8_acc<CAP> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

        for (int g = g0; g < g1; ++g) {
            const uint k0 = uint(g * 256) + lane * 8u;
            const uint mask8 = tnx_sign_mask8(size_t(k0));
            for (int m = 0; m < m_rows; ++m) {
                const size_t base = size_t(m) * size_t(k_dim) + size_t(k0);
                float sv = 0.0f;
                const uint2 packed = ::qs_hooks::qs_di8_rot_quant_b256_u2(
                    mask8, lane,
                    float(x_in[base + 0u]), float(x_in[base + 1u]), float(x_in[base + 2u]), float(x_in[base + 3u]),
                    float(x_in[base + 4u]), float(x_in[base + 5u]), float(x_in[base + 6u]), float(x_in[base + 7u]),
                    sv
                );
                if (lane == 0u) sg_xs_base[m] = sv;
                *reinterpret_cast<threadgroup uint2*>(sg_xq_base + size_t(m) * size_t(SG_STRIDE) + size_t(lane) * 8u) = packed;
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
            for (int st = 0; st < 8; ++st) {
                run_mma_32_tg(pa, pb, live0, live1, st * 32, g * 256 + st * 32, k_dim, wq, n0, ct_a, mm, ct_c);
            }

            if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                    (void)col_;
                    const float xsv = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                    (void)col_;
                    const float xsv = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        if (sg > 0u) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * 1024u + size_t(idx_) * 32u + lane] = acc[idx_];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
#pragma clang loop unroll(full)
        for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) acc[idx_] = acc[idx_] + red[size_t(s - 1) * 1024u + size_t(idx_) * 32u + lane];
        }
        Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, n0, m_rows, n_cols);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_NARROW_EXT_CORE_QKH_HPP
