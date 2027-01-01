// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Top-K Sum Core (`MoeSumTopkCore`) and swappable KGDAG hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (scalar SSA
// `uint4 raw0..raw7` + `float4 acc0, acc1`). Exact 0-ULP equivalence with verbatim
// `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 43`, `SUM_TOPK_VEC8 == 1`, `TOPK == 8`):
//
// Clean 4-stage KGDAG decomposition (zero direct buffer accesses in core):
//   1. `Binding::in_t` (swappable source loader):
//      - `ContigTopk8Bf16Loader`:  matches `hint8_moe_sum_topk_shared_v4` (`USE_INV_PAIR == 0`)
//      - `InvPairTopk8Bf16Loader`: matches `hint8_moe_sum_topk_shared_inv_v4` / `inv_dep_v4` (`USE_INV_PAIR == 1`)
//   2. `MoeSumTopkCore` (`MapCore`):
//      - Pure top-k=8 FP32 row reduction in exact `k = 0..7` order (`#pragma clang fp reassociate(off)`).
//      - Zero shared-expert coupling; works standalone with a bare store or with a chained epilogue hook.
//   3. `SharedSigmoidGateAddHook` (`.store.prologue` -> `QsChain<Pro, Mid, Epi>`):
//      - Owns `shared` and `gate`; exposes `preload_gate` + `preload_shared` so `GATE` + `SHARED` loads
//        overlap in flight with the 8 `Y_PAIRS` loads (matching v1's exact memory schedule), and `apply8`
//        computing `fma(shared, sigmoid(gate), acc)`.
//   4. `Bf16Vec8Store` (`.store` leaf):
//      - Reusable aligned/unaligned 8-wide BF16 vector store owning only `out`.
//
// Grid: `(K_OUT / (8 * 256), M, 1)` (i.e. `(1, M, 1)` for `K_OUT = TNX_SUPPORTED_K_OUT`),
// Threadgroup: `(256, 1, 1)`. Requires `qs_kernel.h` and `TNX_SUPPORTED_K_OUT` (emitted by
// `turbonax-fusion-gen` from `graphs.SUPPORTED_K_OUT`) to be prepended at build time.

#ifndef QS_MOE_SUM_TOPK_SHARED_CORE_QKH_HPP
#define QS_MOE_SUM_TOPK_SHARED_CORE_QKH_HPP

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct ContigTopk8Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_f32_pairs = false;
    QS_STATIC_CONSTEXPR qs_u32 kTgThreads = 256u;
    QS_STATIC_CONSTEXPR size_t kOut = (size_t)TNX_SUPPORTED_K_OUT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const size_t base = (size_t)ctx.row_idx * 8u * kOut + (size_t)ctx.col_idx;
        float acc = 0.0f;
        for (size_t k = 0u; k < 8u; ++k) {
            acc += qs_bf16_to_f32(ctx.qs__op_y_pairs[base + k * kOut]);
        }
        return acc;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct RowState {};

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RowState preload_indices(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        qs_u32 lane
    ) {
        (void)b; (void)tok; (void)lane;
        return RowState{};
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_topk8(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        RowState /*rs*/,
        thread uint4& raw0,
        thread uint4& raw1,
        thread uint4& raw2,
        thread uint4& raw3,
        thread uint4& raw4,
        thread uint4& raw5,
        thread uint4& raw6,
        thread uint4& raw7
    ) {
        const device bfloat* y_pairs = reinterpret_cast<const device bfloat*>(b.qs__op_y_pairs);
        const bool yp_aligned = (reinterpret_cast<ulong>(y_pairs) & 15ul) == 0ul;
        const size_t tok_pair_base = (size_t)tok * 8u * k_out + col8;

        auto load_one = [&](size_t k) __attribute__((always_inline)) -> uint4 {
            const device bfloat* yp_ptr = y_pairs + tok_pair_base + k * k_out;
            if (yp_aligned) {
                return *reinterpret_cast<const device uint4*>(yp_ptr);
            }
            const metal::vec<bfloat, 4> y0 = metal::vec<bfloat, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
            const metal::vec<bfloat, 4> y1 = metal::vec<bfloat, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
            return uint4(as_type<uint2>(y0), as_type<uint2>(y1));
        };

        raw0 = load_one(0u);
        raw1 = load_one(1u);
        raw2 = load_one(2u);
        raw3 = load_one(3u);
        raw4 = load_one(4u);
        raw5 = load_one(5u);
        raw6 = load_one(6u);
        raw7 = load_one(7u);
    }
#endif
};

struct ContigTopk8Bf16Tg32Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_f32_pairs = false;
    QS_STATIC_CONSTEXPR qs_u32 kTgThreads = 32u;
    QS_STATIC_CONSTEXPR size_t kOut = (size_t)TNX_SUPPORTED_K_OUT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ContigTopk8Bf16Loader::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef ContigTopk8Bf16Loader::RowState RowState;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RowState preload_indices(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        qs_u32 lane
    ) {
        return ContigTopk8Bf16Loader::preload_indices(b, tok, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_topk8(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        RowState rs,
        thread uint4& raw0,
        thread uint4& raw1,
        thread uint4& raw2,
        thread uint4& raw3,
        thread uint4& raw4,
        thread uint4& raw5,
        thread uint4& raw6,
        thread uint4& raw7
    ) {
        ContigTopk8Bf16Loader::load_topk8(b, tok, col8, k_out, rs, raw0, raw1, raw2, raw3, raw4, raw5, raw6, raw7);
    }
#endif
};

struct InvPairTopk8Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_f32_pairs = false;
    QS_STATIC_CONSTEXPR qs_u32 kTgThreads = 256u;
    QS_STATIC_CONSTEXPR size_t kOut = (size_t)TNX_SUPPORTED_K_OUT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const size_t pair_base = (size_t)ctx.row_idx * 8u;
        float acc = 0.0f;
        for (size_t k = 0u; k < 8u; ++k) {
            const size_t r = (size_t)ctx.qs__op_inv_pair[pair_base + k];
            acc += qs_bf16_to_f32(ctx.qs__op_y_pairs[r * kOut + (size_t)ctx.col_idx]);
        }
        return acc;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct RowState {
        uint r0, r1, r2, r3, r4, r5, r6, r7;
    };

    /// Preload all TOPK=8 row indices per SIMD group BEFORE the column guard so all 32 lanes
    /// stay active across `simd_broadcast` (exact match with v1 `FUSED_MOE_MODE == 43`).
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RowState preload_indices(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        qs_u32 lane
    ) {
        const device uint* inv_pair = reinterpret_cast<const device uint*>(b.qs__op_inv_pair);
        const uint pair_base = tok * 8u;
        const uint r_lane = (lane < 8u) ? inv_pair[pair_base + lane] : 0u;
        return RowState{
            metal::simd_broadcast(r_lane, (ushort)0u),
            metal::simd_broadcast(r_lane, (ushort)1u),
            metal::simd_broadcast(r_lane, (ushort)2u),
            metal::simd_broadcast(r_lane, (ushort)3u),
            metal::simd_broadcast(r_lane, (ushort)4u),
            metal::simd_broadcast(r_lane, (ushort)5u),
            metal::simd_broadcast(r_lane, (ushort)6u),
            metal::simd_broadcast(r_lane, (ushort)7u),
        };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_topk8(
        QS_CONST_REF(Bindings) b,
        qs_u32 /*tok*/,
        size_t col8,
        size_t k_out,
        RowState rs,
        thread uint4& raw0,
        thread uint4& raw1,
        thread uint4& raw2,
        thread uint4& raw3,
        thread uint4& raw4,
        thread uint4& raw5,
        thread uint4& raw6,
        thread uint4& raw7
    ) {
        const device bfloat* y_pairs = reinterpret_cast<const device bfloat*>(b.qs__op_y_pairs);
        const bool yp_aligned = (reinterpret_cast<ulong>(y_pairs) & 15ul) == 0ul;

        auto load_row = [&](uint row) __attribute__((always_inline)) -> uint4 {
            const device bfloat* yp_ptr = y_pairs + (size_t)row * k_out + col8;
            if (yp_aligned) {
                return *reinterpret_cast<const device uint4*>(yp_ptr);
            }
            const metal::vec<bfloat, 4> y0 = metal::vec<bfloat, 4>(yp_ptr[0], yp_ptr[1], yp_ptr[2], yp_ptr[3]);
            const metal::vec<bfloat, 4> y1 = metal::vec<bfloat, 4>(yp_ptr[4], yp_ptr[5], yp_ptr[6], yp_ptr[7]);
            return uint4(as_type<uint2>(y0), as_type<uint2>(y1));
        };

        raw0 = load_row(rs.r0);
        raw1 = load_row(rs.r1);
        raw2 = load_row(rs.r2);
        raw3 = load_row(rs.r3);
        raw4 = load_row(rs.r4);
        raw5 = load_row(rs.r5);
        raw6 = load_row(rs.r6);
        raw7 = load_row(rs.r7);
    }
#endif
};

/// FP32 contiguous top-k=8 pair loader (`nax_int8_moe_sum_topk_shared_v4_f32`):
/// sums exact FP32 per-expert outputs from `Hint4lGroupedS2F32Store` in `k = 0..7` order
/// (matching `Hint4lMoeDecodeS2ExactCore` 0-ULP).
struct ContigTopk8F32Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_f32_pairs = true;
    QS_STATIC_CONSTEXPR qs_u32 kTgThreads = 256u;
    QS_STATIC_CONSTEXPR size_t kOut = (size_t)TNX_SUPPORTED_K_OUT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const size_t base = (size_t)ctx.row_idx * 8u * kOut + (size_t)ctx.col_idx;
        float acc = 0.0f;
        for (size_t k = 0u; k < 8u; ++k) {
            acc += ctx.qs__op_y_pairs[base + k * kOut];
        }
        return acc;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct RowState {};

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RowState preload_indices(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        qs_u32 lane
    ) {
        (void)b; (void)tok; (void)lane;
        return RowState{};
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_topk8_f32(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        thread float4& a0, thread float4& b0,
        thread float4& a1, thread float4& b1,
        thread float4& a2, thread float4& b2,
        thread float4& a3, thread float4& b3,
        thread float4& a4, thread float4& b4,
        thread float4& a5, thread float4& b5,
        thread float4& a6, thread float4& b6,
        thread float4& a7, thread float4& b7
    ) {
        const device float* y_pairs = reinterpret_cast<const device float*>(b.qs__op_y_pairs);
        const size_t tok_pair_base = (size_t)tok * 8u * k_out + col8;
        const device float* p0 = y_pairs + tok_pair_base;
        if ((reinterpret_cast<ulong>(y_pairs) & 15ul) == 0ul) {
            a0 = *reinterpret_cast<const device float4*>(p0 + 0u * k_out); b0 = *reinterpret_cast<const device float4*>(p0 + 0u * k_out + 4u);
            a1 = *reinterpret_cast<const device float4*>(p0 + 1u * k_out); b1 = *reinterpret_cast<const device float4*>(p0 + 1u * k_out + 4u);
            a2 = *reinterpret_cast<const device float4*>(p0 + 2u * k_out); b2 = *reinterpret_cast<const device float4*>(p0 + 2u * k_out + 4u);
            a3 = *reinterpret_cast<const device float4*>(p0 + 3u * k_out); b3 = *reinterpret_cast<const device float4*>(p0 + 3u * k_out + 4u);
            a4 = *reinterpret_cast<const device float4*>(p0 + 4u * k_out); b4 = *reinterpret_cast<const device float4*>(p0 + 4u * k_out + 4u);
            a5 = *reinterpret_cast<const device float4*>(p0 + 5u * k_out); b5 = *reinterpret_cast<const device float4*>(p0 + 5u * k_out + 4u);
            a6 = *reinterpret_cast<const device float4*>(p0 + 6u * k_out); b6 = *reinterpret_cast<const device float4*>(p0 + 6u * k_out + 4u);
            a7 = *reinterpret_cast<const device float4*>(p0 + 7u * k_out); b7 = *reinterpret_cast<const device float4*>(p0 + 7u * k_out + 4u);
        } else {
            auto ld = [&](size_t k, thread float4& va, thread float4& vb) __attribute__((always_inline)) {
                const device float* pk = p0 + k * k_out;
                va = float4(pk[0], pk[1], pk[2], pk[3]);
                vb = float4(pk[4], pk[5], pk[6], pk[7]);
            };
            ld(0u, a0, b0); ld(1u, a1, b1); ld(2u, a2, b2); ld(3u, a3, b3);
            ld(4u, a4, b4); ld(5u, a5, b5); ld(6u, a6, b6); ld(7u, a7, b7);
        }
    }
#endif
};

/// Composable post-reduction epilogue hook (`shared * sigmoid(gate) + acc`).
/// Owns ONLY `shared` and `gate`; chains onto any 8-wide vector store (e.g. `Bf16Vec8Store`).
struct SharedSigmoidGateAddHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float g = qs_bf16_to_f32(ctx.qs__op_gate[ctx.row_idx]);
        const float sg = qs_sigmoid_precise_f32(g);
        const float sh = qs_bf16_to_f32(ctx.qs__op_shared[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_K_OUT + (size_t)ctx.col_idx]);
        return sh * sg + v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        float sg;
        float4 sh0;
        float4 sh1;
    };

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float preload_gate(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        qs_u32 lane
    ) {
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        const float sg_lane0 = (lane == 0u) ? (1.0f / (1.0f + metal::exp(-float(gate[tok])))) : 0.0f;
        return metal::simd_broadcast(sg_lane0, (ushort)0u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE State preload_shared(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        float sg
    ) {
        const size_t tok_off = (size_t)tok * k_out + col8;
        const device bfloat* sh_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_shared) + tok_off;
        float4 sh0, sh1;
        if ((reinterpret_cast<ulong>(sh_ptr) & 15ul) == 0ul) {
            const uint4 sh_raw = *reinterpret_cast<const device uint4*>(sh_ptr);
            sh0 = float4(as_type<metal::vec<bfloat, 4>>(sh_raw.xy));
            sh1 = float4(as_type<metal::vec<bfloat, 4>>(sh_raw.zw));
        } else {
            sh0 = float4(float(sh_ptr[0]), float(sh_ptr[1]), float(sh_ptr[2]), float(sh_ptr[3]));
            sh1 = float4(float(sh_ptr[4]), float(sh_ptr[5]), float(sh_ptr[6]), float(sh_ptr[7]));
        }
        return State{ sg, sh0, sh1 };
    }

    static QS_DEVICE QS_FORCEINLINE void apply8(
        State st,
        float4 acc0,
        float4 acc1,
        thread float4& out0,
        thread float4& out1
    ) {
        out0 = metal::fma(st.sh0, float4(st.sg), acc0);
        out1 = metal::fma(st.sh1, float4(st.sg), acc1);
    }
#endif
};

/// Reusable 8-wide BF16 vector store leaf owning only `out`.
struct Bf16Vec8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_K_OUT + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        float4 out0,
        float4 out1
    ) {
        const size_t tok_off = (size_t)tok * k_out + col8;
        const metal::vec<bfloat, 4> o0 = metal::vec<bfloat, 4>(out0);
        const metal::vec<bfloat, 4> o1 = metal::vec<bfloat, 4>(out1);
        device bfloat* out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_out) + tok_off;
        if ((reinterpret_cast<ulong>(out_ptr) & 15ul) == 0ul) {
            *reinterpret_cast<device uint4*>(out_ptr) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
        } else {
            out_ptr[0] = o0[0]; out_ptr[1] = o0[1]; out_ptr[2] = o0[2]; out_ptr[3] = o0[3];
            out_ptr[4] = o1[0]; out_ptr[5] = o1[1]; out_ptr[6] = o1[2]; out_ptr[7] = o1[3];
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_sum_topk_split_store {
    typedef ::QsIdentityHook pre_t;
    typedef StoreT store_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_sum_topk_split_store<::QsChain<Pro, Mid, Epi>> {
    typedef Pro pre_t;
    typedef Mid store_t;
};

template <typename PreT>
struct qs_sum_topk_prestore_traits {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef typename PreT::State State;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float preload_gate(QS_CONST_REF(Bindings) b, qs_u32 tok, qs_u32 lane) {
        return PreT::preload_gate(b, tok, lane);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE State preload_shared(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        float sg
    ) {
        return PreT::preload_shared(b, tok, col8, k_out, sg);
    }

    static QS_DEVICE QS_FORCEINLINE void apply8(
        State st,
        float4 acc0,
        float4 acc1,
        thread float4& out0,
        thread float4& out1
    ) {
        PreT::apply8(st, acc0, acc1, out0, out1);
    }
#endif
};

template <>
struct qs_sum_topk_prestore_traits<::QsIdentityHook> {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {};

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float preload_gate(QS_CONST_REF(Bindings) b, qs_u32 tok, qs_u32 lane) {
        (void)b; (void)tok; (void)lane;
        return 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE State preload_shared(
        QS_CONST_REF(Bindings) b,
        qs_u32 tok,
        size_t col8,
        size_t k_out,
        float sg
    ) {
        (void)b; (void)tok; (void)col8; (void)k_out; (void)sg;
        return State{};
    }

    static QS_DEVICE QS_FORCEINLINE void apply8(
        State st,
        float4 acc0,
        float4 acc1,
        thread float4& out0,
        thread float4& out1
    ) {
        (void)st;
        out0 = acc0;
        out1 = acc1;
    }
#endif
};

struct MoeSumTopkCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t InLoader;
        typedef typename qs_sum_topk_split_store<typename Binding::store_t>::pre_t PreStore;
        typedef typename qs_sum_topk_split_store<typename Binding::store_t>::store_t Store;
        typedef qs_sum_topk_prestore_traits<PreStore> PreTraits;

        const qs_u32 m_tokens = p.qs__op_m_tokens;
        constexpr size_t k_out = InLoader::kOut;
        const qs_u32 tid_x = (InLoader::kTgThreads == 32u)
            ? (QS_BLOCK_IDX_X() * 32u + QS_HW_LANE_ID())
            : (QS_BLOCK_IDX_X() * 256u + QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const qs_u32 tok = QS_BLOCK_IDX_Y();
        if (tok >= m_tokens) return;
        const qs_u32 lane = QS_HW_LANE_ID();

        // Issue gate and inv_pair preloads BEFORE col8 guard so all 32 SIMD lanes stay active in
        // simd_broadcast (matching v1 FUSED_MOE_MODE == 43 exact lane-uniform schedule).
        const float sg = PreTraits::preload_gate(b, tok, lane);
        const typename InLoader::RowState row_st = InLoader::preload_indices(b, tok, lane);

        const size_t col8 = (size_t)tid_x * 8u;
        if (col8 >= k_out) return;

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        typename PreTraits::State pre_st;
        if constexpr (InLoader::is_f32_pairs) {
            float4 a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7;
            InLoader::load_topk8_f32(b, tok, col8, k_out, a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7);
            pre_st = PreTraits::preload_shared(b, tok, col8, k_out, sg);
            {
#pragma clang fp reassociate(off)
                acc0 += a0; acc1 += b0;
                acc0 += a1; acc1 += b1;
                acc0 += a2; acc1 += b2;
                acc0 += a3; acc1 += b3;
                acc0 += a4; acc1 += b4;
                acc0 += a5; acc1 += b5;
                acc0 += a6; acc1 += b6;
                acc0 += a7; acc1 += b7;
            }
        } else {
            uint4 raw0, raw1, raw2, raw3, raw4, raw5, raw6, raw7;
            InLoader::load_topk8(b, tok, col8, k_out, row_st, raw0, raw1, raw2, raw3, raw4, raw5, raw6, raw7);

            // Overlap shared-expert 16B load with the 8 Y_PAIRS loads (exact v1 schedule).
            pre_st = PreTraits::preload_shared(b, tok, col8, k_out, sg);

            // Exact k = 0..7 accumulation order (0-ULP bit-exact with FUSED_MOE_MODE == 43).
            {
                #pragma clang fp reassociate(off)
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw0.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw0.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw1.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw1.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw2.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw2.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw3.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw3.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw4.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw4.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw5.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw5.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw6.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw6.zw));
                acc0 += float4(as_type<metal::vec<bfloat, 4>>(raw7.xy));
                acc1 += float4(as_type<metal::vec<bfloat, 4>>(raw7.zw));
            }
        }

        float4 out0, out1;
        PreTraits::apply8(pre_st, acc0, acc1, out0, out1);
        Store::store8(b, tok, col8, k_out, out0, out1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_SUM_TOPK_SHARED_CORE_QKH_HPP
