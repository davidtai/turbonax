// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX MPP INT8 MoE Grouped-GEMM Core and weighted scatter-add epilogue
// for quickgroup-nax-int8.
// - Grid: (ceil(N / BN), max_m_tiles_per_expert, num_experts), TG: (32, NSG, 1).
// - Uses CSR expert_offsets[num_experts + 1] + token_indices[total_assignments] gather into
//   double-buffered padded threadgroup a_tg (3,072B) paired with double-buffered padded threadgroup
//   w_tg (6,144B) and K-block scale staging (<= 1,536B) -> total static SRAM <= 10,752B <= 16,384B.
// - Zero mixed device/threadgroup matmul2d operands.
// - Reuses all swappable INT8 WeightLoader hooks (direct Int8B256, Hint4lG16, Hint4mG32,
//   Hint8Packed, Mxfp4Int8, GgufQ80), KFold hooks, and Store epilogues unchanged.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Weighted atomic f32 scatter-add cooperative-tensor store epilogue (`.store` slot, `f32 -> f32`).
/// For each valid cooperative-tensor element `(r, c)` at grouped row `sorted_row = m0 + r`,
/// accumulates `y_out[scatter_indices[sorted_row], n0 + c] += route_weights[sorted_row] * acc`.
struct NaxInt8MoeWeightedScatterStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float weighted = v * ctx.qs__op_route_weights[ctx.row_idx];
        ctx.qs__op_y_out[(qs_u64)dst + (qs_u64)ctx.col_idx] += weighted;
        return weighted;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op&,
        thread A0&,
        thread B0&,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int row_end,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        const float qnan = as_type<float>(0x7fc00000u);
        device float* y_ptr = b.qs__op_y_out;
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const int r = (int)(rn_pack[i] >> 8u);
                const int c = (int)(rn_pack[i] & 0xFFu);
                if (r < rows && c < cols) {
                    const qs_u32 sorted_row = (qs_u32)(m0 + r);
                    const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                    const float rw = b.qs__op_route_weights[sorted_row];
                    const float val = over ? qnan : (acc[i] * rw);
                    const size_t off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                    atomic_fetch_add_explicit(
                        reinterpret_cast<device atomic_float*>(y_ptr + off),
                        val,
                        memory_order_relaxed
                    );
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const int r = (int)(rn_pack[i] >> 8u);
                    const int c = (int)(rn_pack[i] & 0xFFu);
                    if (r < rows && c < cols) {
                        const qs_u32 sorted_row = (qs_u32)(m0 + r);
                        const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                        const float rw = b.qs__op_route_weights[sorted_row];
                        const float val = over ? qnan : (acc[i] * rw);
                        const size_t off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                        atomic_fetch_add_explicit(
                            reinterpret_cast<device atomic_float*>(y_ptr + off),
                            val,
                            memory_order_relaxed
                        );
                    }
                }
            }
        }
        (void)row_end;
    }
#endif
};

/// Overflow-flag companion node (`VT_F32 -> VT_U32`) chained ahead of `NaxInt8MoeDetI32ScatterStore`
/// so `y_ovf` (`[1] u32`) and `y_row_ovf` (`[ceil(num_tokens / 32)] u32`) satisfy strict writable-buffer
/// dtype typing alongside `y_acc` / `y_hi` (`i32`).
/// Host `apply` forwards the raw IEEE-754 float bits to `NaxInt8MoeDetI32ScatterStore::apply` and
/// records the destination-token overflow flags accurately for host/portable codegen.
struct NaxInt8MoeDetI32OvfFlags {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const qs_u32 bits = as_type<qs_u32>(v);
#else
        qs_u32 bits = 0u;
        __builtin_memcpy(&bits, &v, sizeof(bits));
#endif
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float fv = v * ctx.qs__op_route_weights[ctx.row_idx];
        if (fv >= 32.0f || fv <= -32.0f) {
            ctx.qs__op_y_ovf[0] = 1u;
            ctx.qs__op_y_row_ovf[dst >> 5u] |= (1u << (dst & 31u));
        }
        return bits;
    }
};

/// Unbounded deterministic Q31.22 (`DET_I32=2`, zero float atomics) cooperative-tensor scatter-add
/// epilogue (`.store` slot on `NaxInt8MoeCore`, chained after `NaxInt8MoeDetI32OvfFlags`).
/// Matches TurboNAX v1 `DET_I32_MODE == 2` (`TNX_M2_ATOMIC_SCATTER`) bit-for-bit:
///   - `|val| < 32.0f`: `atomic_add(y_acc[off], int(rint(val * 4194304.0f)))`
///   - `|val| >= 32.0f`: splits into `hi = int(trunc(fc * 0.03125f))` and
///     `lo = int(rint((fc - float(hi) * 32.0f) * 4194304.0f))`, accumulating into
///     `y_acc`, `y_hi`, `y_ovf[0] = 1`, and `y_row_ovf[dst_tok >> 5] |= 1 << (dst_tok & 31)`.
struct NaxInt8MoeDetI32ScatterStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_u32 v_bits, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const float raw = as_type<float>(v_bits);
#else
        float raw = 0.0f;
        __builtin_memcpy(&raw, &v_bits, sizeof(raw));
#endif
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float fv = raw * ctx.qs__op_route_weights[ctx.row_idx];
        const qs_u64 off = (qs_u64)dst + (qs_u64)ctx.col_idx;
        if (fv > -32.0f && fv < 32.0f) {
            const float scaled = fv * 4194304.0f;
            const qs_i32 lo = (qs_i32)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
            ctx.qs__op_y_acc[off] += lo;
            return lo;
        }
        const float fc = (fv < -2147483648.0f) ? -2147483648.0f : ((fv > 2147483648.0f) ? 2147483648.0f : fv);
        const qs_i32 hi = (qs_i32)(fc * 0.03125f);
        const float rem = (fc - (float)hi * 32.0f) * 4194304.0f;
        const qs_i32 lo = (qs_i32)(rem >= 0.0f ? (rem + 0.5f) : (rem - 0.5f));
        ctx.qs__op_y_acc[off] += lo;
        ctx.qs__op_y_hi[off] += hi;
        return lo;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void scatter_det_i32_elem(
        QS_CONST_REF(Bindings) b,
        qs_u32 dst_tok,
        size_t off,
        float val
    ) {
        device int* y_acc = reinterpret_cast<device int*>(b.qs__op_y_acc);
        if (metal::abs(val) < 32.0f) {
            atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_int*>(y_acc + off),
                int(metal::rint(val * 4194304.0f)),
                memory_order_relaxed
            );
        } else {
            device int* y_hi = reinterpret_cast<device int*>(b.qs__op_y_hi);
            device uint* y_ovf = reinterpret_cast<device uint*>(b.qs__op_y_ovf);
            device uint* y_row_ovf = reinterpret_cast<device uint*>(b.qs__op_y_row_ovf);
            const float fc = metal::clamp(val, -2147483648.0f, 2147483648.0f);
            const int hi = int(metal::trunc(fc * 0.03125f));
            const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
            atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_int*>(y_acc + off),
                lo,
                memory_order_relaxed
            );
            atomic_fetch_add_explicit(
                reinterpret_cast<device atomic_int*>(y_hi + off),
                hi,
                memory_order_relaxed
            );
            atomic_store_explicit(
                reinterpret_cast<device atomic_uint*>(y_ovf),
                1u,
                memory_order_relaxed
            );
            atomic_fetch_or_explicit(
                reinterpret_cast<device atomic_uint*>(y_row_ovf + (dst_tok >> 5u)),
                1u << (dst_tok & 31u),
                memory_order_relaxed
            );
        }
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op&,
        thread A0&,
        thread B0&,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int row_end,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        if (over) return;
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const int r = (int)(rn_pack[i] >> 8u);
                const int c = (int)(rn_pack[i] & 0xFFu);
                if (r < rows && c < cols) {
                    const qs_u32 sorted_row = (qs_u32)(m0 + r);
                    const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                    const float rw = b.qs__op_route_weights[sorted_row];
                    const float val = acc[i] * rw;
                    const size_t off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                    scatter_det_i32_elem(b, dst_tok, off, val);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const int r = (int)(rn_pack[i] >> 8u);
                    const int c = (int)(rn_pack[i] & 0xFFu);
                    if (r < rows && c < cols) {
                        const qs_u32 sorted_row = (qs_u32)(m0 + r);
                        const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                        const float rw = b.qs__op_route_weights[sorted_row];
                        const float val = acc[i] * rw;
                        const size_t off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                        scatter_det_i32_elem(b, dst_tok, off, val);
                    }
                }
            }
        }
        (void)row_end;
    }
#endif
};

/// Compact overflow-log companion node (`VT_F32 -> VT_U32`) chained ahead of `NaxInt8MoeDet5ScatterStore`
/// so `ovf_idx` (`[262144] u32`) and `ovf_cnt` (`[1] u32`) satisfy strict writable-buffer dtype typing
/// alongside `y_acc` / `ovf_val` (`i32`).
struct NaxInt8MoeDet5OvfLog {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const qs_u32 bits = as_type<qs_u32>(v);
#else
        qs_u32 bits = 0u;
        __builtin_memcpy(&bits, &v, sizeof(bits));
#endif
        (void)ctx;
        return bits;
    }
};

/// Served Qwen4 INT8 prefill compact-log deterministic Q31.22 (`DET_I32=5`, zero float atomics)
/// cooperative-tensor scatter-add epilogue (`.store` slot on `NaxInt8MoeCore`, chained after
/// `NaxInt8MoeDet5OvfLog`). Matches TurboNAX v1 `DET_I32_MODE == 5` (`TNX_M2_ATOMIC_SCATTER`,
/// `25b193e:src/w8a8/hint8_moe_fused.metal:898-925`) bit-for-bit:
///   - Fast-path `simd_any(is_ovf)`: when no lane overflows or is NaN, performs `atomic_add(y_acc, rint(fv * 2^22))`
///   - `over || isnan(fv)`: sets bit 31 (`0x80000000u`) in `ovf_cnt[0]`
///   - `|fv| >= 32.0f`: clamps to `[-2^31, 2^31]`, splits `hi = int(trunc(fc * 2^-5))`,
///     `lo = int(rint((fc - float(hi) * 32.0f) * 2^22))`, adds `lo` to `y_acc[off]`, and appends
///     `(uint(off), hi)` to `(ovf_idx, ovf_val)` at `pos = atomic_fetch_add(ovf_cnt[0], 1u)` when `pos < 262144u`.
struct NaxInt8MoeDet5ScatterStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_u32 v_bits, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        const float raw = as_type<float>(v_bits);
#else
        float raw = 0.0f;
        __builtin_memcpy(&raw, &v_bits, sizeof(raw));
#endif
        const qs_u32 dst = ctx.qs__op_scatter_indices[ctx.row_idx];
        const float fv = raw * ctx.qs__op_route_weights[ctx.row_idx];
        const qs_u64 off = (qs_u64)dst + (qs_u64)ctx.col_idx;
        if (!(fv == fv)) {
            ctx.qs__op_ovf_cnt[0] |= 0x80000000u;
            return 0;
        }
        if (fv > -32.0f && fv < 32.0f) {
            const float scaled = fv * 4194304.0f;
            const qs_i32 lo = (qs_i32)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
            ctx.qs__op_y_acc[off] += lo;
            return lo;
        }
        const float fc = (fv < -2147483648.0f) ? -2147483648.0f : ((fv > 2147483648.0f) ? 2147483648.0f : fv);
        const qs_i32 hi = (qs_i32)(fc * 0.03125f);
        const float rem = (fc - (float)hi * 32.0f) * 4194304.0f;
        const qs_i32 lo = (qs_i32)(rem >= 0.0f ? (rem + 0.5f) : (rem - 0.5f));
        ctx.qs__op_y_acc[off] += lo;
        const qs_u32 pos = ctx.qs__op_ovf_cnt[0]++;
        if (pos < 262144u) {
            ctx.qs__op_ovf_idx[pos] = (qs_u32)off;
            ctx.qs__op_ovf_val[pos] = hi;
        }
        return lo;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void scatter_det5_elem(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float raw_val,
        bool over,
        bool live
    ) {
        device int* y_acc = reinterpret_cast<device int*>(b.qs__op_y_acc);
        device uint* ovf_idx = reinterpret_cast<device uint*>(b.qs__op_ovf_idx);
        device int* ovf_val = reinterpret_cast<device int*>(b.qs__op_ovf_val);
        device uint* ovf_cnt = reinterpret_cast<device uint*>(b.qs__op_ovf_cnt);

        const float fv = live ? raw_val : 0.0f;
        const bool is_ovf = live && (over || !(metal::abs(fv) < 32.0f));
        if (!simd_any(is_ovf)) {
            if (live) {
                atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_int*>(y_acc + off),
                    int(metal::rint(fv * 4194304.0f)),
                    memory_order_relaxed
                );
            }
        } else if (live) {
            if (!is_ovf) {
                atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_int*>(y_acc + off),
                    int(metal::rint(fv * 4194304.0f)),
                    memory_order_relaxed
                );
            } else if (over || metal::isnan(fv)) {
                atomic_fetch_or_explicit(
                    reinterpret_cast<device atomic_uint*>(ovf_cnt),
                    0x80000000u,
                    memory_order_relaxed
                );
            } else {
                const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
                const int hi = int(metal::trunc(fc * 0.03125f));
                const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
                atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_int*>(y_acc + off),
                    lo,
                    memory_order_relaxed
                );
                const uint pos = atomic_fetch_add_explicit(
                    reinterpret_cast<device atomic_uint*>(ovf_cnt),
                    1u,
                    memory_order_relaxed
                );
                if (pos < 262144u) {
                    atomic_store_explicit(
                        reinterpret_cast<device atomic_uint*>(ovf_idx + pos),
                        uint(off),
                        memory_order_relaxed
                    );
                    atomic_store_explicit(
                        reinterpret_cast<device atomic_int*>(ovf_val + pos),
                        hi,
                        memory_order_relaxed
                    );
                }
            }
        }
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op&,
        thread A0&,
        thread B0&,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int row_end,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        // Must invoke scatter_det5_elem uniformly across simdgroup for `simd_any(is_ovf)`.
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const int r = (int)(rn_pack[i] >> 8u);
                const int c = (int)(rn_pack[i] & 0xFFu);
                const bool live = (r < rows && c < cols);
                size_t off = 0u;
                float val = 0.0f;
                if (live) {
                    const qs_u32 sorted_row = (qs_u32)(m0 + r);
                    const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                    const float rw = b.qs__op_route_weights[sorted_row];
                    val = acc[i] * rw;
                    off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                }
                scatter_det5_elem(b, off, val, over, live);
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const bool held = (((hm >> i) & 1ul) != 0ul);
                const int r = (int)(rn_pack[i] >> 8u);
                const int c = (int)(rn_pack[i] & 0xFFu);
                const bool live = held && (r < rows && c < cols);
                size_t off = 0u;
                float val = 0.0f;
                if (live) {
                    const qs_u32 sorted_row = (qs_u32)(m0 + r);
                    const qs_u32 dst_tok = b.qs__op_scatter_indices[sorted_row];
                    const float rw = b.qs__op_route_weights[sorted_row];
                    val = acc[i] * rw;
                    off = (size_t)dst_tok * (size_t)N + (size_t)(n0 + c);
                }
                scatter_det5_elem(b, off, val, over, live);
            }
        }
        (void)row_end;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_i8_moe_held_mask(thread C& c, thread bool& over) {
    QS_STATIC_ASSERT(CAP <= 64, "one bit per cooperative-tensor element");
    over = over || (short(c.get_capacity()) > CAP);
    ulong m = 0ul;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        if (i < short(c.get_capacity()) && c.is_valid_element(i)) {
            m |= (1ul << i);
        }
    }
    return m;
}
#endif

template <typename StoreT>
struct qs_i8_moe_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_i8_moe_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable INT8 MoE Grouped-GEMM NAX Core (`BM=32, BN=64, BK=32, NSG=4`, `<= 10,752B` SRAM).
/// Reads `Binding::Tile`, `Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, and `Binding::store_t`.
/// - Gathers `x_in[token_indices[sorted_row], :]` into double-buffered padded `a_tg` (`3,072B`).
/// - Stages expert weights `expert * N + n0` via `WeightLoader::stage_tgp` (or direct `uint4` copy
///   for `is_direct_tensor` `int8_t` weights) into double-buffered padded `w_tg` (`6,144B`).
/// - Folds per-block scales via `KFold::stage_moe_scales` + `KFold::fold_elem` with `WeightLoader::k_quantum == T::FG`.
/// - Stores grouped `[total_assignments, N]` BF16 via `NaxStoreBf16` (clamped to `row_end`) or
///   accumulates weighted `[num_tokens, N]` f32 via `NaxInt8MoeWeightedScatterStore`.
struct NaxInt8MoeCore {
    template <typename Binding>
    static constexpr qs_u32 eff_sg_b() {
        return (Binding::Tile::COMPTIME_K > 0u &&
                (Binding::Tile::COMPTIME_K / Binding::Tile::FG) < Binding::Tile::SG_B)
            ? (Binding::Tile::COMPTIME_K / Binding::Tile::FG)
            : Binding::Tile::SG_B;
    }

    template <typename Binding>
    static constexpr qs_u32 tgp_bk() {
        return Binding::weight_t::uses_tgp_staging ? Binding::weight_t::tgp_bk : 32u;
    }

    template <typename Binding>
    static constexpr qs_u32 scale_smem_bytes() {
        return Binding::k_fold_t::uses_smem
            ? ((eff_sg_b<Binding>() * (Binding::Tile::BM + (Binding::k_fold_t::uses_w_scales ? Binding::Tile::BN : 0u)) * 4u + 15u) & ~15u)
            : 16u;
    }

    template <typename Binding>
    static constexpr qs_u32 tile_smem_bytes() {
        return ((2u * (Binding::Tile::BM + Binding::Tile::BN) * (tgp_bk<Binding>() + 16u) + 15u) & ~15u);
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return scale_smem_bytes<Binding>() + tile_smem_bytes<Binding>();
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BK, qs_u32 BK_PAD, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_gathered_a(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* a_tg,
        int tid,
        int row_start,
        int m_tile_off,
        int tile_m_len,
        size_t k_offset,
        int K
    ) {
        constexpr qs_u32 CHUNKS_PER_ROW = BK / 16u;
        constexpr qs_u32 TOTAL_CHUNKS = BM * CHUNKS_PER_ROW;
        const device int8_t* x_base = reinterpret_cast<const device int8_t*>(b.qs__op_x_in);
        for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
            const qs_u32 r = c / CHUNKS_PER_ROW;
            const qs_u32 k_ch = c % CHUNKS_PER_ROW;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                a_tg + (size_t)r * (size_t)BK_PAD + (size_t)k_ch * 16u
            );
            if ((int)r < tile_m_len) {
                const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + (int)r];
                const device int8_t* src = x_base + (size_t)src_tok * (size_t)K + k_offset + (size_t)k_ch * 16u;
                *dst = *reinterpret_cast<const device uint4*>(src);
            } else {
                *dst = uint4(0u);
            }
        }
    }

    template <qs_u32 BN, qs_u32 BK, qs_u32 BK_PAD, qs_u32 NT, typename WeightLoader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void stage_expert_w(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        threadgroup int8_t* w_tg,
        int tid,
        int expert_n0,
        int expert_n_end,
        size_t k_offset,
        int K
    ) {
        if constexpr (WeightLoader::uses_tgp_staging) {
            WeightLoader::template stage_tgp<BN, BK, BK_PAD, NT>(
                b, p, w_tg, tid, expert_n0, k_offset, expert_n_end, K
            );
        } else {
            constexpr qs_u32 CHUNKS_PER_ROW = BK / 16u;
            constexpr qs_u32 TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;
            const device int8_t* w_base = WeightLoader::data_ptr(b);
            for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
                const qs_u32 row = c / CHUNKS_PER_ROW;
                const qs_u32 k_ch = c % CHUNKS_PER_ROW;
                const int n_global = expert_n0 + (int)row;
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                    w_tg + (size_t)row * (size_t)BK_PAD + (size_t)k_ch * 16u
                );
                if (n_global < expert_n_end) {
                    const device int8_t* src = w_base + (size_t)n_global * (size_t)K + k_offset + (size_t)k_ch * 16u;
                    *dst = *reinterpret_cast<const device uint4*>(src);
                } else {
                    *dst = uint4(0u);
                }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_i8_moe_unwrap_store<typename Binding::store_t>::type Store;

        QS_STATIC_ASSERT(ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging,
                         "NaxInt8MoeCore requires direct int8 ActLoader");
        QS_STATIC_ASSERT((WeightLoader::is_direct_tensor != WeightLoader::uses_tgp_staging) &&
                             (WeightLoader::k_quantum == T::FG),
                         "NaxInt8MoeCore requires direct or TGP-staged WeightLoader with k_quantum == FG");

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 CAP = (BM * BN) / NT;
        constexpr qs_u32 SG_B = eff_sg_b<Binding>();
        constexpr qs_u32 BK = tgp_bk<Binding>();
        constexpr qs_u32 BK_PAD = BK + 16u;
        constexpr qs_u32 STEPS = FG / BK;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;

        QS_STATIC_ASSERT(BK >= 32u && (BK % 16u) == 0u && (FG % BK) == 0u,
                         "NaxInt8MoeCore requires BK >= 32, multiple of 16, dividing FG");
        QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u,
                         "NaxInt8MoeCore static threadgroup memory must not exceed 16384 bytes");

        const int num_experts = (int)p.qs__op_num_experts;
        const int num_tokens = (int)p.qs__op_num_tokens;
        const int total_assignments = (int)p.qs__op_total_assignments;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (num_experts <= 0 || num_tokens <= 0 || total_assignments <= 0 || N <= 0 || K <= 0) return;
        if ((K % (int)FG) != 0) return;

        const int expert = (int)QS_BLOCK_IDX_Z();
        const int m_tile_off = (int)QS_BLOCK_IDX_Y() * (int)BM;
        const int n0_local = (int)QS_BLOCK_IDX_X() * (int)BN;
        if (expert >= num_experts || n0_local >= N) return;

        const int row_start = (int)b.qs__op_expert_offsets[expert];
        const int row_end = (int)b.qs__op_expert_offsets[expert + 1];
        const int expert_rows = (row_end > row_start) ? (row_end - row_start) : 0;
        if (m_tile_off >= expert_rows) return;

        const int tile_m_len = ((expert_rows - m_tile_off) < (int)BM) ? (expert_rows - m_tile_off) : (int)BM;
        const int tile_n_len = ((N - n0_local) < (int)BN) ? (N - n0_local) : (int)BN;
        const int sorted_m0 = row_start + m_tile_off;
        const int expert_n_base = expert * N;
        const int expert_n_end = (expert + 1) * N;
        const int expert_n0 = expert_n_base + n0_local;
        const int NB = (int)((qs_u32)K / FG);
        const size_t nb_total = (size_t)NB;
        const int tid = (int)(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sw = KFold::uses_w_scales ? (sx + SG_B * BM) : sx;
        threadgroup int8_t* a_tg0 = reinterpret_cast<threadgroup int8_t*>(smem + scale_smem_bytes<Binding>());
        threadgroup int8_t* a_tg1 = a_tg0 + (BM * BK_PAD);
        threadgroup int8_t* w_tg0 = a_tg1 + (BM * BK_PAD);
        threadgroup int8_t* w_tg1 = w_tg0 + (BN * BK_PAD);

        using a_tgp_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, (int)BK, (int)BM>, metal::tensor_inline>;
        using b_tgp_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, (int)BK, (int)BN>, metal::tensor_inline>;
        constexpr auto desc_m = matmul2d_descriptor((int)BM, (int)BN, (int)BK, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = matmul2d_descriptor((int)BM, (int)BN, (int)BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_m, execution_simdgroups<(int)NSG>> op_m;
        matmul2d<desc_a, execution_simdgroups<(int)NSG>> op_a;

        a_tgp_tensor a0(a_tg0, metal::extents<int, (int)BK, (int)BM>(), metal::array<int, 2>({1, (int)BK_PAD}));
        b_tgp_tensor b0(w_tg0, metal::extents<int, (int)BK, (int)BN>(), metal::array<int, 2>({1, (int)BK_PAD}));
        auto c0 = op_m.template get_destination_cooperative_tensor<a_tgp_tensor, b_tgp_tensor, int32_t>();

        bool over = false;
        const ulong hm = qs_i8_moe_held_mask<(int)CAP>(c0, over);
        const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
        const bool all_held = (hm == full_mask);

        float acc[CAP];
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < CAP; ++i) acc[i] = 0.0f;

        ushort rn_pack[CAP];
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < CAP; ++i) rn_pack[i] = 0u;
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const auto ids = c0.get_multidimensional_index(i);
                rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto ids = c0.get_multidimensional_index(i);
                    rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
                }
            }
        }

        if (NB > 0) {
            if constexpr (KFold::uses_smem) {
                const int cnt0 = ((int)SG_B < NB) ? (int)SG_B : NB;
                KFold::template stage_moe_scales<BM, BN, SG_B, NT>(
                    b, num_tokens, N, nb_total, expert, row_start, m_tile_off, tile_m_len, n0_local, sx, sw, tid, 0, cnt0
                );
            }
            stage_gathered_a<BM, BK, BK_PAD, NT>(b, a_tg0, tid, row_start, m_tile_off, tile_m_len, 0ul, K);
            stage_expert_w<BN, BK, BK_PAD, NT, WeightLoader>(b, p, w_tg0, tid, expert_n0, expert_n_end, 0ul, K);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int stage_idx = 0;
            for (int g0 = 0; g0 < NB; g0 += (int)SG_B) {
                const int cnt = ((NB - g0) < (int)SG_B) ? (NB - g0) : (int)SG_B;
                if constexpr (KFold::uses_smem) {
                    if (g0 > 0) {
                        KFold::template stage_moe_scales<BM, BN, SG_B, NT>(
                            b, num_tokens, N, nb_total, expert, row_start, m_tile_off, tile_m_len, n0_local, sx, sw, tid, g0, cnt
                        );
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                for (int blk = 0; blk < cnt; ++blk) {
                    const int g = g0 + blk;
                    for (qs_u32 s = 0u; s < STEPS; ++s) {
                        const int cur = stage_idx & 1;
                        const int nxt = cur ^ 1;
                        threadgroup int8_t* a_cur = (cur == 0) ? a_tg0 : a_tg1;
                        threadgroup int8_t* w_cur = (cur == 0) ? w_tg0 : w_tg1;
                        threadgroup int8_t* a_nxt = (nxt == 0) ? a_tg0 : a_tg1;
                        threadgroup int8_t* w_nxt = (nxt == 0) ? w_tg0 : w_tg1;

                        const bool has_next = (s + 1u < STEPS) || (g + 1 < NB);
                        if (has_next) {
                            const int ng = (s + 1u < STEPS) ? g : (g + 1);
                            const qs_u32 ns = (s + 1u < STEPS) ? (s + 1u) : 0u;
                            const size_t k_nxt = (size_t)ng * (size_t)FG + (size_t)ns * (size_t)BK;
                            stage_gathered_a<BM, BK, BK_PAD, NT>(b, a_nxt, tid, row_start, m_tile_off, tile_m_len, k_nxt, K);
                            stage_expert_w<BN, BK, BK_PAD, NT, WeightLoader>(b, p, w_nxt, tid, expert_n0, expert_n_end, k_nxt, K);
                        }

                        a_tgp_tensor ta(a_cur, metal::extents<int, (int)BK, (int)BM>(), metal::array<int, 2>({1, (int)BK_PAD}));
                        b_tgp_tensor tb(w_cur, metal::extents<int, (int)BK, (int)BN>(), metal::array<int, 2>({1, (int)BK_PAD}));
                        if (s == 0u) {
                            op_m.run(ta, tb, c0);
                        } else {
                            op_a.run(ta, tb, c0);
                        }

                        if (has_next) {
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                        ++stage_idx;
                    }

                    const threadgroup float* sxb = sx + (size_t)blk * (size_t)BM;
                    const threadgroup float* swb = sw + (size_t)blk * (size_t)BN;
                    if (all_held) {
#pragma clang loop unroll(full)
                        for (short i = 0; i < (short)CAP; ++i) {
                            const int r = (int)(rn_pack[i] >> 8u);
                            const int n = (int)(rn_pack[i] & 0xFFu);
                            acc[i] = KFold::fold_elem(acc[i], (float)c0[i], sxb, swb, r, n);
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (short i = 0; i < (short)CAP; ++i) {
                            if (((hm >> i) & 1ul) != 0ul) {
                                const int r = (int)(rn_pack[i] >> 8u);
                                const int n = (int)(rn_pack[i] & 0xFFu);
                                acc[i] = KFold::fold_elem(acc[i], (float)c0[i], sxb, swb, r, n);
                            }
                        }
                    }
                }
                if constexpr (KFold::uses_smem) {
                    if (g0 + (int)SG_B < NB) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        Store::template store_tile<BM, BN, CAP>(
            op_m, a0, b0, acc, rn_pack, hm, all_held, over, b, row_end, N, sorted_m0, n0_local, tile_m_len, tile_n_len, 0
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
