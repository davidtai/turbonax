// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Commit Pool+Tail Core (`QsaCommitPoolTailCore`) and hooks.
//
// Fuses the 7-barrier QSA block-pool compression + tail update chain into 1 dispatch per layer:
//   concat(raw_tail[0..t_len), k_raw[0..n_rows))
//     -> 4-row f32 mean -> bf16 (`qs_reduce_small_float_impl` R=4 order)
//     -> RMSNorm(idx_k_norm, eps) (`qs_rms_norm_bf16` H=128 exact 16-lane fma reduction tree)
//     -> NeoX partial RoPE(dims=64, pos=pos_base + (nb_cached + b)*4) (`qs_rope_mlx_bf16`)
//     -> store k_pool[nb_cached + b]  (0 <= b < n_new_clamped)
//     +  in-place update raw_tail[0..rem) on TG 0 (race-free: reads old raw_tail before write).
//
// Decomposed 3-stage KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t` mid      (`QsaCommitPoolLoader`): loads 4 rows from (raw_tail, k_raw) -> bf16 mean
//   2. `Binding::in_t` epilogue (`QsaCommitRmsNormRope64Hook`): exact RMSNorm(128) + MLX RoPE(64)
//   3. `Binding::store_t`       (`QsaCommitPoolTailStore`): writes k_pool[nb_cached + b] + in-place raw_tail
//
// Grid: `(max(n_new_clamped, 1), 1, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup).
// Zero threadgroup memory, zero stack allocas, `.mlx_safe`, 8-byte coalesced `uint2` accesses.

#ifndef QS_QSA_COMMIT_POOL_TAIL_CORE_QKH_HPP
#define QS_QSA_COMMIT_POOL_TAIL_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_QSA_IDX_DIM
#error "TNX_QSA_IDX_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_RATIO_SERVED
#error "TNX_QSA_RATIO_SERVED must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_IDX_DIM == 128, "QsaCommitPoolTailCore requires IDX_DIM == 128 (4 elems/lane)");
static_assert(TNX_QSA_RATIO_SERVED == 4, "QsaCommitPoolTailCore requires RATIO == 4");

namespace qs_hooks {

struct QsaCommitPoolLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kIdxDim = TNX_QSA_IDX_DIM;
    QS_STATIC_CONSTEXPR qs_u32 kRatio = TNX_QSA_RATIO_SERVED;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k_raw[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadMean4(
        QS_CONST_REF(Bindings) b,
        uint blk,
        uint lane,
        uint t_len
    ) {
        const device metal::uint2* kraw_u2 = reinterpret_cast<const device metal::uint2*>(b.qs__op_k_raw);
        const device metal::uint2* tail_u2 = reinterpret_cast<const device metal::uint2*>(b.qs__op_raw_tail);

        metal::float4 v0;
        metal::float4 v1;
        metal::float4 v2;
        metal::float4 v3;
        if (blk == 0u && t_len > 0u) {
            const metal::uint2 r0 = tail_u2[(size_t)lane];
            const metal::uint2 r1 = (1u < t_len)
                ? tail_u2[32ul + (size_t)lane]
                : kraw_u2[(size_t)(1u - t_len) * 32ul + (size_t)lane];
            const metal::uint2 r2 = (2u < t_len)
                ? tail_u2[64ul + (size_t)lane]
                : kraw_u2[(size_t)(2u - t_len) * 32ul + (size_t)lane];
            const metal::uint2 r3 = kraw_u2[(size_t)(3u - t_len) * 32ul + (size_t)lane];
            v0 = metal::float4(as_type<metal::vec<bfloat, 4>>(r0));
            v1 = metal::float4(as_type<metal::vec<bfloat, 4>>(r1));
            v2 = metal::float4(as_type<metal::vec<bfloat, 4>>(r2));
            v3 = metal::float4(as_type<metal::vec<bfloat, 4>>(r3));
        } else {
            const size_t base_row = (size_t)blk * 4ul - (size_t)t_len;
            const metal::uint2 r0 = kraw_u2[(base_row + 0ul) * 32ul + (size_t)lane];
            const metal::uint2 r1 = kraw_u2[(base_row + 1ul) * 32ul + (size_t)lane];
            const metal::uint2 r2 = kraw_u2[(base_row + 2ul) * 32ul + (size_t)lane];
            const metal::uint2 r3 = kraw_u2[(base_row + 3ul) * 32ul + (size_t)lane];
            v0 = metal::float4(as_type<metal::vec<bfloat, 4>>(r0));
            v1 = metal::float4(as_type<metal::vec<bfloat, 4>>(r1));
            v2 = metal::float4(as_type<metal::vec<bfloat, 4>>(r2));
            v3 = metal::float4(as_type<metal::vec<bfloat, 4>>(r3));
        }

        // Exact `qs_reduce_small_float_impl` R=4 order: `(((v0 + v1) + v2) + v3) / 4.0f` -> bf16.
        const metal::float4 mean_f32 = (((v0 + v1) + v2) + v3) / 4.0f;
        return metal::vec<bfloat, 4>(mean_f32);
    }
#endif
};

/// `.in.epilogue` hook performing exact `qs_rms_norm_bf16` (H=128, `.mlx_safe`) and
/// exact `qs_rope_mlx_bf16` (`dims=64`, `traditional=false`, `pos = pos_base + (nb_cached + blk) * 4`).
struct QsaCommitRmsNormRope64Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * qs_bf16_to_f32(ctx.qs__op_idx_k_norm[(size_t)ctx.col_idx & 127u]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::uint2 transform4(
        QS_CONST_REF(Bindings) b,
        uint blk,
        uint lane,
        uint nb_cached,
        uint pos_base,
        float eps,
        float log2_base,
        metal::vec<bfloat, 4> mean_bf
    ) {
        // Exact `qs_rms_norm_bf16` (H=128, h_v8=16):
        // Even lane `2*k` holds `x0 = mean[8k..8k+3]`; odd lane `2*k+1` holds `x1 = mean[8k+4..8k+7]`.
        const metal::float4 x_self = metal::float4(mean_bf);
        const metal::float4 x_pair = metal::float4(
            metal::simd_shuffle_down(x_self.x, 1u),
            metal::simd_shuffle_down(x_self.y, 1u),
            metal::simd_shuffle_down(x_self.z, 1u),
            metal::simd_shuffle_down(x_self.w, 1u));

        float pair_sq = 0.0f;
        if ((lane & 1u) == 0u) {
            metal::float4 sq = x_self * x_self;
            sq = metal::fma(x_pair, x_pair, sq);
            pair_sq = (sq.x + sq.y) + (sq.z + sq.w);
        }

        // Pack the 16 pair sums into lanes `0..15` (lanes `16..31` = 0.0f) so `simd_sum`
        // executes the identical butterfly tree as `qs_rms_norm_bf16`.
        const float shuffled_sq = metal::simd_shuffle(pair_sq, (lane & 15u) * 2u);
        const float lane_sq = (lane < 16u) ? shuffled_sq : 0.0f;
        const float total_sq = metal::simd_sum(lane_sq);
        const float inv_rms = metal::rsqrt(total_sq / 128.0f + eps);

        const device metal::uint2* norm_u2 = reinterpret_cast<const device metal::uint2*>(b.qs__op_idx_k_norm);
        const metal::float4 w = metal::float4(as_type<metal::vec<bfloat, 4>>(norm_u2[(size_t)lane]));
        const metal::vec<bfloat, 4> n_bf = metal::vec<bfloat, 4>(x_self * inv_rms * w);
        const metal::uint2 n_u2 = as_type<metal::uint2>(n_bf);

        // Exact `qs_rope_mlx_bf16` (`dims=64`, `traditional=false`, `half_d=32`):
        // Lanes `0..7` hold cols `0..31`; lanes `8..15` hold cols `32..63`; lanes `16..31` pass through.
        // Call `simd_shuffle_xor` uniformly across all 32 lanes before branching.
        const metal::uint2 peer_u2 = metal::uint2(
            metal::simd_shuffle_xor(n_u2.x, 8u),
            metal::simd_shuffle_xor(n_u2.y, 8u));

        metal::uint2 out_u2 = n_u2;
        if (lane < 16u) {
            const bool is_lo = (lane < 8u);
            const metal::float4 x_lo = metal::float4(as_type<metal::vec<bfloat, 4>>(is_lo ? n_u2 : peer_u2));
            const metal::float4 x_hi = metal::float4(as_type<metal::vec<bfloat, 4>>(is_lo ? peer_u2 : n_u2));
            const float pos = float(pos_base + (nb_cached + blk) * 4u);
            const uint i_base = (lane & 7u) * 4u;

            const float th0 = pos * metal::exp2(-(float(i_base + 0u) / 32.0f) * log2_base);
            const float th1 = pos * metal::exp2(-(float(i_base + 1u) / 32.0f) * log2_base);
            const float th2 = pos * metal::exp2(-(float(i_base + 2u) / 32.0f) * log2_base);
            const float th3 = pos * metal::exp2(-(float(i_base + 3u) / 32.0f) * log2_base);

            const float c0 = metal::fast::cos(th0);
            const float s0 = metal::fast::sin(th0);
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float c2 = metal::fast::cos(th2);
            const float s2 = metal::fast::sin(th2);
            const float c3 = metal::fast::cos(th3);
            const float s3 = metal::fast::sin(th3);

            metal::vec<bfloat, 4> rot_bf;
            if (is_lo) {
                rot_bf = metal::vec<bfloat, 4>(
                    bfloat(x_lo.x * c0 - x_hi.x * s0),
                    bfloat(x_lo.y * c1 - x_hi.y * s1),
                    bfloat(x_lo.z * c2 - x_hi.z * s2),
                    bfloat(x_lo.w * c3 - x_hi.w * s3));
            } else {
                rot_bf = metal::vec<bfloat, 4>(
                    bfloat(x_lo.x * s0 + x_hi.x * c0),
                    bfloat(x_lo.y * s1 + x_hi.y * c1),
                    bfloat(x_lo.z * s2 + x_hi.z * c2),
                    bfloat(x_lo.w * s3 + x_hi.w * c3));
            }
            out_u2 = as_type<metal::uint2>(rot_bf);
        }
        return out_u2;
    }
#endif
};

struct QsaCommitPoolTailStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_k_pool[(size_t)ctx.col_idx] = out;
        ctx.qs__op_raw_tail[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePool4(
        QS_CONST_REF(Bindings) b,
        uint blk,
        uint lane,
        uint nb_cached,
        metal::uint2 out_u2
    ) {
        device metal::uint2* pool_u2 = reinterpret_cast<device metal::uint2*>(b.qs__op_k_pool);
        pool_u2[(size_t)(nb_cached + blk) * 32ul + (size_t)lane] = out_u2;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeTail4(
        QS_CONST_REF(Bindings) b,
        uint lane,
        uint n_rows,
        uint t_len,
        uint n_new,
        uint rem
    ) {
        const device metal::uint2* kraw_u2 = reinterpret_cast<const device metal::uint2*>(b.qs__op_k_raw);
        device metal::uint2* tail_u2 = reinterpret_cast<device metal::uint2*>(b.qs__op_raw_tail);
        if (n_new == 0u) {
            // Tail-only append: preserve raw_tail[0..t_len), write k_raw[0..n_rows) -> raw_tail[t_len..rem).
            for (uint r = 0u; r < n_rows; ++r) {
                tail_u2[(size_t)(t_len + r) * 32ul + (size_t)lane] = kraw_u2[(size_t)r * 32ul + (size_t)lane];
            }
        } else {
            // At least one full block formed: trailing rows live in k_raw[n_new*4 - t_len .. n_rows).
            const size_t src_row0 = (size_t)n_new * 4ul - (size_t)t_len;
            for (uint r = 0u; r < rem; ++r) {
                tail_u2[(size_t)r * 32ul + (size_t)lane] = kraw_u2[(src_row0 + (size_t)r) * 32ul + (size_t)lane];
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_qsa_commit_pool_tail_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QsaCommitRmsNormRope64Hook norm_rope_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_qsa_commit_pool_tail_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi norm_rope_t;
};

struct QsaCommitPoolTailCore {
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
        typedef typename qs_qsa_commit_pool_tail_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_qsa_commit_pool_tail_unwrap_in<typename Binding::in_t>::norm_rope_t NormRope;
        typedef typename Binding::store_t Store;

        const uint blk = QS_BLOCK_IDX_X();
        const uint lane = QS_HW_LANE_ID();
        const uint n_new_clamped = p.qs__op_n_new_clamped;

        if (blk < n_new_clamped) {
            const metal::vec<bfloat, 4> mean_bf = Loader::loadMean4(b, blk, lane, p.qs__op_t_len);
            const metal::uint2 out_u2 = NormRope::transform4(
                b, blk, lane, p.qs__op_nb_cached, p.qs__op_pos_base, p.qs__op_eps, p.qs__op_log2_base, mean_bf);
            Store::storePool4(b, blk, lane, p.qs__op_nb_cached, out_u2);
        }

        if (blk == 0u && p.qs__op_rem > 0u) {
            // Ensure all lanes in TG 0 have finished reading old `raw_tail` before writing new `raw_tail`.
            metal::simdgroup_barrier(metal::mem_flags::mem_device);
            Store::storeTail4(b, lane, p.qs__op_n_rows, p.qs__op_t_len, p.qs__op_n_new, p.qs__op_rem);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_COMMIT_POOL_TAIL_CORE_QKH_HPP
