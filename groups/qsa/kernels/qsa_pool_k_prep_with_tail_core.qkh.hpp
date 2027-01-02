// SPDX-License-Identifier: Apache-2.0
// Unified Apple Metal 4.0 QSA Pooled-Key Prep + In-Place Raw Tail Update Core
// (`QsaPoolKPrepWithTailCore`).
//
// Fuses the 3-wave QSA pool-K commit sequence across ALL 3 packs (HINT8, HINT4L, oQ4e):
//   Wave 2a `concatAxis2(raw_tail[0..t_len], k_raw[0..k_commit] -> cat_buf)` + barrier
//   Wave C  `PoolKPrepCore(cat_buf, norm_w -> k_pool[nb_cached .. nb_cached + n_blocks])`
//   Wave D  `copyStrided(cat_buf[n_blocks*ratio ..], raw_tail[0..rem])`
// into ONE single zero-SMEM, zero-barrier, zero-alloca, zero-scratch launch (`-10..-20 disp`/step)!
//
// In-place WAR-hazard safety for `raw_tail` (`buffer_rw`):
//   - When `n_blocks == 0` (`t_len + k_commit < ratio`): TG 0 SG 0 appends `k_raw[0..k_commit)` into
//     `raw_tail[t_len .. t_len + k_commit)` without touching `raw_tail[0..t_len)`.
//   - When `n_blocks >= 1`: ONLY block `b_idx == 0` (owned by TG 0 SG 0) reads `raw_tail[0..t_len)`.
//     Every block `b_idx >= 1` reads strictly from `k_raw`. TG 0 SG 0 completes block 0's read of
//     `raw_tail[0..t_len)`, writes `k_pool[nb_cached]`, and THEN sequentially overwrites
//     `raw_tail[0..rem)` from `k_raw[n_blocks*ratio - t_len ..]` -> 100% race-free in-place!
//
// Grid: `(max(1, n_blocks), 1, 1)`, TG: `(32, 1, 1)` (1 SG = 32 lanes, 1 block per TG; zero wasted SGs, `unified_tgs >= main_tgs`).
// Many requests (`QsaPoolKPrepWithTailRequestsLoader`): grid `(max(1, most blocks of a request), requests, 1)`. The
// launch form is that of `QSA_KERNEL == 42` (v1 `tnx_qsa_pool_commit_tails_blocks`); the arithmetic is the one above.
// Matches exact H=128 vec8 RMSNorm reduction tree + NeoX RoPE (`rope_dims in {0, 64, 128}`).

#ifndef QS_QSA_POOL_K_PREP_WITH_TAIL_CORE_QKH_HPP
#define QS_QSA_POOL_K_PREP_WITH_TAIL_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "common/request_table.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int tnx_fc_qsa_pk_ratio    [[function_constant(0)]];
constant int tnx_fc_qsa_pk_rope_dims [[function_constant(1)]];
#endif

namespace qs_hooks {

struct QsaPoolKPrepWithTailLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool device_k_commit = false;
    QS_STATIC_CONSTEXPR bool request_table = false;
    QS_STATIC_CONSTEXPR bool uses_angle_table = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k_raw[(size_t)ctx.col_idx]);
    }
};

struct QsaPoolKPrepWithTailAnglesLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool device_k_commit = false;
    QS_STATIC_CONSTEXPR bool request_table = false;
    QS_STATIC_CONSTEXPR bool uses_angle_table = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k_raw[(size_t)ctx.col_idx]);
    }
};

struct QsaPoolKPrepWithTailDynLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool device_k_commit = true;
    QS_STATIC_CONSTEXPR bool request_table = false;
    QS_STATIC_CONSTEXPR bool uses_angle_table = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k_raw[(size_t)ctx.col_idx]);
    }
};

// Many requests in one launch: `grid.y` picks a line of the request table, `place` picks its slices of the pools,
// and `path` names the accepted rows (`k_commit` comes from the device, as in the Dyn loader).
struct QsaPoolKPrepWithTailRequestsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool device_k_commit = true;
    QS_STATIC_CONSTEXPR bool request_table = true;
    QS_STATIC_CONSTEXPR bool uses_angle_table = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_k_raw[(size_t)ctx.col_idx]);
    }
};

struct QsaPoolKPrepWithTailStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 bv = qs_f32_to_bf16_rne(v);
        ctx.qs__op_k_pool[(size_t)ctx.col_idx] = bv;
        return bv;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaPoolKPrepWithTailCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // What differs between one request (`Params`) and many (`r`, a line of the request table).
    template <typename Binding, typename Params>
    static QS_DEVICE QS_FORCEINLINE uint tail_len(QS_PARAM_REF(Params) p, thread const ::tnx_requests::Request& r, uint ratio) {
        if constexpr (Binding::in_t::request_table) {
            return r.pos % ratio;
        } else {
            return p.qs__op_t_len;
        }
    }

    template <typename Binding, typename Params>
    static QS_DEVICE QS_FORCEINLINE uint blocks_before(QS_PARAM_REF(Params) p, thread const ::tnx_requests::Request& r, uint ratio) {
        if constexpr (Binding::in_t::request_table) {
            return r.pos / ratio;
        } else {
            return p.qs__op_nb_cached;
        }
    }

    template <typename Binding, typename Params>
    static QS_DEVICE QS_FORCEINLINE uint first_position(QS_PARAM_REF(Params) p) {
        if constexpr (Binding::in_t::request_table) {
            return 0u;
        } else {
            return p.qs__op_pos_base;
        }
    }

    /// Offset of accepted raw key row `j` in `k_raw`.
    template <typename Binding, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE size_t accepted_row(QS_CONST_REF(Bindings) b, thread const ::tnx_requests::Request& r, uint j) {
        if constexpr (Binding::in_t::request_table) {
            return size_t(::tnx_requests::path_row(b.qs__op_path, r, j)) * 128ul;
        } else {
            return size_t(j) * 128ul;
        }
    }

    template <typename Binding, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_virtual_elem(
        QS_CONST_REF(Bindings) b,
        thread const ::tnx_requests::Request& req,
        const device bfloat* raw_tail,
        const device bfloat* k_raw,
        uint v_row,
        uint t_len,
        uint col
    ) {
        if (v_row < t_len) {
            return float(raw_tail[size_t(v_row) * 128ul + size_t(col)]);
        }
        return float(k_raw[accepted_row<Binding>(b, req, v_row - t_len) + size_t(col)]);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const uint lane = QS_HW_LANE_ID();
        const uint b_idx = QS_BLOCK_IDX_X();

        const uint ratio = uint(tnx_fc_qsa_pk_ratio);
        const uint rope_dims = uint(tnx_fc_qsa_pk_rope_dims);
        ::tnx_requests::Request req;
        if constexpr (Binding::in_t::request_table) {
            req = ::tnx_requests::load_request(b.qs__op_requests, QS_BLOCK_IDX_Y());
        }
        const uint t_len = tail_len<Binding>(p, req, ratio);
        uint k_commit;
        uint n_blocks_raw;
        uint n_blocks;
        uint rem;
        if constexpr (Binding::in_t::request_table) {
            k_commit = ::tnx_requests::accepted(b.qs__op_acc_lens, QS_BLOCK_IDX_Y(), req.rows);
            if (k_commit == 0u) return;
            const uint cat_len = t_len + k_commit;
            n_blocks_raw = cat_len / ratio;
            n_blocks = n_blocks_raw; // The host refuses a request whose blocks do not fit its place.
            rem = cat_len - n_blocks_raw * ratio;
        } else if constexpr (Binding::in_t::device_k_commit) {
            const int kc_raw = b.qs__op_n_path[0];
            if (kc_raw <= 0) return;
            const uint kc_u = uint(kc_raw);
            k_commit = (kc_u < p.qs__op_active_len) ? kc_u : p.qs__op_active_len;
            const uint cat_len = t_len + k_commit;
            n_blocks_raw = cat_len / ratio;
            const uint pool_cap = p.qs__op_pool_cap;
            const uint avail_pool = (p.qs__op_nb_cached < pool_cap) ? (pool_cap - p.qs__op_nb_cached) : 0u;
            n_blocks = (n_blocks_raw < avail_pool) ? n_blocks_raw : avail_pool;
            rem = cat_len - n_blocks_raw * ratio;
        } else {
            k_commit = p.qs__op_k_commit;
            n_blocks_raw = p.qs__op_n_blocks;
            n_blocks = n_blocks_raw;
            rem = p.qs__op_rem;
        }

        device bfloat* raw_tail = reinterpret_cast<device bfloat*>(b.qs__op_raw_tail);
        const device bfloat* k_raw = reinterpret_cast<const device bfloat*>(b.qs__op_k_raw);
        if constexpr (Binding::in_t::request_table) {
            raw_tail += size_t(req.place) * size_t(p.qs__op_tail_cap) * 128ul;
            k_raw += size_t(req.row0) * 128ul;
        }

        // Tail-only path (`n_blocks_raw == 0`): only TG 0 SG 0 appends `k_raw[0..k_commit)` to `raw_tail[t_len..)`.
        if (n_blocks_raw == 0u) {
            if (b_idx == 0u) {
                for (uint r = 0u; r < k_commit; ++r) {
                    const size_t src_row = accepted_row<Binding>(b, req, r);
                    const size_t dst_row = size_t(t_len + r) * 128ul;
                    raw_tail[dst_row + size_t(lane + 0u)] = k_raw[src_row + size_t(lane + 0u)];
                    raw_tail[dst_row + size_t(lane + 32u)] = k_raw[src_row + size_t(lane + 32u)];
                    raw_tail[dst_row + size_t(lane + 64u)] = k_raw[src_row + size_t(lane + 64u)];
                    raw_tail[dst_row + size_t(lane + 96u)] = k_raw[src_row + size_t(lane + 96u)];
                }
            }
            return;
        }

        if constexpr (!Binding::in_t::device_k_commit) {
            if (b_idx >= n_blocks) return;
        }

        if (!Binding::in_t::device_k_commit || b_idx < n_blocks) {
            // 1. Block mean over virtual concatenated `[raw_tail[0..t_len), k_raw[0..k_commit))` with BF16 round.
            const uint base_vrow = b_idx * ratio;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint r = 0u; r < ratio; ++r) {
                const uint v_row = base_vrow + r;
                s0 += load_virtual_elem<Binding>(b, req, raw_tail, k_raw, v_row, t_len, lane + 0u);
                s1 += load_virtual_elem<Binding>(b, req, raw_tail, k_raw, v_row, t_len, lane + 32u);
                s2 += load_virtual_elem<Binding>(b, req, raw_tail, k_raw, v_row, t_len, lane + 64u);
                s3 += load_virtual_elem<Binding>(b, req, raw_tail, k_raw, v_row, t_len, lane + 96u);
            }
            const float inv_ratio = 1.0f / float(ratio);
            float v0 = float(bfloat(s0 * inv_ratio));
            float v1 = float(bfloat(s1 * inv_ratio));
            float v2 = float(bfloat(s2 * inv_ratio));
            float v3 = float(bfloat(s3 * inv_ratio));

            // 2. Exact H=128 vec8-grouped RMSNorm reduction tree (0-ULP match to `PoolKPrepCore`).
            const float v0_hi = metal::simd_shuffle_down(v0, 4u);
            const float v1_hi = metal::simd_shuffle_down(v1, 4u);
            const float v2_hi = metal::simd_shuffle_down(v2, 4u);
            const float v3_hi = metal::simd_shuffle_down(v3, 4u);
            float sq0 = metal::fma(v0_hi, v0_hi, v0 * v0);
            float sq1 = metal::fma(v1_hi, v1_hi, v1 * v1);
            float sq2 = metal::fma(v2_hi, v2_hi, v2 * v2);
            float sq3 = metal::fma(v3_hi, v3_hi, v3 * v3);
            sq0 = sq0 + metal::simd_shuffle_down(sq0, 1u);
            sq1 = sq1 + metal::simd_shuffle_down(sq1, 1u);
            sq2 = sq2 + metal::simd_shuffle_down(sq2, 1u);
            sq3 = sq3 + metal::simd_shuffle_down(sq3, 1u);
            sq0 = sq0 + metal::simd_shuffle_down(sq0, 2u);
            sq1 = sq1 + metal::simd_shuffle_down(sq1, 2u);
            sq2 = sq2 + metal::simd_shuffle_down(sq2, 2u);
            sq3 = sq3 + metal::simd_shuffle_down(sq3, 2u);
            const ushort src_lane = ushort((lane & 3u) << 3u);
            const float g0 = metal::simd_shuffle(sq0, src_lane);
            const float g1 = metal::simd_shuffle(sq1, src_lane);
            const float g2 = metal::simd_shuffle(sq2, src_lane);
            const float g3 = metal::simd_shuffle(sq3, src_lane);
            const uint quad = lane >> 2u;
            const float lane_ss = (quad == 0u) ? g0 : ((quad == 1u) ? g1 : ((quad == 2u) ? g2 : ((quad == 3u) ? g3 : 0.0f)));
            const float eps = as_type<float>(p.qs__op_eps_bits);
            const float ss = metal::simd_sum(lane_ss);
            const float inv_rms = metal::rsqrt(ss / 128.0f + eps);

            const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
            v0 = float(bfloat((v0 * inv_rms) * float(norm_w[lane + 0u])));
            v1 = float(bfloat((v1 * inv_rms) * float(norm_w[lane + 32u])));
            v2 = float(bfloat((v2 * inv_rms) * float(norm_w[lane + 64u])));
            v3 = float(bfloat((v3 * inv_rms) * float(norm_w[lane + 96u])));

            // 3. NeoX RoPE (precomputed per-block angle table or 1D `pos = pos_base + (nb_cached + b_idx) * ratio`).
            if constexpr (Binding::in_t::uses_angle_table) {
                if (rope_dims == 64u) {
                    const device float* arow = b.qs__op_angles + size_t(b_idx) * 64ul;
                    const float cs = arow[lane];
                    const float sn = arow[32u + lane];
                    const float r0 = v0 * cs - v1 * sn;
                    const float r1 = v0 * sn + v1 * cs;
                    v0 = r0;
                    v1 = r1;
                }
            } else {
                const float log2_base = as_type<float>(p.qs__op_log2_base_bits);
                const float pos = float(first_position<Binding>(p) + (blocks_before<Binding>(p, req, ratio) + b_idx) * ratio);
                if (rope_dims == 64u) {
                    const float d_f = float(lane) / 32.0f;
                    const float inv_freq = metal::exp2(-d_f * log2_base);
                    const float th = pos * inv_freq;
                    const float cs = metal::fast::cos(th);
                    const float sn = metal::fast::sin(th);
                    const float r0 = v0 * cs - v1 * sn;
                    const float r1 = v0 * sn + v1 * cs;
                    v0 = r0;
                    v1 = r1;
                } else if (rope_dims == 128u) {
                    const float d_f0 = float(lane) / 64.0f;
                    const float inv_f0 = metal::exp2(-d_f0 * log2_base);
                    const float th0 = pos * inv_f0;
                    const float cs0 = metal::fast::cos(th0);
                    const float sn0 = metal::fast::sin(th0);
                    const float r0 = v0 * cs0 - v2 * sn0;
                    const float r2 = v0 * sn0 + v2 * cs0;
                    v0 = r0;
                    v2 = r2;

                    const float d_f1 = float(lane + 32u) / 64.0f;
                    const float inv_f1 = metal::exp2(-d_f1 * log2_base);
                    const float th1 = pos * inv_f1;
                    const float cs1 = metal::fast::cos(th1);
                    const float sn1 = metal::fast::sin(th1);
                    const float r1 = v1 * cs1 - v3 * sn1;
                    const float r3 = v1 * sn1 + v3 * cs1;
                    v1 = r1;
                    v3 = r3;
                }
            }

            // 4. Direct BF16 store into `k_pool[nb_cached + b_idx, 0..127]`.
            device bfloat* k_pool = reinterpret_cast<device bfloat*>(b.qs__op_k_pool);
            if constexpr (Binding::in_t::request_table) {
                k_pool += size_t(req.place) * size_t(p.qs__op_pool_cap) * 128ul;
            }
            const size_t dst_off = size_t(blocks_before<Binding>(p, req, ratio) + b_idx) * 128ul;
            k_pool[dst_off + size_t(lane + 0u)] = bfloat(v0);
            k_pool[dst_off + size_t(lane + 32u)] = bfloat(v1);
            k_pool[dst_off + size_t(lane + 64u)] = bfloat(v2);
            k_pool[dst_off + size_t(lane + 96u)] = bfloat(v3);
        }

        // 5. In-place `raw_tail[0..rem)` update on TG 0 SG 0 AFTER block 0 finished reading `raw_tail[0..t_len)`.
        //    Since `n_blocks_raw >= 1` and `t_len < ratio`, `n_blocks_raw * ratio - t_len >= 1`, so all new tail
        //    rows come strictly from `k_raw` with zero WAR hazard.
        if (b_idx == 0u && rem > 0u) {
            const uint rem_k_start = n_blocks_raw * ratio - t_len;
            for (uint r = 0u; r < rem; ++r) {
                const size_t src_row = accepted_row<Binding>(b, req, rem_k_start + r);
                const size_t dst_row = size_t(r) * 128ul;
                raw_tail[dst_row + size_t(lane + 0u)] = k_raw[src_row + size_t(lane + 0u)];
                raw_tail[dst_row + size_t(lane + 32u)] = k_raw[src_row + size_t(lane + 32u)];
                raw_tail[dst_row + size_t(lane + 64u)] = k_raw[src_row + size_t(lane + 64u)];
                raw_tail[dst_row + size_t(lane + 96u)] = k_raw[src_row + size_t(lane + 96u)];
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_POOL_K_PREP_WITH_TAIL_CORE_QKH_HPP
