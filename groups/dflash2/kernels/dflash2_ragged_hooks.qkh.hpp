// SPDX-License-Identifier: Apache-2.0
// Stateless ragged multi-request hooks for shared `qs_cores::MapCore` and
// `qs_cores::HeadNormRopeCore` (`groups/dflash2/`).
//
// Kept in a dedicated header so existing solo DFlash2 graphs (`dflash2_map_hooks.qkh.hpp`,
// `dflash2_qkv_norm_rope_bf16`) stay 0-byte unchanged in both flattened MSL and compiled AIR.

#ifndef QS_DFLASH2_RAGGED_HOOKS_QKH_HPP
#define QS_DFLASH2_RAGGED_HOOKS_QKH_HPP

namespace qs_hooks {

// Packed ragged multi-request DynConv V2 loader on shared `qs_cores::MapCore`.
// Each global row `t` carries its local offset `pos = row_pos[t]` within its owning request
// (`0 <= pos < req.rows`), preventing causal taps from crossing request boundaries while matching
// `Dflash2DynConvV2Loader<STAGE>` arithmetic bit-for-bit (0-ULP).
template <qs_u32 STAGE>
struct Dflash2DynConvV2RaggedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_u32 t = i >> 11u; // / 2048
        const qs_u32 c = i & 2047u; // % 2048
        const qs_u32 g = c >> 4u; // / 16
        const qs_u32 pos = ctx.qs__op_row_pos[t];
        float acc = 0.0f;
        if constexpr (STAGE == 1u) {
            acc = qs_f32_from_bf16_hw(ctx.qs__op_res[i]);
        }
        const qs_u32 base_stage = STAGE * 2u;
        const qs_u32 dyn_row = t * 2u + STAGE;
        {
            const float v = qs_f32_from_bf16_hw(ctx.qs__op_x[(qs_u64)t * 2048ull + (qs_u64)c]);
            const float bv = qs_f32_from_bf16_hw(ctx.qs__op_base[(qs_u64)base_stage * 2048ull + (qs_u64)c]);
            const float dv = qs_f32_from_bf16_hw(ctx.qs__op_dyn_flat[(qs_u64)dyn_row * 256ull + (qs_u64)g]);
            acc += bv * v + dv * v;
        }
        {
            const float v = (pos >= 1u) ? qs_f32_from_bf16_hw(ctx.qs__op_x[(qs_u64)(t - 1u) * 2048ull + (qs_u64)c]) : 0.0f;
            const float bv = qs_f32_from_bf16_hw(ctx.qs__op_base[(qs_u64)(base_stage + 1u) * 2048ull + (qs_u64)c]);
            const float dv = qs_f32_from_bf16_hw(ctx.qs__op_dyn_flat[((qs_u64)dyn_row * 2ull + 1ull) * 128ull + (qs_u64)g]);
            acc += bv * v + dv * v;
        }
        return acc;
    }
};

struct Dflash2DynConvV2S0RaggedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Dflash2DynConvV2RaggedLoader<0u>::apply(ctx);
    }
};

struct Dflash2DynConvV2S1RaggedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Dflash2DynConvV2RaggedLoader<1u>::apply(ctx);
    }
};

// Packed ragged QKV split store on shared `qs_cores::HeadNormRopeCore`.
// Identical to `qs_hooks::QkvSplitStore` except `kPosMode = 1` so `HeadNormRopeCore` reads
// per-row `pos_arr[t]` directly with zero runtime branch (0-ULP vs solo `QkvSplitStore`).
struct Dflash2QkvSplitPosArrayStore {
    enum { kKvOnly = 0, kTradZeroOnly = 1, kPosMode = 1, kStaticHeadDim = 128, kStaticHq = 16, kStaticHkv = 2 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_u32 hq = ctx.group_idx;
        const qs_u32 hkv = ctx.warp_idx;
        const qs_u32 seq_len = ctx.k_idx;
        const qs_u32 d = ctx.row_len;
        if (ctx.head_idx < hq) {
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hq + (qs_u64)ctx.head_idx) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_q_out[off] = out;
        } else if (ctx.head_idx < hq + hkv) {
            const qs_u32 kh = ctx.head_idx - hq;
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hkv + (qs_u64)kh) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_k_out[off] = out;
        } else {
            const qs_u32 vh = ctx.head_idx - (hq + hkv);
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hkv + (qs_u64)vh) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_v_out[off] = out;
        }
        return out;
    }
};

} // namespace qs_hooks

#endif // QS_DFLASH2_RAGGED_HOOKS_QKH_HPP
