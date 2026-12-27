// SPDX-License-Identifier: Apache-2.0
// Unified Apple Metal 4.0 QSA Decode/Verify Merge + Gate + Epilogue Cores & Shared Stores:
//   1. `QsaDecodeMergeGateCore`:
//      Fuses split-KV partial merge (`pacc`, `pml`, `NS <= 128`, `M = 1..8`, row-major `[M, HQ, NS, 256]`) +
//      configurable sigmoid gate (`gate_mode in {0, 1, 2}`) + swappable `Binding::store_t`:
//        - `AttnOutBf16Store`          (oQ4e BF16 output `[M, 4096]`)
//        - `AttnOutFwht256RotStore`    (HINT8/HINT4L decode/verify FWHT256 rotated BF16 `[M, 4096]`)
//      Eliminates 10 separate gate/epilogue dispatches + 10 memory barriers per step across all 3 packs.
//   2. `AttnGateEpilogueUnifiedCore`:
//      Standalone gate + epilogue core for prefill / dense SDPA outputs `[1, 16, M, 256]` bf16
//      reusing the swappable `Binding::store_t` hooks (`AttnOutBf16Store`, `AttnOutFwht256RotStore`,
//      `AttnOutFwht256QuantI8Store`) and static function constants
//      (`rows_per_tg = 1` at `TG = 32` for decode/verify, `rows_per_tg = 8` at `TG = 256` for prefill).
//
// Zero stack allocas, zero runtime sdiv/srem, 0-ULP bit-exact against unfused 2-dispatch paths.
// Requires `qs_kernel.h`, `SIGN_LUT_HEADER` (`tnx_sign_mask8_lut`), and `quant/fwht_butterfly.qkh.hpp`.

#ifndef QS_QSA_MERGE_GATE_UNIFIED_CORE_QKH_HPP
#define QS_QSA_MERGE_GATE_UNIFIED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "quant/quant_decoder_hooks.qkh.hpp"

static_assert(QS_QUANT_MAX_DECODE_VERIFY_M == 8u, "Rule 2: unified QSA decode/verify strictly covers M = 1..8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Static function constants bound through `fc_pipeline` (`groups/common/fc_pipeline.zig`):
//   slot 0: `q_stride` (`4096` pre-sigmoided `gate_sig`, `8192` standalone `q_proj`, `9856` joined `qkvi`)
//   slot 1: `gate_mode` (`0` = pre-sigmoided bf16 mul, `1` = exact `1/(1+exp(-g))`,
//                        `2` = `fast::divide(1, 1+fast::exp(-g))`)
//   slot 2: `mg_ns` (`QsaDecodeMergeGateCore` split count `1..128`, e.g. `64` or `65`)
//   slot 4: `ge_rows_per_tg` (`AttnGateEpilogueUnifiedCore` SGs per TG: `1` for TG=32, `8` for TG=256)
constant int tnx_fc_qsa_q_stride     [[function_constant(0)]];
constant int tnx_fc_qsa_gate_mode    [[function_constant(1)]];
constant int tnx_fc_qsa_mg_ns        [[function_constant(2)]];
constant int tnx_fc_qsa_ge_rpt       [[function_constant(4)]];
#endif

namespace qs_hooks {

// ── Shared Gate & Epilogue Helpers (inside zero-size tag structs; zero file-scope statics) ──

struct QsaUnifiedGateHelper {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE size_t gate_base_offset(
        uint head,
        uint row,
        uint q_stride,
        int gate_mode
    ) {
        if (gate_mode == 0) {
            return (size_t(row) * 16ul + size_t(head)) * 256ul;
        }
        return size_t(row) * size_t(q_stride) + size_t(head) * 512ul + 256ul;
    }

    static QS_DEVICE QS_FORCEINLINE float apply_gate_f32(bfloat av, bfloat gv, int gate_mode) {
        if (gate_mode == 0) {
            return float(av * gv);
        } else if (gate_mode == 1) {
            const float sig = 1.0f / (1.0f + metal::exp(-float(gv)));
            return float(av) * sig;
        } else {
            const float sig = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(gv)));
            return float(av) * sig;
        }
    }

    static QS_DEVICE QS_FORCEINLINE bfloat apply_gate_bf16(bfloat av, bfloat gv, int gate_mode) {
        if (gate_mode == 0) {
            return av * gv;
        } else {
            return bfloat(apply_gate_f32(av, gv, gate_mode));
        }
    }
#endif
};

// ── Swappable Output Epilogue Stores (shared across MergeGate, GateEpi, DenseVerifyCoop) ──

/// Store 1: Unrotated BF16 `[M, 4096]` (oQ4e).
struct AttnOutBf16Store {
    QS_STATIC_CONSTEXPR bool kNeedsWarp0Fwht = false;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Per-thread scalar path for `TG = 256` merge (zero extra SMEM, 1 barrier total).
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_elem(
        QS_CONST_REF(Bindings) b,
        uint head,
        uint row,
        uint d,
        uint q_stride,
        int gate_mode,
        bfloat attn_bf
    ) {
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        const size_t g_off = QsaUnifiedGateHelper::gate_base_offset(head, row, q_stride, gate_mode) + size_t(d);
        const size_t o_off = (size_t(row) * 16ul + size_t(head)) * 256ul + size_t(d);
        out[o_off] = QsaUnifiedGateHelper::apply_gate_bf16(attn_bf, gate[g_off], gate_mode);
    }

    // Per-lane 8-element vectorized path for SG-per-head cores (`AttnGateEpilogueUnifiedCore`, `AttnDenseVerifyCoopCore`).
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_sg8(
        QS_CONST_REF(Bindings) b,
        uint head,
        uint row,
        uint m_rows,
        uint lane,
        uint q_stride,
        int gate_mode,
        metal::vec<bfloat, 4> a0,
        metal::vec<bfloat, 4> a1
    ) {
        (void)m_rows;
        const uint k_local = lane * 8u;
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        const size_t g_off = QsaUnifiedGateHelper::gate_base_offset(head, row, q_stride, gate_mode) + size_t(k_local);
        const size_t o_off = (size_t(row) * 16ul + size_t(head)) * 256ul + size_t(k_local);
        const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off);
        const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off + 4u);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + o_off) = metal::vec<bfloat, 4>(
            QsaUnifiedGateHelper::apply_gate_bf16(a0[0], g0[0], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a0[1], g0[1], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a0[2], g0[2], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a0[3], g0[3], gate_mode));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + o_off + 4u) = metal::vec<bfloat, 4>(
            QsaUnifiedGateHelper::apply_gate_bf16(a1[0], g1[0], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a1[1], g1[1], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a1[2], g1[2], gate_mode),
            QsaUnifiedGateHelper::apply_gate_bf16(a1[3], g1[3], gate_mode));
    }
#endif
};

/// Store 2: SplitMix64 sign flip (`tnx_sign_mask8_lut`, K <= 4096) + scaled H=256 FWHT -> BF16 `[M, 4096]` (HINT8/HINT4L decode/verify).
struct AttnOutFwht256RotStore {
    QS_STATIC_CONSTEXPR bool kNeedsWarp0Fwht = true;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_elem(
        QS_CONST_REF(Bindings), uint, uint, uint, uint, int, bfloat
    ) {}

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_sg8(
        QS_CONST_REF(Bindings) b,
        uint head,
        uint row,
        uint m_rows,
        uint lane,
        uint q_stride,
        int gate_mode,
        metal::vec<bfloat, 4> a0,
        metal::vec<bfloat, 4> a1
    ) {
        (void)m_rows;
        const uint k_local = lane * 8u;
        const size_t k_global = size_t(head) * 256ul + size_t(k_local);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        const size_t g_off = QsaUnifiedGateHelper::gate_base_offset(head, row, q_stride, gate_mode) + size_t(k_local);

        const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off);
        const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off + 4u);

        // Rule S20: K = 4096 <= 16384 contract cap -> constant-cache LUT, zero SplitMix64 fallback loop.
        const uint smask = tnx_sign_mask8_lut(k_global);
        float v0 = QsaUnifiedGateHelper::apply_gate_f32(a0[0], g0[0], gate_mode);
        float v1 = QsaUnifiedGateHelper::apply_gate_f32(a0[1], g0[1], gate_mode);
        float v2 = QsaUnifiedGateHelper::apply_gate_f32(a0[2], g0[2], gate_mode);
        float v3 = QsaUnifiedGateHelper::apply_gate_f32(a0[3], g0[3], gate_mode);
        float v4 = QsaUnifiedGateHelper::apply_gate_f32(a1[0], g1[0], gate_mode);
        float v5 = QsaUnifiedGateHelper::apply_gate_f32(a1[1], g1[1], gate_mode);
        float v6 = QsaUnifiedGateHelper::apply_gate_f32(a1[2], g1[2], gate_mode);
        float v7 = QsaUnifiedGateHelper::apply_gate_f32(a1[3], g1[3], gate_mode);
        ::qs_fwht::apply_sign_mask8(smask, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float inv_s256 = as_type<float>(0x3D800000u);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, inv_s256);

        const size_t out_off = size_t(row) * 4096ul + k_global;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off + 4u) =
            metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
    }
#endif
};

/// Store 3: SplitMix64 sign flip (`tnx_sign_mask8_lut`) + scaled H=256 FWHT + B256F symmetric INT8 quant
/// (`xq [M, 4096] i8`, `xs [16, M] f32`, HINT8/HINT4L prefill & medium-M).
struct AttnOutFwht256QuantI8Store {
    QS_STATIC_CONSTEXPR bool kNeedsWarp0Fwht = true;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = (qs_i8)v;
        ctx.qs__op_xq[(size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_elem(
        QS_CONST_REF(Bindings), uint, uint, uint, uint, int, bfloat
    ) {}

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void apply_sg8(
        QS_CONST_REF(Bindings) b,
        uint head,
        uint row,
        uint m_rows,
        uint lane,
        uint q_stride,
        int gate_mode,
        metal::vec<bfloat, 4> a0,
        metal::vec<bfloat, 4> a1
    ) {
        const uint k_local = lane * 8u;
        const size_t k_global = size_t(head) * 256ul + size_t(k_local);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
        const size_t g_off = QsaUnifiedGateHelper::gate_base_offset(head, row, q_stride, gate_mode) + size_t(k_local);

        const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off);
        const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_off + 4u);

        const uint smask = tnx_sign_mask8_lut(k_global);
        float v0 = QsaUnifiedGateHelper::apply_gate_f32(a0[0], g0[0], gate_mode);
        float v1 = QsaUnifiedGateHelper::apply_gate_f32(a0[1], g0[1], gate_mode);
        float v2 = QsaUnifiedGateHelper::apply_gate_f32(a0[2], g0[2], gate_mode);
        float v3 = QsaUnifiedGateHelper::apply_gate_f32(a0[3], g0[3], gate_mode);
        float v4 = QsaUnifiedGateHelper::apply_gate_f32(a1[0], g1[0], gate_mode);
        float v5 = QsaUnifiedGateHelper::apply_gate_f32(a1[1], g1[1], gate_mode);
        float v6 = QsaUnifiedGateHelper::apply_gate_f32(a1[2], g1[2], gate_mode);
        float v7 = QsaUnifiedGateHelper::apply_gate_f32(a1[3], g1[3], gate_mode);
        ::qs_fwht::apply_sign_mask8(smask, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float inv_s256 = as_type<float>(0x3D800000u);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, inv_s256);

        float amax = qs_max_nan_f32(
            qs_max_nan_f32(metal::fast::abs(v0), metal::fast::abs(v1)),
            qs_max_nan_f32(metal::fast::abs(v2), metal::fast::abs(v3)));
        amax = qs_max_nan_f32(
            amax,
            qs_max_nan_f32(
                qs_max_nan_f32(metal::fast::abs(v4), metal::fast::abs(v5)),
                qs_max_nan_f32(metal::fast::abs(v6), metal::fast::abs(v7))));
        amax = qs_simd_max_nan_f32(amax);

        const float sv = qs_floor_nonfinite_f32(metal::precise::divide(amax, 127.0f), 1e-20f);
        const float inv = metal::precise::divide(1.0f, sv);
        const char4 q0(
            char(qs_clamp_nan_f32(metal::fast::rint(v0 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v1 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v2 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v3 * inv), -127.0f, 127.0f)));
        const char4 q1(
            char(qs_clamp_nan_f32(metal::fast::rint(v4 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v5 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v6 * inv), -127.0f, 127.0f)),
            char(qs_clamp_nan_f32(metal::fast::rint(v7 * inv), -127.0f, 127.0f)));

        const size_t out_off = size_t(row) * 4096ul + k_global;
        *reinterpret_cast<device char4*>(b.qs__op_xq + out_off) = q0;
        *reinterpret_cast<device char4*>(b.qs__op_xq + out_off + 4u) = q1;
        if (lane == 0u) {
            b.qs__op_xs[size_t(head) * size_t(m_rows) + size_t(row)] = sv;
        }
    }
#endif
};

// ── Loader Hooks ─────────────────────────────────────────────────────────────

struct QsaDecodeMergeGateLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    // Rule 1 as code: M=1 and M=2..8 share the exact same 4-way FMA split-KV reduction order
    // (single-owner `QsReductionOrder` from Slice 1 `quant_decoder_hooks.qkh.hpp`).
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kQsaMergeGateSimd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrderM1 = QsReductionOrder::kQsaMergeGateSimd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrderVerify = QsReductionOrder::kQsaMergeGateSimd32;
    static_assert(
        QsAssertRowInvariantOrder<kReductionOrderM1, kReductionOrderVerify>::value &&
            kReductionOrder == kReductionOrderM1,
        "Rule 1: QsaDecodeMergeGateCore M=1 and M=2..8 must share identical QsReductionOrder");

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_pacc[(size_t)ctx.col_idx];
    }
};

struct AttnGateEpilogueLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    // Rule 1 as code: M=1 (rpt=1) and M=2..8 / prefill (rpt=8) execute identical per-SG reduction order.
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kQsaMergeGateSimd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrderM1 = QsReductionOrder::kQsaMergeGateSimd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrderVerify = QsReductionOrder::kQsaMergeGateSimd32;
    static_assert(
        QsAssertRowInvariantOrder<kReductionOrderM1, kReductionOrderVerify>::value &&
            kReductionOrder == kReductionOrderM1,
        "Rule 1: AttnGateEpilogueUnifiedCore M=1 and M=2..8 must share identical QsReductionOrder");

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_attn_out[(size_t)ctx.col_idx]);
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── 1. Unified Split-KV Merge + Gate + Epilogue Core (`QsaDecodeMergeGateCore`) ──
// Grid: `(16, M, 1)` (`M in 1..8`), TG: `(256, 1, 1)` (8 SGs x 32 lanes).
// SMEM: `528 B` for `AttnOutBf16Store` (1 barrier); `1040 B` for FWHT256 stores (2 barriers).
struct QsaDecodeMergeGateCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::store_t::kNeedsWarp0Fwht ? 1040u : 528u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<Loader::kReductionOrderM1, Loader::kReductionOrderVerify>::value &&
                Loader::kReductionOrder == Loader::kReductionOrderM1,
            "Rule 1: M=1 and M=2..8 merge paths must share identical QsReductionOrder");

        const uint head = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint m_rows = p.qs__op_m_rows;
        if (head >= 16u || row >= m_rows) return;

        const uint ns = uint(tnx_fc_qsa_mg_ns);
        const uint q_stride = uint(tnx_fc_qsa_q_stride);
        const int gate_mode = tnx_fc_qsa_gate_mode;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint d = (sg << 5u) | lane;

        const uint slot = row * 16u + head;
        const device float* pml = reinterpret_cast<const device float*>(b.qs__op_pml) + size_t(slot) * size_t(ns) * 2ul;

        threadgroup float* wts = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* zsum = wts + 128u;

        // Warp 0 reduces `(m, l)` across `ns <= 128` splits in exact 4-slot order matching `QsaDecodeMergeCore`.
        if (sg == 0u) {
            const uint j0 = lane;
            const uint j1 = lane + 32u;
            const uint j2 = lane + 64u;
            const uint j3 = lane + 96u;

            const float m0 = (j0 < ns) ? pml[j0 * 2u] : -3.0e38f;
            const float l0 = (j0 < ns) ? pml[j0 * 2u + 1u] : 0.0f;
            const float m1 = (j1 < ns) ? pml[j1 * 2u] : -3.0e38f;
            const float l1 = (j1 < ns) ? pml[j1 * 2u + 1u] : 0.0f;
            const float m2 = (j2 < ns) ? pml[j2 * 2u] : -3.0e38f;
            const float l2 = (j2 < ns) ? pml[j2 * 2u + 1u] : 0.0f;
            const float m3 = (j3 < ns) ? pml[j3 * 2u] : -3.0e38f;
            const float l3 = (j3 < ns) ? pml[j3 * 2u + 1u] : 0.0f;

            float M = -3.0e38f;
            if (l0 > 0.0f) M = qs_max_nan_f32(M, m0);
            if (l1 > 0.0f) M = qs_max_nan_f32(M, m1);
            if (l2 > 0.0f) M = qs_max_nan_f32(M, m2);
            if (l3 > 0.0f) M = qs_max_nan_f32(M, m3);
            M = qs_simd_max_nan_f32(M);

            const float w0 = (l0 > 0.0f) ? metal::exp2(m0 - M) : 0.0f;
            const float w1 = (l1 > 0.0f) ? metal::exp2(m1 - M) : 0.0f;
            const float w2 = (l2 > 0.0f) ? metal::exp2(m2 - M) : 0.0f;
            const float w3 = (l3 > 0.0f) ? metal::exp2(m3 - M) : 0.0f;
            if (j0 < ns) wts[j0] = w0;
            if (j1 < ns) wts[j1] = w1;
            if (j2 < ns) wts[j2] = w2;
            if (j3 < ns) wts[j3] = w3;

            float Z = 0.0f;
            Z += w0 * l0;
            Z += w1 * l1;
            Z += w2 * l2;
            Z += w3 * l3;
            Z = metal::simd_sum(Z);
            if (lane == 0u) zsum[0] = (metal::fabs(Z) <= 3.402823466e+38f) ? Z : qs_qnan_f32();
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Rule S2: single 64-bit base pointer outside loop; 32-bit `j * 256u` inside loop (`ns <= 128`).
        const device float* pa = reinterpret_cast<const device float*>(b.qs__op_pacc) +
            size_t(slot) * size_t(ns) * 256ul + size_t(d);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint j = 0u;
        // Every served step has 64 parts, or 65 when its length is no multiple of 4 (3 of 4 decode steps). They are unrolled
        // as in `QsaDecodeMergeCore`, so that the loads do not wait for each other.
        if (ns == 64u || ns == 65u) {
            const float tail_w = (ns == 65u) ? wts[64u] : 0.0f;
            const float tail_v = (ns == 65u) ? pa[64u * 256u] : 0.0f;
#pragma clang loop unroll(full)
            for (uint i = 0u; i < 64u; ++i) {
                const float w = wts[i];
                const float pv = pa[i * 256u];
                if ((i & 3u) == 0u) a0 = metal::fma(w, pv, a0);
                else if ((i & 3u) == 1u) a1 = metal::fma(w, pv, a1);
                else if ((i & 3u) == 2u) a2 = metal::fma(w, pv, a2);
                else a3 = metal::fma(w, pv, a3);
            }
            if (ns == 65u) {
                // A row without a tail has weight 0 there and must keep the bits of 64 parts.
                const float with_tail = metal::fma(tail_w, tail_v, a0);
                a0 = (tail_w == 0.0f) ? a0 : with_tail;
            }
            j = ns;
        }
        for (; j + 3u < ns; j += 4u) {
            a0 = metal::fma(wts[j + 0u], pa[(j + 0u) * 256u], a0);
            a1 = metal::fma(wts[j + 1u], pa[(j + 1u) * 256u], a1);
            a2 = metal::fma(wts[j + 2u], pa[(j + 2u) * 256u], a2);
            a3 = metal::fma(wts[j + 3u], pa[(j + 3u) * 256u], a3);
        }
        if (j < ns) {
            const float w = wts[j];
            // Preserve 0-ULP `NS=65` tail==0 equivalence with `NS=64` (Rule 1 row invariance).
            if (!(j == 64u && w == 0.0f)) {
                a0 = metal::fma(w, pa[j * 256u], a0);
            }
            ++j;
        }
        if (j < ns) {
            a1 = metal::fma(wts[j], pa[j * 256u], a1);
            ++j;
        }
        if (j < ns) {
            a2 = metal::fma(wts[j], pa[j * 256u], a2);
        }

        const float denom = zsum[0];
        const float out_f32 = (denom == 0.0f) ? 0.0f : (((a0 + a1) + (a2 + a3)) / denom);
        // Rule F1: keep exact unfused BF16 boundary rounding before gate multiply + epilogue.
        const bfloat attn_bf = bfloat(out_f32);

        if constexpr (Store::kNeedsWarp0Fwht) {
            threadgroup bfloat* stage = reinterpret_cast<threadgroup bfloat*>(smem + 528u);
            stage[d] = attn_bf;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint k_local = lane * 8u;
                const metal::vec<bfloat, 4> av0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(stage + k_local);
                const metal::vec<bfloat, 4> av1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(stage + k_local + 4u);
                Store::apply_sg8(b, head, row, m_rows, lane, q_stride, gate_mode, av0, av1);
            }
        } else {
            Store::apply_elem(b, head, row, d, q_stride, gate_mode, attn_bf);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// ── 2. Standalone Unified Attention Gate + Epilogue Core (`AttnGateEpilogueUnifiedCore`) ──
// Collapses `QsaAttnGateMulRotCore`, `QsaAttnGateMulQuantPrefillCore`, and `QsaOq4eAttnGateMulCore`
// into ONE core with the exact same 3 swappable `Store` hooks.
// Grid: `(16, ceilDiv(M, rpt), 1)`, TG: `(32 * rpt, 1, 1)` (`rpt in {1, 8}` via static FC).
// Zero SMEM, zero barriers, zero stack allocas.
struct AttnGateEpilogueUnifiedCore {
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
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<Loader::kReductionOrderM1, Loader::kReductionOrderVerify>::value &&
                Loader::kReductionOrder == Loader::kReductionOrderM1,
            "Rule 1: M=1 and M=2..8 merge paths must share identical QsReductionOrder");

        const uint m_rows = p.qs__op_m_rows;
        const uint q_stride = uint(tnx_fc_qsa_q_stride);
        const int gate_mode = tnx_fc_qsa_gate_mode;
        const uint rpt = uint(tnx_fc_qsa_ge_rpt);

        const uint head = QS_BLOCK_IDX_X();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint row = (rpt == 1u) ? QS_BLOCK_IDX_Y() : (QS_BLOCK_IDX_Y() * rpt + sg);
        if (head >= 16u || row >= m_rows) return;

        const uint k_local = lane * 8u;
        const size_t a_off = (size_t(head) * size_t(m_rows) + size_t(row)) * 256ul + size_t(k_local);
        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const metal::vec<bfloat, 4> a0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(attn_out + a_off);
        const metal::vec<bfloat, 4> a1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(attn_out + a_off + 4u);

        Store::apply_sg8(b, head, row, m_rows, lane, q_stride, gate_mode, a0, a1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_MERGE_GATE_UNIFIED_CORE_QKH_HPP
