// SPDX-License-Identifier: Apache-2.0
//! Live Metal 4.0 GPU 0-ULP parity, fail-closed refusal (`Error.PipelineNotPrepared`,
//! `Error.UnvalidatedDispatch`, `Error.FnConstParamMismatch`), and zero-request-compile proof
//! for model-fixed Metal `[[function_constant]]` specialization across all winning Qwen4-served
//! TurboNAX v2 families (Tier 1 + Tier 2 from qwen4#73):
//!
//!   Tier 1:
//!   - Rank 1:  `NaxInt8GemvCore` (`encodeGemvFc` / `prewarmGemvFc`) at M=1, M=4, M=8
//!   - Rank 3a: `RowExactAffineQmvCore` single Q8-G64 (`encodeQ8G64Fc` / `prewarmQ8G64Fc`) at M=1, M=8
//!   - Rank 3b: `RowExactAffineQmvCore` Group4 Q8-G64 M=1 only (`encodeGroup4Q8G64Fc` / `prewarmGroup4Q8G64M1Fc`)
//!   - Rank 6:  `GdnDecode1DispCore` `tl=1` (`encodeDecode1DispStridedFc` / `prewarmDecode1DispTl1Fc`)
//!
//!   Tier 2:
//!   - Rank 5b:  `Q4G64RowInvariantGemvCore` (`encodeQ4RowInvFc` / `prewarmQ4RowInvFc`) at M=1, M=8
//!   - Rank 4d:  `Q2Top32RerankBlkCore` LSE (`encodeQ2RerankBlkLseFc` / `prewarmQ2RerankBlkLseFc`)
//!   - Rank 13a: `Hint8RotGenericCore` (`encodeHint8RotFc` / `prewarmHint8RotGenericFc`) at K=4096, K=512
//!   - Rank 13b: `QuantB256GenericCore` (`encodeQuantB256Fc` / `prewarmQuantB256GenericFc`) at K=4096, K=512
//!   - Rank 16a: `GdnNormGateRotCore` (`encodeNormGateRotFc` / `prewarmNormGateRotFc`) at M=1, M=8
//!   - Rank 16b: `GdnBf16NormGateCore` (`encodeBf16GdnNormGateFc` / `prewarmBf16GdnNormGateFc`) at M=1, M=8
//!   - Rank 21:  `HcL2U2vCore` (`encodeHcL2U2vFc` / `prewarmHcL2U2vFc`) at bm1_inj, bm8_inj
//!   - Rank 9:   `QsaDecodePartsCore` (`encodeDecodePartsFc` / `prewarmDecodePartsFc`)
//!
//! Also verifies at comptime that all M5 Ultra regression-guarded or non-gaining kernels
//! (`RowExactAffineQmvCore` Group4 r2/r4 and Q6 lm_head, `GdnVerify1DispCore`, `DenseInt8NarrowCore`,
//! `Q2G64GemvTop32Core`, `Q2G64NaxSmallMCore`, `Q2Top32RerankBlkCore` nolse_k16, `QsaAttnGateMulRotCore`,
//! `HcAffineQ8G64L1Core`, `HcAffineQ8G64L2Core`) remain runtime-parameter graphs.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const nax_int8 = @import("turbonax_nax_int8");
const nax_bf16 = @import("turbonax_nax_bf16");
const quant = @import("turbonax_quant");
const gdn = @import("turbonax_gdn");
const hc = @import("turbonax_hc");
const qsa = @import("turbonax_qsa");
const dense_int8 = @import("turbonax_dense_int8");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const rounding = 0x7fff + ((bits >> 16) & 1);
    return @truncate((bits + rounding) >> 16);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 1;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u: f32 = @as(f32, @floatFromInt(x & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = f32ToBf16(u * scale);
    }
}

fn fillBf16Range(dst: []u16, seed: u64, lo: f32, hi: f32) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 3;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u: f32 = @as(f32, @floatFromInt(x & 0xFFFF)) / 65535.0;
        slot.* = f32ToBf16(lo + u * (hi - lo));
    }
}

fn fillF16(dst: []u16, seed: u64, scale: f32) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 17;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u: f32 = @as(f32, @floatFromInt(x & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = @bitCast(@as(f16, @floatCast(u * scale)));
    }
}

fn fillF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 5;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u: f32 = @as(f32, @floatFromInt(x & 0xFFFF)) / 65535.0;
        slot.* = lo + u * (hi - lo);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 7;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const v: i32 = @as(i32, @intCast(x & 0xFF)) - 128;
        slot.* = @intCast(@max(-127, @min(127, v)));
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 11;
    for (dst) |*slot| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        slot.* = @truncate(x);
    }
}

fn expectBitsEqual(comptime T: type, a: []const T, b: []const T) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |va, vb| {
        try std.testing.expectEqual(va, vb);
    }
}

fn expectF32BitsEqual(a: []const f32, b: []const f32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |va, vb| {
        try std.testing.expectEqual(@as(u32, @bitCast(va)), @as(u32, @bitCast(vb)));
    }
}

test "gpu-fn-const-parity: comptime contract for specialized vs runtime-kept graphs (Tier 1 + Tier 2)" {
    // ── Tier 1 ──
    // Rank 1: NaxInt8GemvCore specializes (n_dim, k_dim) only; m_dim stays runtime.
    const r1 = nax_int8.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    try std.testing.expect(!comptime fusion.params.hasFnConst(r1, "m_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(r1, "n_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(r1, "k_dim"));

    // Rank 3: Single Q8 specializes (n_dim, k_dim); Group4 specializes M=1 ONLY (r2/r4 kept runtime); Q6 kept runtime.
    inline for (.{
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r1_rps1_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r2_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r4_rps2_bf16.single,
    }) |r| {
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "m_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "n_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "k_dim"));
    }
    const g4_m1 = nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r1_rps2_bf16.single;
    try std.testing.expect(!comptime fusion.params.hasFnConst(g4_m1, "m_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "k_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "n0_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "n3_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r2_rps4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r4_rps4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_q6_g64_r1_rps4_f32.single, "n_dim"));

    // Rank 6: GdnDecode1Disp tl=1 specializes layout/eps; GdnVerify1Disp stays runtime.
    const d1d = gdn.graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(d1d, "qs_stride"));
    try std.testing.expect(comptime fusion.params.hasFnConst(d1d, "eps_bits"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(gdn.graphs.graph_gdn_verify_1disp_fused_ab_final_tl4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(gdn.graphs.graph_gdn_verify_1disp_fused_ab_final_tl8_bf16.single, "qs_stride"));

    // Rank 8: DenseInt8NarrowCore stays runtime.
    try std.testing.expect(!comptime fusion.params.hasFnConst(dense_int8.graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single, "n_cols"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(dense_int8.graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single, "k_dim"));

    // ── Tier 2 ──
    // Rank 5b: Q4G64RowInvariantGemvCore specializes (n_dim, k_dim); m_dim stays runtime.
    const q4ri = nax_bf16.oq4e_graphs.graph_nax_bf16_q4_g64_row_inv_bf16.single;
    try std.testing.expect(!comptime fusion.params.hasFnConst(q4ri, "m_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(q4ri, "n_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(q4ri, "k_dim"));

    // Rank 4d: Q2Top32RerankBlk LSE specializes (vocab, num_tgs, n_tot, k_dim, topk); Pass-1 & nolse_k16 stay runtime.
    const q2_lse = nax_int8.graphs.graph_nax_int8_q2_top32_rerank_blk_lse_f16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(q2_lse, "vocab"));
    try std.testing.expect(comptime fusion.params.hasFnConst(q2_lse, "topk"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_int8.graphs.graph_nax_int8_q2_top32_rerank_blk_nolse_k16_f16.single, "vocab"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_int8.graphs.graph_nax_int8_q2_g64_gemv_top32_bm1_lse0_f16.single, "vocab"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_int8.graphs.graph_nax_int8_q2_g64_nax_smallm_lse0_f16.single, "vocab"));

    // Rank 13: Hint8RotGeneric & QuantB256Generic specialize k_dim only; m_rows stays runtime.
    const rot_g = quant.graphs.graph_quant_hint8_rot_generic_bf16.single;
    const q_g = quant.graphs.graph_quant_b256_generic_bf16.single;
    try std.testing.expect(!comptime fusion.params.hasFnConst(rot_g, "m_rows"));
    try std.testing.expect(comptime fusion.params.hasFnConst(rot_g, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(q_g, "m_rows"));
    try std.testing.expect(comptime fusion.params.hasFnConst(q_g, "k_dim"));

    // Rank 16: GdnNormGateRot & GdnBf16NormGate specialize model-fixed geometry; m_rows stays runtime.
    const ngr = gdn.graphs.graph_gdn_norm_gate_rot_bf16.single;
    const bng = gdn.graphs.graph_gdn_bf16_norm_gate_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(ngr, "hv"));
    try std.testing.expect(comptime fusion.params.hasFnConst(ngr, "eps_bits"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(bng, "m_rows"));
    try std.testing.expect(comptime fusion.params.hasFnConst(bng, "hv"));
    try std.testing.expect(comptime fusion.params.hasFnConst(bng, "head_dim"));

    // Rank 21: HcL2U2v specializes (n_parts, inj_dim2) when with_inj=true, and (n_parts) only
    // when with_inj=false (where inj_dim2 is inside `if constexpr (WITH_INJ)` and DCE'd by Metal).
    // HcAffineQ8G64 L1/L2 stay runtime.
    const hcl2_inj = hc.graphs.graph_hc_l2_u2v_bm1_inj.single;
    const hcl2_noinj = hc.graphs.graph_hc_l2_u2v_bm1.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(hcl2_inj, "n_parts"));
    try std.testing.expect(comptime fusion.params.hasFnConst(hcl2_inj, "inj_dim2"));
    try std.testing.expect(comptime fusion.params.hasFnConst(hcl2_noinj, "n_parts"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(hcl2_noinj, "inj_dim2"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(hc.graphs.graph_hc_affine_q8g64_l1_write_inj_rps1.single, "n_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(hc.graphs.graph_hc_affine_q8g64_l2_inj_no32.single, "n_dim"));

    // Rank 9: QsaDecodeParts specializes model-fixed geometry/strides; k_len/ns/k_s1/v_s1 stay runtime; QsaAttnGateMulRot stays runtime.
    const qdp = qsa.graphs.graph_qsa_decode_parts_gqa8_ch32_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "ratio"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "kb"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "v_s3"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "k_len"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "ns"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "k_s1"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "v_s1"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qsa.graphs.graph_qsa_attn_gate_mul_rot_bf16.single, "q_stride"));

    // ── qwen4#73 winners: HcSiluQuantRfPartCore, QsaSelectPackedCore, QsaPrepIdxQCore ──
    // Rank 21: HcSiluQuantRfPartCore specializes sk_cnt; m_rows stays runtime.
    inline for (.{
        hc.graphs.graph_hc_silu_quant_rf_part_f16.single,
        hc.graphs.graph_hc_silu_quant_rf_part_inj_f16.single,
    }) |r| {
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "sk_cnt"));
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "m_rows"));
    }

    // Rank 26a: QsaSelectPackedCore (all 4 served policies) specializes ratio; seq_len/nb/q_offset stay runtime.
    inline for (.{
        qsa.graphs.graph_qsa_select_packed_f16_t512_k512_d8.single,
        qsa.graphs.graph_qsa_select_packed_f32_t512_k512_d11.single,
        qsa.graphs.graph_qsa_select_packed_f16_t128_k512_d8.single,
        qsa.graphs.graph_qsa_select_packed_f16_t512_k512_d11.single,
    }) |r| {
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "ratio"));
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "seq_len"));
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "nb"));
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "q_offset"));
    }

    // Rank 26b: QsaPrepIdxQCore specializes (rope_dims, use_offset, qk_s1, qk_s2, pos_s0); n_q/offset stay runtime.
    const piq = qsa.graphs.graph_qsa_prep_idx_q_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(piq, "rope_dims"));
    try std.testing.expect(comptime fusion.params.hasFnConst(piq, "use_offset"));
    try std.testing.expect(comptime fusion.params.hasFnConst(piq, "qk_s1"));
    try std.testing.expect(comptime fusion.params.hasFnConst(piq, "qk_s2"));
    try std.testing.expect(comptime fusion.params.hasFnConst(piq, "pos_s0"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(piq, "n_q"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(piq, "offset"));

    // Rank 11: QsaPrefillNaxI8PairedCore specializes (kb, bl_s1, bl_s2, vm_s1, vm_s2);
    // q_len/offset/k_len/scale/h_blk_stride stay runtime.
    const qp11 = qsa.graphs.graph_qsa_prefill_nax_i8_paired_m11_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(qp11, "kb"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qp11, "bl_s1"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qp11, "bl_s2"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qp11, "vm_s1"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qp11, "vm_s2"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qp11, "q_len"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qp11, "offset"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qp11, "k_len"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qp11, "scale"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qp11, "h_blk_stride"));
}

test "gpu-fn-const-parity: live Metal 0-ULP parity, fail-closed refusal, and zero request compile (Tier 1 + Tier 2)" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // ── Rank 1: NaxInt8GemvCore (o_proj N=2048, K=4096 @ M=1, 4, 8) ──
    for ([_]u32{ 1, 4, 8 }) |m| {
        try arena.reset();
        const N: u32 = 2048;
        const K: u32 = 4096;
        const x = try arena.allocTensor(&.{ @intCast(m), K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ N, K }, .int8);
        const ws = try arena.allocTensor(&.{ K / 256, N }, .float32);
        const y_base = try arena.allocTensor(&.{ @intCast(m), N }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ @intCast(m), N }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 100 + m, 0.4);
        fillI8(wq.hostSlice(i8).?, 200 + m);
        fillF32Range(ws.hostSlice(f32).?, 300 + m, 0.005, 0.04);

        // 1. Fail-closed before prewarm: encodeGemvFc returns PipelineNotPrepared (zero fallback).
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                nax_int8.encodeGemvFc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .w_s = ws, .y_out = y_fc }),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 2. Unspecialized baseline.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .w_s = ws, .y_out = y_base });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();

        // 3. Load-time prewarm creates exactly one distinct FC PSO.
        const pso_fc = try nax_int8.prewarmGemvFc(ctx.dev, &ctx.pipelines, m, N, K, .bfloat16);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        // 4. Negative safety guards on specialized PSO (m == 1 only):
        //    (a) plain Encoder.bindPipeline refuses any specialized PSO (UnvalidatedDispatch)
        //    (b) fusion.params.bindSpecialized refuses mismatched Params (FnConstParamMismatch)
        if (m == 1) {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const root = nax_int8.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
            const tt = qs.op_contract.mintTestTicket();
            try std.testing.expectError(
                qs.Error.UnvalidatedDispatch,
                enc.bindPipeline(tt, pso_fc),
            );
            const bad_p: nax_int8.graphs.GemvParams = .{ .m_dim = 1, .n_dim = N + 256, .k_dim = K };
            try std.testing.expectError(
                qs.Error.FnConstParamMismatch,
                fusion.params.bindSpecialized(root, &enc, tt, pso_fc, &bad_p),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 5. Request-path encodeGemvFc hits prewarmed FC PSO with zero pipeline creation & 0-ULP parity.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemvFc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .w_s = ws, .y_out = y_fc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
    }

    // ── Rank 3a: RowExactAffineQmvCore Single Q8-G64 (o_proj N=2048, K=4096 @ M=1, 8) ──
    for ([_]u32{ 1, 8 }) |m| {
        try arena.reset();
        const N: u32 = 2048;
        const K: u32 = 4096;
        const x = try arena.allocTensor(&.{ @intCast(m), K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ N, K / 4 }, .uint32);
        const sc = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const bi = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_base = try arena.allocTensor(&.{ @intCast(m), N }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ @intCast(m), N }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 700 + m, 0.35);
        fillU32(wq.hostSlice(u32).?, 710 + m);
        fillBf16Range(sc.hostSlice(u16).?, 720 + m, 0.002, 0.02);
        fillBf16(bi.hostSlice(u16).?, 730 + m, 0.05);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                nax_bf16.encodeQ8G64Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc }),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_base });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, m, N, K);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.encodeQ8G64Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
    }

    // ── Rank 3b: RowExactAffineQmvCore Group4 Q8-G64 M=1 only ──
    {
        try arena.reset();
        const K: u32 = 2048;
        const n0: u32 = 512;
        const n1: u32 = 256;
        const n2: u32 = 64;
        const n3: u32 = 32;
        const x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const w0 = try arena.allocTensor(&.{ n0, K / 4 }, .uint32);
        const s0 = try arena.allocTensor(&.{ n0, K / 64 }, .bfloat16);
        const b0 = try arena.allocTensor(&.{ n0, K / 64 }, .bfloat16);
        const w1 = try arena.allocTensor(&.{ n1, K / 4 }, .uint32);
        const s1 = try arena.allocTensor(&.{ n1, K / 64 }, .bfloat16);
        const b1 = try arena.allocTensor(&.{ n1, K / 64 }, .bfloat16);
        const w2 = try arena.allocTensor(&.{ n2, K / 4 }, .uint32);
        const s2 = try arena.allocTensor(&.{ n2, K / 64 }, .bfloat16);
        const b2 = try arena.allocTensor(&.{ n2, K / 64 }, .bfloat16);
        const w3 = try arena.allocTensor(&.{ n3, K / 4 }, .uint32);
        const s3 = try arena.allocTensor(&.{ n3, K / 64 }, .bfloat16);
        const b3 = try arena.allocTensor(&.{ n3, K / 64 }, .bfloat16);
        const y0_base = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const y1_base = try arena.allocTensor(&.{ 1, n1 }, .bfloat16);
        const y2_base = try arena.allocTensor(&.{ 1, n2 }, .bfloat16);
        const y3_base = try arena.allocTensor(&.{ 1, n3 }, .bfloat16);
        const y0_fc = try arena.allocTensor(&.{ 1, n0 }, .bfloat16);
        const y1_fc = try arena.allocTensor(&.{ 1, n1 }, .bfloat16);
        const y2_fc = try arena.allocTensor(&.{ 1, n2 }, .bfloat16);
        const y3_fc = try arena.allocTensor(&.{ 1, n3 }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 800, 0.35);
        inline for (.{ .{ w0, s0, b0, 1 }, .{ w1, s1, b1, 2 }, .{ w2, s2, b2, 3 }, .{ w3, s3, b3, 4 } }) |mset| {
            fillU32(mset[0].hostSlice(u32).?, 800 + mset[3] * 10);
            fillBf16Range(mset[1].hostSlice(u16).?, 801 + mset[3] * 10, 0.002, 0.02);
            fillBf16(mset[2].hostSlice(u16).?, 802 + mset[3] * 10, 0.05);
        }

        const g4_base_spec: nax_bf16.row_exact_qmv.Group4Spec = .{
            .x_in = x,
            .m0 = .{ .w_q = w0, .scales = s0, .biases = b0 },
            .m1 = .{ .w_q = w1, .scales = s1, .biases = b1 },
            .m2 = .{ .w_q = w2, .scales = s2, .biases = b2 },
            .m3 = .{ .w_q = w3, .scales = s3, .biases = b3 },
            .y0 = y0_base,
            .y1 = y1_base,
            .y2 = y2_base,
            .y3 = y3_base,
        };
        var g4_fc_spec = g4_base_spec;
        g4_fc_spec.y0 = y0_fc;
        g4_fc_spec.y1 = y1_fc;
        g4_fc_spec.y2 = y2_fc;
        g4_fc_spec.y3 = y3_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                nax_bf16.encodeGroup4Q8G64Fc(ctx.dev, &ctx.pipelines, &enc, g4_fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, g4_base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_bf16.prewarmGroup4Q8G64M1Fc(ctx.dev, &ctx.pipelines, K, n0, n1, n2, n3);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.encodeGroup4Q8G64Fc(ctx.dev, &ctx.pipelines, &enc, g4_fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y0_base.hostSlice(u16).?, y0_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y1_base.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y2_base.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y3_base.hostSlice(u16).?, y3_fc.hostSlice(u16).?);
    }

    // ── Rank 6: GdnDecode1DispCore tl=1 ──
    {
        try arena.reset();
        const qs_stride: u32 = gdn.graphs.SUPPORTED_QKV_STRIDE; // 12288
        const ab_stride: u32 = gdn.graphs.SUPPORTED_HV; // 32
        const c_dim: u32 = gdn.graphs.SUPPORTED_CONV_DIM; // 8192
        const hv: u32 = gdn.graphs.SUPPORTED_HV; // 32
        const eps_f32: f32 = @bitCast(gdn.graphs.SUPPORTED_EPS_BITS);

        const qkv = try arena.allocTensor(&.{ 1, 1, qs_stride }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, 1, ab_stride }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, 1, ab_stride }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, c_dim }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ 1, hv, 128, 128 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ c_dim, 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{hv}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{hv}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const x_rot_base = try arena.allocTensor(&.{ 1, hv * 128 }, .bfloat16);
        const conv_out_base = try arena.allocTensor(&.{ 1, 3, c_dim }, .bfloat16);
        const state_out_base = try arena.allocTensor(&.{ 1, hv, 128, 128 }, .bfloat16);
        const x_rot_fc = try arena.allocTensor(&.{ 1, hv * 128 }, .bfloat16);
        const conv_out_fc = try arena.allocTensor(&.{ 1, 3, c_dim }, .bfloat16);
        const state_out_fc = try arena.allocTensor(&.{ 1, hv, 128, 128 }, .bfloat16);

        fillBf16(qkv.hostSlice(u16).?, 901, 0.35);
        fillBf16(a_in.hostSlice(u16).?, 902, 0.8);
        fillBf16(b_in.hostSlice(u16).?, 903, 0.8);
        fillBf16(conv_st.hostSlice(u16).?, 904, 0.35);
        fillBf16(state_in.hostSlice(u16).?, 905, 0.25);
        fillBf16(conv_w.hostSlice(u16).?, 906, 0.3);
        fillBf16Range(a_log.hostSlice(u16).?, 907, -2.5, -0.2);
        fillBf16Range(dt_bias.hostSlice(u16).?, 908, -1.0, 1.0);
        q_sc.hostSlice(u16).?[0] = f32ToBf16(1.0 / 128.0);
        k_sc.hostSlice(u16).?[0] = f32ToBf16(1.0 / @sqrt(128.0));
        fillBf16(norm_w.hostSlice(u16).?, 909, 1.0);

        const base_spec: gdn.Decode1DispSpec = .{
            .qkv = qkv,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = qkv,
            .norm_w = norm_w,
            .x_rot = x_rot_base,
            .conv_out = conv_out_base,
            .state_out = state_out_base,
            .a_off = 0,
            .b_off = 0,
            .z_off = 8192,
            .eps = eps_f32,
        };
        var fc_spec = base_spec;
        fc_spec.x_rot = x_rot_fc;
        fc_spec.conv_out = conv_out_fc;
        fc_spec.state_out = state_out_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                gdn.encodeDecode1DispStridedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try gdn.prewarmDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, .{
            .qs_stride = qs_stride,
            .ab_stride = ab_stride,
            .a_off = 0,
            .b_off = 0,
            .z_off = 8192,
            .z_stride = qs_stride,
            .eps_bits = gdn.graphs.SUPPORTED_EPS_BITS,
        });
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecode1DispStridedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, x_rot_base.hostSlice(u16).?, x_rot_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, conv_out_base.hostSlice(u16).?, conv_out_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, state_out_base.hostSlice(u16).?, state_out_fc.hostSlice(u16).?);
    }

    // ── Tier 2 Rank 5b: Q4G64RowInvariantGemvCore (sdn 2048x512 & sgu 1024x2048 @ M=1, 8) ──
    for ([_]struct { n: u32, k: u32 }{ .{ .n = 2048, .k = 512 }, .{ .n = 1024, .k = 2048 } }) |sh| {
        for ([_]u32{ 1, 8 }) |m| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(m), @intCast(sh.k) }, .bfloat16);
            const wq = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k / 8) }, .uint32);
            const sc = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k / 64) }, .bfloat16);
            const bi = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k / 64) }, .bfloat16);
            const y_base = try arena.allocTensor(&.{ @intCast(m), @intCast(sh.n) }, .bfloat16);
            const y_fc = try arena.allocTensor(&.{ @intCast(m), @intCast(sh.n) }, .bfloat16);
            fillBf16(x.hostSlice(u16).?, 1000 + m + sh.n, 0.35);
            fillU32(wq.hostSlice(u32).?, 1010 + m + sh.k);
            fillBf16Range(sc.hostSlice(u16).?, 1020 + m, 0.002, 0.02);
            fillBf16(bi.hostSlice(u16).?, 1030 + m, 0.05);

            if (m == 1) {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try std.testing.expectError(
                    qs.Error.PipelineNotPrepared,
                    nax_bf16.encodeQ4RowInvFc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc }),
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try nax_bf16.q4_row_inv.encode(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_base });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const count_before_warm = ctx.pipelines.count();
            _ = try nax_bf16.prewarmQ4RowInvFc(ctx.dev, &ctx.pipelines, .bf16, sh.n, sh.k);
            const expected_count = if (m == 1) count_before_warm + 1 else count_before_warm;
            try std.testing.expectEqual(expected_count, ctx.pipelines.count());

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try nax_bf16.encodeQ4RowInvFc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(expected_count, ctx.pipelines.count());
            try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
        }
    }

    // ── Tier 2 Rank 4d: Q2Top32RerankBlkCore LSE (f16, M=4, topk=32) ──
    {
        try arena.reset();
        const M: u32 = 4;
        const K: u32 = 2048;
        const VOCAB: u32 = 1024;
        const NUM_TGS: u32 = nax_int8.q2_lm_head.numTgsForNaxSmallM(VOCAB); // 16
        const TOPK: u32 = 32;
        const x_rot = try arena.allocTensor(&.{ M, K }, .float16);
        const wq = try arena.allocTensor(&.{ VOCAB, K }, .int8);
        const ws = try arena.allocTensor(&.{ K / 256, VOCAB }, .float32);
        const out_v = try arena.allocTensor(&.{ M, @intCast(NUM_TGS * nax_int8.graphs.Q2_TOP_K_P1) }, .float32);
        const out_i = try arena.allocTensor(&.{ M, @intCast(NUM_TGS * nax_int8.graphs.Q2_TOP_K_P1) }, .int32);
        const out_max = try arena.allocTensor(&.{ M, @intCast(NUM_TGS) }, .float32);
        const out_sum = try arena.allocTensor(&.{ M, @intCast(NUM_TGS) }, .float32);
        const top_ids_base = try arena.allocTensor(&.{ M, TOPK }, .int32);
        const top_lps_base = try arena.allocTensor(&.{ M, TOPK }, .float32);
        const top_ids_fc = try arena.allocTensor(&.{ M, TOPK }, .int32);
        const top_lps_fc = try arena.allocTensor(&.{ M, TOPK }, .float32);
        fillF16(x_rot.hostSlice(u16).?, 1100, 0.3);
        fillI8(wq.hostSlice(i8).?, 1101);
        fillF32Range(ws.hostSlice(f32).?, 1102, 0.005, 0.03);
        fillF32Range(out_v.hostSlice(f32).?, 1103, -5.0, 5.0);
        for (out_i.hostSlice(i32).?, 0..) |*slot, idx| slot.* = @intCast((idx * 17) % VOCAB);
        fillF32Range(out_max.hostSlice(f32).?, 1104, 1.0, 5.0);
        fillF32Range(out_sum.hostSlice(f32).?, 1105, 1.0, 8.0);

        const rspec: nax_int8.q2_lm_head.Q2RerankBlkSpec = .{
            .m_rows = M,
            .k_dim = K,
            .n_tot = VOCAB,
            .vocab = VOCAB,
            .num_tgs = NUM_TGS,
            .topk = TOPK,
            .need_lse = true,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                nax_int8.encodeQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, &enc, rspec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids_fc, top_lps_fc),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        const pso_base = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_rerank_blk_lse_bundle);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_base, rspec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids_base, top_lps_base);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_int8.prewarmQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, .float16, .{
            .vocab = VOCAB,
            .num_tgs = NUM_TGS,
            .n_tot = VOCAB,
            .k_dim = K,
            .topk = TOPK,
        });
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try nax_int8.encodeQ2RerankBlkLseFc(ctx.dev, &ctx.pipelines, &enc, rspec, x_rot, wq, ws, out_v, out_i, out_max, out_sum, top_ids_fc, top_lps_fc);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(i32, top_ids_base.hostSlice(i32).?, top_ids_fc.hostSlice(i32).?);
        try expectF32BitsEqual(top_lps_base.hostSlice(f32).?, top_lps_fc.hostSlice(f32).?);
    }

    // ── Tier 2 Rank 13a/13b: Hint8RotGeneric & QuantB256Generic (K=4096 & K=512 @ M=1, 8) ──
    for ([_]u32{ 4096, 512 }) |K| {
        for ([_]u32{ 1, 8 }) |m| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(m), @intCast(K) }, .bfloat16);
            const xr_base = try arena.allocTensor(&.{ @intCast(m), @intCast(K) }, .bfloat16);
            const xr_fc = try arena.allocTensor(&.{ @intCast(m), @intCast(K) }, .bfloat16);
            const q_base = try arena.allocTensor(&.{ @intCast(m), @intCast(K) }, .int8);
            const s_base = try arena.allocTensor(&.{ @intCast(K / 256), @intCast(m) }, .float32);
            const q_fc = try arena.allocTensor(&.{ @intCast(m), @intCast(K) }, .int8);
            const s_fc = try arena.allocTensor(&.{ @intCast(K / 256), @intCast(m) }, .float32);
            fillBf16(x.hostSlice(u16).?, 1200 + m + K, 0.5);

            if (m == 1) {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try std.testing.expectError(
                    qs.Error.PipelineNotPrepared,
                    quant.encodeHint8RotFc(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = xr_fc }),
                );
                try std.testing.expectError(
                    qs.Error.PipelineNotPrepared,
                    quant.encodeQuantB256Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_fc, .s = s_fc, .variant = .generic }),
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = xr_base });
                _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_base, .s = s_base, .variant = .generic });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const count_before = ctx.pipelines.count();
            _ = try quant.prewarmHint8RotGenericFc(ctx.dev, &ctx.pipelines, K, .bfloat16);
            _ = try quant.prewarmQuantB256GenericFc(ctx.dev, &ctx.pipelines, K);
            const expected_count = if (m == 1) count_before + 2 else count_before;
            try std.testing.expectEqual(expected_count, ctx.pipelines.count());

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try quant.encodeHint8RotFc(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = xr_fc });
                _ = try quant.encodeQuantB256Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_fc, .s = s_fc, .variant = .generic });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(expected_count, ctx.pipelines.count());
            try expectBitsEqual(u16, xr_base.hostSlice(u16).?, xr_fc.hostSlice(u16).?);
            try expectBitsEqual(i8, q_base.hostSlice(i8).?, q_fc.hostSlice(i8).?);
            try expectF32BitsEqual(s_base.hostSlice(f32).?, s_fc.hostSlice(f32).?);
        }
    }

    // ── Tier 2 Rank 16a/16b: GdnNormGateRot & GdnBf16NormGate (M=1, 8) ──
    for ([_]u32{ 1, 8 }) |m| {
        try arena.reset();
        const hv: u32 = 32;
        const dv: u32 = 128;
        const y_in = try arena.allocTensor(&.{ @intCast(m), hv, dv }, .bfloat16);
        const z_joined = try arena.allocTensor(&.{ @intCast(m), 12288 }, .bfloat16);
        const z_3d = try arena.allocTensor(&.{ @intCast(m), hv, dv }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{dv}, .bfloat16);
        const xr_base = try arena.allocTensor(&.{ @intCast(m), hv * dv }, .bfloat16);
        const xr_fc = try arena.allocTensor(&.{ @intCast(m), hv * dv }, .bfloat16);
        const y_base = try arena.allocTensor(&.{ @intCast(m), hv, dv }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ @intCast(m), hv, dv }, .bfloat16);
        fillBf16(y_in.hostSlice(u16).?, 1300 + m, 0.5);
        fillBf16(z_joined.hostSlice(u16).?, 1310 + m, 0.5);
        fillBf16(z_3d.hostSlice(u16).?, 1320 + m, 0.5);
        fillBf16Range(norm_w.hostSlice(u16).?, 1330 + m, 0.5, 1.5);

        const eps: f32 = 1e-6;
        if (m == 1) {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                gdn.encodeNormGateRotFc(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_buf = z_joined, .norm_w = norm_w, .x_rot_out = xr_fc, .z_off = 8192, .eps = eps }),
            );
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                gdn.encodeBf16GdnNormGateFc(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_in = z_3d, .norm_w = norm_w, .y_out = y_fc, .eps = eps }),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_buf = z_joined, .norm_w = norm_w, .x_rot_out = xr_base, .z_off = 8192, .eps = eps });
            _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_in = z_3d, .norm_w = norm_w, .y_out = y_base, .eps = eps });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_before = ctx.pipelines.count();
        _ = try gdn.prewarmNormGateRotFc(ctx.dev, &ctx.pipelines, .{ .hv = hv, .z_off = 8192, .z_stride = 12288, .eps_bits = @bitCast(eps) });
        _ = try gdn.prewarmBf16GdnNormGateFc(ctx.dev, &ctx.pipelines, hv, dv);
        const expected_count = if (m == 1) count_before + 2 else count_before;
        try std.testing.expectEqual(expected_count, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateRotFc(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_buf = z_joined, .norm_w = norm_w, .x_rot_out = xr_fc, .z_off = 8192, .eps = eps });
            _ = try gdn.encodeBf16GdnNormGateFc(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_in = z_3d, .norm_w = norm_w, .y_out = y_fc, .eps = eps });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(expected_count, ctx.pipelines.count());
        try expectBitsEqual(u16, xr_base.hostSlice(u16).?, xr_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
    }

    // ── Tier 2 Rank 21: HcL2U2vCore (bm1 & bm8, BOTH with_inj=false and with_inj=true) ──
    for ([_]u32{ 1, 8 }) |m| {
        for ([_]bool{ false, true }) |with_inj| {
            try arena.reset();
            const down_part = try arena.allocTensor(&.{ @intCast(m), 4, 256 }, .float32);
            const up_q = try arena.allocTensor(&.{ 2048, 4, 256 }, .int8);
            const up_s = try arena.allocTensor(&.{ 2048, 4 }, .float32);
            const n4 = try arena.allocTensor(&.{ @intCast(m), 4, 2048 }, .bfloat16);
            const inj_part: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ @intCast(m), 4, 4 }, .float32) else null;
            const mixed_base = try arena.allocTensor(&.{ @intCast(m), 2048 }, .bfloat16);
            const inj_base: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ @intCast(m), 4 }, .bfloat16) else null;
            const mixed_fc = try arena.allocTensor(&.{ @intCast(m), 2048 }, .bfloat16);
            const inj_fc: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ @intCast(m), 4 }, .bfloat16) else null;
            fillF32Range(down_part.hostSlice(f32).?, 1400 + m, -1.0, 1.0);
            fillI8(up_q.hostSlice(i8).?, 1401 + m);
            fillF32Range(up_s.hostSlice(f32).?, 1402 + m, 0.002, 0.015);
            fillBf16(n4.hostSlice(u16).?, 1403 + m, 0.5);
            if (inj_part) |ip| fillF32Range(ip.hostSlice(f32).?, 1404 + m, -1.0, 1.0);

            const base_spec: hc.HcL2U2vSpec = .{
                .down_part = down_part,
                .up_q = up_q,
                .up_s = up_s,
                .n4 = n4,
                .inj_part = inj_part,
                .mixed = mixed_base,
                .inj = inj_base,
            };
            var fc_spec = base_spec;
            fc_spec.mixed = mixed_fc;
            fc_spec.inj = inj_fc;

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try std.testing.expectError(
                    qs.Error.PipelineNotPrepared,
                    hc.encodeHcL2U2vFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
                );
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try hc.encodeHcL2U2v(ctx.dev, &ctx.pipelines, &enc, base_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const count_after_base = ctx.pipelines.count();
            _ = try hc.prewarmHcL2U2vFc(ctx.dev, &ctx.pipelines, m, with_inj, 4, if (with_inj) 4 else 0);
            try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try hc.encodeHcL2U2vFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
            try expectBitsEqual(u16, mixed_base.hostSlice(u16).?, mixed_fc.hostSlice(u16).?);
            if (with_inj) {
                try expectBitsEqual(u16, inj_base.?.hostSlice(u16).?, inj_fc.?.hostSlice(u16).?);
            }
        }
    }

    // ── Tier 2 Rank 9: QsaDecodePartsCore (M=1, kv_len=16384, kb=512, ratio=4) ──
    {
        try arena.reset();
        const KV_LEN: u32 = 16384;
        const KB: u32 = 512;
        const RATIO: u32 = 4;
        const plan = try qsa.QsaDecodeSplitPlan.init(KV_LEN, KB, RATIO);
        const q_t = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k_t = try arena.allocTensor(&.{ 1, 2, KV_LEN, 256 }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ 1, 2, KV_LEN, 256 }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, KB }, .int32);
        const pacc_base = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 256 }, .float32);
        const pml_base = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 2 }, .float32);
        const pacc_fc = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 256 }, .float32);
        const pml_fc = try arena.allocTensor(&.{ 16, @intCast(plan.n_splits), 2 }, .float32);
        fillBf16(q_t.hostSlice(u16).?, 1500, 0.5);
        fillBf16(k_t.hostSlice(u16).?, 1501, 0.5);
        fillBf16(v_t.hostSlice(u16).?, 1502, 0.5);
        for (blocks.hostSlice(i32).?, 0..) |*slot, idx| slot.* = @intCast((idx * 8) % (KV_LEN / 4));

        const base_spec: qsa.DecodePartsSpec = .{
            .q = q_t,
            .k = k_t,
            .v = v_t,
            .blocks = blocks,
            .pacc = pacc_base,
            .pml = pml_base,
            .plan = plan,
            .scale = 0.0625,
        };
        var fc_spec = base_spec;
        fc_spec.pacc = pacc_fc;
        fc_spec.pml = pml_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                qsa.encodeDecodePartsFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try qsa.prewarmDecodePartsFc(ctx.dev, &ctx.pipelines, .{
            .ratio = RATIO,
            .kb = KB,
            .bl_s2 = 1,
            .q_s1 = 256,
            .q_s3 = 1,
            .k_s2 = 256,
            .k_s3 = 1,
            .v_s2 = 256,
            .v_s3 = 1,
        });
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeDecodePartsFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectF32BitsEqual(pacc_base.hostSlice(f32).?, pacc_fc.hostSlice(f32).?);
        try expectF32BitsEqual(pml_base.hostSlice(f32).?, pml_fc.hostSlice(f32).?);
    }

    // ── qwen4#73 Rank 21: HcSiluQuantRfPartCore (with_inj = false & true) ──
    for ([_]bool{ false, true }) |with_inj| {
        try arena.reset();
        const SK: u32 = hc.graphs.SUPPORTED_PREFILL_SPLIT_K;
        const M: u32 = 64;
        const down_part = try arena.allocTensor(&.{ SK, M, 256 }, .float16);
        const inj_part: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ SK, M, 4 }, .float32) else null;
        const aq_base = try arena.allocTensor(&.{ M, 256 }, .int8);
        const as_base = try arena.allocTensor(&.{M}, .float32);
        const ij_base: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ M, 4 }, .bfloat16) else null;
        const aq_fc = try arena.allocTensor(&.{ M, 256 }, .int8);
        const as_fc = try arena.allocTensor(&.{M}, .float32);
        const ij_fc: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ M, 4 }, .bfloat16) else null;

        fillF16(down_part.hostSlice(u16).?, 1701, 0.8);
        if (inj_part) |ip| fillF32Range(ip.hostSlice(f32).?, 1702, -1.0, 1.0);

        const base_spec: hc.HcSiluQuantRfPartSpec = .{
            .down_part = down_part,
            .inj_part = inj_part,
            .act_q = aq_base,
            .act_s = as_base,
            .inj = ij_base,
        };
        var fc_spec = base_spec;
        fc_spec.act_q = aq_fc;
        fc_spec.act_s = as_fc;
        fc_spec.inj = ij_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                hc.encodeHcSiluQuantRfPartFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcSiluQuantRfPart(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try hc.prewarmHcSiluQuantRfPartFc(ctx.dev, &ctx.pipelines, with_inj, SK);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcSiluQuantRfPartFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(i8, aq_base.hostSlice(i8).?, aq_fc.hostSlice(i8).?);
        try expectF32BitsEqual(as_base.hostSlice(f32).?, as_fc.hostSlice(f32).?);
        if (with_inj) try expectBitsEqual(u16, ij_base.?.hostSlice(u16).?, ij_fc.?.hostSlice(u16).?);
    }

    // ── qwen4#73 Rank 26a: QsaSelectPackedCore (all 4 served policies + encodeSelectAutoFc) ──
    for ([_]qsa.SelectPackedPolicy{
        .f16_t512_k512_d8,
        .f32_t512_k512_d11,
        .f16_t128_k512_d8,
        .f16_t512_k512_d11,
    }) |policy| {
        try arena.reset();
        const SEQ: i32 = 4;
        const NB: i32 = 1024;
        const TOPK: i32 = @intCast(policy.topK());
        const scores = try arena.allocTensor(&.{ 1, SEQ, NB }, policy.dtype());
        const ids_base = try arena.allocTensor(&.{ 1, SEQ, TOPK }, .int32);
        const ids_fc = try arena.allocTensor(&.{ 1, SEQ, TOPK }, .int32);
        const ids_auto_fc = try arena.allocTensor(&.{ 1, SEQ, TOPK }, .int32);
        if (policy.dtype() == .float16) {
            fillF16(scores.hostSlice(u16).?, @as(u64, 1801) + @intFromEnum(policy), 8.0);
        } else {
            fillF32Range(scores.hostSlice(f32).?, @as(u64, 1801) + @intFromEnum(policy), -8.0, 8.0);
        }
        const base_spec: qsa.SelectPackedSpec = .{
            .scores = scores,
            .ids = ids_base,
            .q_offset = 2048,
            .ratio = qsa.graphs.RATIO_SERVED,
            .policy = policy,
        };
        var fc_spec = base_spec;
        fc_spec.ids = ids_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                qsa.encodeSelectPackedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                qsa.encodeSelectAutoFc(ctx.dev, &ctx.pipelines, &enc, .{
                    .scores = scores,
                    .ids = ids_auto_fc,
                    .q_offset = 2048,
                    .ratio = qsa.graphs.RATIO_SERVED,
                    .policy = policy,
                }),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try qsa.prewarmSelectPackedFc(ctx.dev, &ctx.pipelines, policy, qsa.graphs.RATIO_SERVED);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodeSelectPackedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            const auto_res = try qsa.encodeSelectAutoFc(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores,
                .ids = ids_auto_fc,
                .q_offset = 2048,
                .ratio = qsa.graphs.RATIO_SERVED,
                .policy = policy,
            });
            try std.testing.expect(!auto_res.used_split);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(i32, ids_base.hostSlice(i32).?, ids_fc.hostSlice(i32).?);
        try expectBitsEqual(i32, ids_base.hostSlice(i32).?, ids_auto_fc.hostSlice(i32).?);
    }

    // ── qwen4#73 Rank 26b: QsaPrepIdxQCore (M=1 and M=16) ──
    for ([_]u32{ 1, 16 }) |m| {
        try arena.reset();
        const mi: i32 = @intCast(m);
        const qk = try arena.allocTensor(&.{ 1, mi, 512 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos = try arena.allocTensor(&.{1}, .int32);
        const out_base = try arena.allocTensor(&.{ 1, 4, mi, 128 }, .bfloat16);
        const out_fc = try arena.allocTensor(&.{ 1, 4, mi, 128 }, .bfloat16);
        fillBf16(qk.hostSlice(u16).?, 1901 + m, 0.7);
        fillBf16Range(q_norm.hostSlice(u16).?, 1902 + m, 0.5, 1.5);
        pos.hostSlice(i32).?[0] = 0;

        const base_spec: qsa.PrepIdxQSpec = .{
            .qk = qk,
            .q_norm = q_norm,
            .pos = pos,
            .out = out_base,
            .rope_dims = 64,
            .use_offset = true,
            .offset = 1234,
        };
        var fc_spec = base_spec;
        fc_spec.out = out_fc;

        if (m == 1) {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                qsa.encodePrepIdxQFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodePrepIdxQ(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_before = ctx.pipelines.count();
        _ = try qsa.prewarmPrepIdxQFc(ctx.dev, &ctx.pipelines, 64, true, 512, 1, 1);
        const expected_count = if (m == 1) count_before + 1 else count_before;
        try std.testing.expectEqual(expected_count, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodePrepIdxQFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(expected_count, ctx.pipelines.count());
        try expectBitsEqual(u16, out_base.hostSlice(u16).?, out_fc.hostSlice(u16).?);
    }

    // ── qwen4#73 Rank 11: QsaPrefillNaxI8PairedCore (q_len=64, k_len=2560, offset=2496) ──
    {
        try arena.reset();
        const Q_LEN: i32 = 64;
        const K_LEN: i32 = 2560;
        const HQ: i32 = 16;
        const HKV: i32 = 2;
        const KB: i32 = 512;
        const q_q = try arena.allocTensor(&.{ 1, HQ, Q_LEN, 256 }, .int8);
        const q_s = try arena.allocTensor(&.{HQ * Q_LEN}, .float32);
        const k_q = try arena.allocTensor(&.{ 1, HKV, K_LEN, 256 }, .int8);
        const k_s = try arena.allocTensor(&.{HKV * K_LEN}, .float32);
        const v_q = try arena.allocTensor(&.{ 1, HKV, K_LEN, 256 }, .int8);
        const vm = try arena.allocTensor(&.{ 1, HKV, 256 }, .float32);
        const blocks = try arena.allocTensor(&.{ 1, Q_LEN, KB }, .int32);
        const out_base = try arena.allocTensor(&.{ 1, HQ, Q_LEN, 256 }, .bfloat16);
        const out_fc = try arena.allocTensor(&.{ 1, HQ, Q_LEN, 256 }, .bfloat16);
        fillI8(q_q.hostSlice(i8).?, 2101);
        fillF32Range(q_s.hostSlice(f32).?, 2102, 0.005, 0.04);
        fillI8(k_q.hostSlice(i8).?, 2103);
        fillF32Range(k_s.hostSlice(f32).?, 2104, 0.005, 0.04);
        fillI8(v_q.hostSlice(i8).?, 2105);
        fillF32Range(vm.hostSlice(f32).?, 2106, 0.01, 0.25);
        const bl = blocks.hostSlice(i32).?;
        for (0..@as(usize, @intCast(Q_LEN))) |qi| {
            const tail_blk = (2496 + qi) / 4;
            const n_sel = @min(tail_blk, @as(usize, @intCast(KB)));
            for (0..@as(usize, @intCast(KB))) |bi| {
                bl[qi * @as(usize, @intCast(KB)) + bi] = if (bi < n_sel) @intCast(bi) else 0x7fffffff;
            }
        }
        const base_spec: qsa.PrefillNaxI8PairedSpec = .{
            .q_q = q_q,
            .q_s = q_s,
            .k_q = k_q,
            .k_s = k_s,
            .v_q = v_q,
            .vm = vm,
            .blocks = blocks,
            .out = out_base,
            .offset = 2496,
            .k_len = @intCast(K_LEN),
            .scale = 1.0 / 16.0,
        };
        var fc_spec = base_spec;
        fc_spec.out = out_fc;

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                qsa.encodePrefillNaxI8PairedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, base_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try qsa.prewarmPrefillNaxI8PairedFc(ctx.dev, &ctx.pipelines, .{});
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.encodePrefillNaxI8PairedFc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, out_base.hostSlice(u16).?, out_fc.hostSlice(u16).?);
    }
}
