// SPDX-License-Identifier: Apache-2.0
//! Live Metal 4.0 GPU 0-ULP parity, fail-closed refusal (`Error.PipelineNotPrepared`,
//! `Error.UnvalidatedDispatch`, `Error.FnConstParamMismatch`), and zero-request-compile proof
//! for model-fixed Metal `[[function_constant]]` specialization across all winning Qwen4-served
//! TurboNAX v2 families (Tier 1 + Tier 2 from qwen4#73):
//!
//!   Tier 1:
//!   - Rank 1:  `NaxInt8GemvCore` (`encodeGemvFc` / `prewarmGemvFc`) at M=1, M=4, M=8
//!   - Rank 3a: `RowExactAffineQmvCore` single Q8-G64 (`encodeQ8G64Fc` / `prewarmQ8G64Fc`) at M=1, M=8;
//!     after a prewarm of `Q8G64_KERNEL_ROWS`, M=1..16 at N=2048 and N=512 without a compile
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
    // Rank 1: NaxInt8GemvCore specializes (n_dim, k_dim) only; m_dim stays runtime across all 24 graphs.
    inline for (nax_int8.graphs.GRAPHS) |entry| {
        const r = entry.graph.single;
        if (r != .gemv) continue;
        if (comptime !std.mem.startsWith(u8, r.id(), "nax_int8_gemv_i8_b256f_")) continue;
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "m_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "n_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "k_dim"));
    }

    // Rank 3: Single Q8 specializes (n_dim, k_dim); Group4 specializes M=1 ONLY (r2..r8 kept runtime); Q6 kept runtime.
    inline for (.{
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r1_rps1_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r1_rps4_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r2_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r4_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r5_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r6_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r7_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r8_rps2_bf16.single,
    }) |r| {
        try std.testing.expect(!comptime fusion.params.hasFnConst(r, "m_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "n_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(r, "k_dim"));
    }
    inline for (.{
        nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r1_rps2_bf16.single,
        nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r1_rps4_bf16.single,
    }) |g4_m1| {
        try std.testing.expect(!comptime fusion.params.hasFnConst(g4_m1, "m_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "k_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "n0_dim"));
        try std.testing.expect(comptime fusion.params.hasFnConst(g4_m1, "n3_dim"));
    }
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r2_rps4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_group4_q8_g64_r4_rps4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(nax_bf16.row_exact_qmv_graphs.graph_q6_g64_r1_rps4_f32.single, "n_dim"));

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

    // Rank 9: QsaDecodeParts specializes model-fixed geometry/strides; k_len/ns/k_s1/v_s1 stay runtime.
    const qdp = qsa.graphs.graph_qsa_decode_parts_gqa8_ch32_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "ratio"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "kb"));
    try std.testing.expect(comptime fusion.params.hasFnConst(qdp, "v_s3"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "k_len"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "ns"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "k_s1"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(qdp, "v_s1"));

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

    // ── Rank 3a: a load that prepares `Q8G64_KERNEL_ROWS` serves every row count without a compile ──
    // A matrix with few columns never runs the kernel of 8 rows.
    for ([_]struct { n: u32, kernels: usize }{
        .{ .n = 2048, .kernels = nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len },
        .{ .n = 512, .kernels = nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS.len - 1 },
    }) |shape| {
        try arena.reset();
        const N = shape.n;
        const K: u32 = 1024;
        const x = try arena.allocTensor(&.{ 16, K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(N), K / 4 }, .uint32);
        const sc = try arena.allocTensor(&.{ @intCast(N), K / 64 }, .bfloat16);
        const bi = try arena.allocTensor(&.{ @intCast(N), K / 64 }, .bfloat16);
        const y = try arena.allocTensor(&.{ 16, @intCast(N) }, .bfloat16);
        const before = ctx.pipelines.count();
        for (nax_bf16.row_exact_qmv.Q8G64_KERNEL_ROWS) |m| {
            _ = try nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, m, N, K);
        }
        const prepared = ctx.pipelines.count();
        try std.testing.expectEqual(before + shape.kernels, prepared);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (1..17) |m| {
            var xm = x;
            xm.shape[0] = @intCast(m);
            var ym = y;
            ym.shape[0] = @intCast(m);
            _ = try nax_bf16.encodeQ8G64Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = xm, .w_q = wq, .scales = sc, .biases = bi, .y_out = ym });
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(prepared, ctx.pipelines.count());
    }

    // ── Rank 3a-rps4: RowExactAffineQmvCore Single Q8-G64 M=1 r1_rps4 (joined QSA 9856x2048) ──
    {
        try arena.reset();
        const N: u32 = 9856;
        const K: u32 = 2048;
        const x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ N, K / 4 }, .uint32);
        const sc = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const bi = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_base = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 750, 0.35);
        fillU32(wq.hostSlice(u32).?, 751);
        fillBf16Range(sc.hostSlice(u16).?, 752, 0.002, 0.02);
        fillBf16(bi.hostSlice(u16).?, 753, 0.05);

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
            const r = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_base });
            try std.testing.expectEqual([3]u32{ 1, N / 8, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, N, K);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.encodeQ8G64Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc });
            try std.testing.expectEqual([3]u32{ 1, N / 8, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);
    }

    // ── Rank 3b: RowExactAffineQmvCore Group4 Q8-G64 M=1 (r1_rps2 unmeasured + r1_rps4 QSA) ──
    for ([_]struct { n0: u32, n1: u32, n2: u32, n3: u32, rps: u32 }{
        .{ .n0 = 512, .n1 = 256, .n2 = 64, .n3 = 32, .rps = 2 },
        .{ .n0 = 8192, .n1 = 512, .n2 = 512, .n3 = 640, .rps = 4 },
    }) |g4_case| {
        try arena.reset();
        const K: u32 = 2048;
        const n0: u32 = g4_case.n0;
        const n1: u32 = g4_case.n1;
        const n2: u32 = g4_case.n2;
        const n3: u32 = g4_case.n3;
        const n0_i: i32 = @intCast(n0);
        const n1_i: i32 = @intCast(n1);
        const n2_i: i32 = @intCast(n2);
        const n3_i: i32 = @intCast(n3);
        const x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const w0 = try arena.allocTensor(&.{ n0_i, K / 4 }, .uint32);
        const s0 = try arena.allocTensor(&.{ n0_i, K / 64 }, .bfloat16);
        const b0 = try arena.allocTensor(&.{ n0_i, K / 64 }, .bfloat16);
        const w1 = try arena.allocTensor(&.{ n1_i, K / 4 }, .uint32);
        const s1 = try arena.allocTensor(&.{ n1_i, K / 64 }, .bfloat16);
        const b1 = try arena.allocTensor(&.{ n1_i, K / 64 }, .bfloat16);
        const w2 = try arena.allocTensor(&.{ n2_i, K / 4 }, .uint32);
        const s2 = try arena.allocTensor(&.{ n2_i, K / 64 }, .bfloat16);
        const b2 = try arena.allocTensor(&.{ n2_i, K / 64 }, .bfloat16);
        const w3 = try arena.allocTensor(&.{ n3_i, K / 4 }, .uint32);
        const s3 = try arena.allocTensor(&.{ n3_i, K / 64 }, .bfloat16);
        const b3 = try arena.allocTensor(&.{ n3_i, K / 64 }, .bfloat16);
        const y0_base = try arena.allocTensor(&.{ 1, n0_i }, .bfloat16);
        const y1_base = try arena.allocTensor(&.{ 1, n1_i }, .bfloat16);
        const y2_base = try arena.allocTensor(&.{ 1, n2_i }, .bfloat16);
        const y3_base = try arena.allocTensor(&.{ 1, n3_i }, .bfloat16);
        const y0_fc = try arena.allocTensor(&.{ 1, n0_i }, .bfloat16);
        const y1_fc = try arena.allocTensor(&.{ 1, n1_i }, .bfloat16);
        const y2_fc = try arena.allocTensor(&.{ 1, n2_i }, .bfloat16);
        const y3_fc = try arena.allocTensor(&.{ 1, n3_i }, .bfloat16);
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
        const want_tiles = (n0 + 2 * g4_case.rps - 1) / (2 * g4_case.rps) +
            (n1 + 2 * g4_case.rps - 1) / (2 * g4_case.rps) +
            (n2 + 2 * g4_case.rps - 1) / (2 * g4_case.rps) +
            (n3 + 2 * g4_case.rps - 1) / (2 * g4_case.rps);
        const want_grid: [3]u32 = if (g4_case.rps == 4) .{ 1, want_tiles, 1 } else .{ 1, 1, want_tiles };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, g4_base_spec);
            try std.testing.expectEqual(want_grid, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_bf16.prewarmGroup4Q8G64M1Fc(ctx.dev, &ctx.pipelines, K, n0, n1, n2, n3);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.encodeGroup4Q8G64Fc(ctx.dev, &ctx.pipelines, &enc, g4_fc_spec);
            try std.testing.expectEqual(want_grid, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y0_base.hostSlice(u16).?, y0_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y1_base.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y2_base.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y3_base.hostSlice(u16).?, y3_fc.hostSlice(u16).?);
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
            .norm_add = 0.0,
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

fn fillNearCancelX(dst: []u16, k_dim: usize) void {
    // Near-canceling activations:
    // - Inside each 8-element lane chunk: x[0]=+1024, x[1]=-1024 (with w[0]=w[1]=250 -> +256000 - 256000 = 0,
    //   ULP(256000) = 2^-6 = 0.015625), and x[2..7] = +2^-12 (sum of 6 * (1..5) * 2^-12 <= 0.0073 < 0.5 * ULP).
    //   Forward order (0..7) cancels +-256000 first and preserves the residual; reverse order (7..0) adds
    //   the residual into -256000 where it rounds away to 0.0 -> massive BF16 divergence.
    // - Second half of K (k >= k_dim/2) flips sign on every 4th chunk for cross-block cancellation too.
    const pos1024 = f32ToBf16(1024.0);
    const neg1024 = f32ToBf16(-1024.0);
    const tiny_pos = f32ToBf16(1.0 / 4096.0); // 2^-12
    const tiny_neg = f32ToBf16(-1.0 / 4096.0);
    const half_k = k_dim / 2;
    var chunk: usize = 0;
    while (chunk * 8 < k_dim) : (chunk += 1) {
        const base = chunk * 8;
        const second_half = base >= half_k;
        const flip = second_half and ((chunk & 3) == 1);
        dst[base + 0] = if (flip) neg1024 else pos1024;
        dst[base + 1] = if (flip) pos1024 else neg1024;
        for (2..8) |j| {
            dst[base + j] = if (flip) tiny_neg else tiny_pos;
        }
    }
}

fn fillNearCancelW(dst: []u32, n_dim: usize, k_dim: usize, seed: u64) void {
    const words_per_row = k_dim / 4;
    var state = seed *% 0x9E3779B97F4A7C15 +% 19;
    for (0..n_dim) |r| {
        const row_base = r * words_per_row;
        var c: usize = 0;
        while (c < words_per_row) : (c += 2) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            // Bytes 0,1 = 250 so xt0*w0 + xt1*w1 = +256000 - 256000 = 0 in forward order;
            // Bytes 2..7 in [1..4] so 6 * avg(2.5) * 2^-12 = 0.00366 < 0.5 * ULP(256000).
            const b2: u32 = @intCast(((state >> 0) & 3) + 1);
            const b3: u32 = @intCast(((state >> 2) & 3) + 1);
            const b4: u32 = @intCast(((state >> 4) & 3) + 1);
            const b5: u32 = @intCast(((state >> 6) & 3) + 1);
            const b6: u32 = @intCast(((state >> 8) & 3) + 1);
            const b7: u32 = @intCast(((state >> 10) & 3) + 1);
            dst[row_base + c + 0] = 250 | (250 << 8) | (b2 << 16) | (b3 << 24);
            dst[row_base + c + 1] = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
        }
    }
}

fn replaceUniqueAlloc(allocator: std.mem.Allocator, src: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + needle.len, needle) != null) return error.MutantNeedleNotUnique;
    const out = try allocator.alloc(u8, src.len - needle.len + replacement.len);
    @memcpy(out[0..first], src[0..first]);
    @memcpy(out[first .. first + replacement.len], replacement);
    @memcpy(out[first + replacement.len ..], src[first + needle.len ..]);
    return out;
}

const MutantRps4Arg = enum(u8) { x_in, w_q, scales, biases, y_out };
const MutantRps4Route = enum(u8) { metal };
const MutantRps4Dims = struct { n: u32, k: u32 };

fn validateMutantRps4(
    facts: *const qs.op_contract.Facts(MutantRps4Arg),
    _: void,
) qs.op_contract.Error!qs.op_contract.Need(MutantRps4Arg, MutantRps4Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const n: u32 = @intCast(wf.shape[0]);
    const k: u32 = @intCast(xf.shape[1]);
    return .{
        .dims = .{ .n = n, .k = k },
        .elems = .init(.{
            .x_in = k,
            .w_q = @as(u64, n) * (k / 4),
            .scales = @as(u64, n) * (k / 64),
            .biases = @as(u64, n) * (k / 64),
            .y_out = n,
        }),
    };
}

const R1_RPS4_ORIG_BUNDLE: qs.KernelBundle = blk: {
    for (nax_bf16.row_exact_qmv.allServedBundles()) |b| {
        if (std.mem.endsWith(u8, std.mem.sliceTo(b.fn_name_z, 0), "row_exact_q8_g64_r1_rps4_bf16")) {
            break :blk b;
        }
    }
    @compileError("missing row_exact_q8_g64_r1_rps4_bf16 bundle");
};

const MUTANT_RO_BF16: qs.op_contract.ArgContract(MutantRps4Route) = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
const MUTANT_RO_U32: qs.op_contract.ArgContract(MutantRps4Route) = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
const MUTANT_WO_BF16: qs.op_contract.ArgContract(MutantRps4Route) = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.exact(2), .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
const MUTANT_RPS4_CONTRACT: qs.op_contract.OpContract(MutantRps4Arg, MutantRps4Route, void, MutantRps4Dims) = .{
    .args = .init(.{ .x_in = MUTANT_RO_BF16, .w_q = MUTANT_RO_U32, .scales = MUTANT_RO_BF16, .biases = MUTANT_RO_BF16, .y_out = MUTANT_WO_BF16 }),
    .kernels = .init(.{ .metal = &.{R1_RPS4_ORIG_BUNDLE.fn_name_z} }),
    .dims = validateMutantRps4,
};

test "gpu-fn-const-parity: r1_rps4 M=1 0-ULP vs stock MLX affine_qmv_fast on all 4 served shapes (near-canceling) + value mutant" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const fmt: nax_bf16.AffineFormat = .{ .bits = 8, .group_size = 64 };
    const K: u32 = 2048;

    // 1. Both served Single M=1 shapes (GDN joined 12352x2048, QSA joined 9856x2048) vs stock MLX affine_qmv_fast.
    for ([_]struct { n: u32, seed: u64 }{
        .{ .n = 12352, .seed = 9001 },
        .{ .n = 9856, .seed = 9002 },
    }) |sh| {
        try arena.reset();
        const n_i: i32 = @intCast(sh.n);
        const x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        const wq = try arena.allocTensor(&.{ n_i, K / 4 }, .uint32);
        const sc = try arena.allocTensor(&.{ n_i, K / 64 }, .bfloat16);
        const bi = try arena.allocTensor(&.{ n_i, K / 64 }, .bfloat16);
        const y_ref = try arena.allocTensor(&.{ 1, n_i }, .bfloat16);
        const y_rt = try arena.allocTensor(&.{ 1, n_i }, .bfloat16);
        const y_fc = try arena.allocTensor(&.{ 1, n_i }, .bfloat16);
        fillNearCancelX(x.hostSlice(u16).?, K);
        fillNearCancelW(wq.hostSlice(u32).?, sh.n, K, sh.seed);
        fillBf16Range(sc.hostSlice(u16).?, sh.seed + 1, 0.5, 1.5);
        fillBf16(bi.hostSlice(u16).?, sh.seed + 2, 0.02);

        // Reference: stock MLX affine_qmv_fast.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, fmt, x, wq, sc, bi, y_ref, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // Fail-closed before prewarm.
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
        // Runtime r1_rps4 vs stock MLX.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_rt });
            try std.testing.expectEqual([3]u32{ 1, sh.n / 8, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsEqual(u16, y_ref.hostSlice(u16).?, y_rt.hostSlice(u16).?);

        // FC-specialized r1_rps4 vs stock MLX + rt_jit == 0.
        const count_before = ctx.pipelines.count();
        _ = try nax_bf16.prewarmQ8G64Fc(ctx.dev, &ctx.pipelines, 1, sh.n, K);
        try std.testing.expectEqual(count_before + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.encodeQ8G64Fc(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc });
            try std.testing.expectEqual([3]u32{ 1, sh.n / 8, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_before + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y_ref.hostSlice(u16).?, y_fc.hostSlice(u16).?);

        // Self-proving value mutant on 9856x2048: reversing xt0..xt7 -> xt7..xt0 in msv_rq_qdot8
        // MUST turn the parity check RED against stock MLX affine_qmv_fast.
        if (sh.n == 9856) {
            const orig_bundle = R1_RPS4_ORIG_BUNDLE;
            const fwd_needle =
                "        accum += xt0 * w[0];\n" ++
                "        accum += xt1 * w[1];\n" ++
                "        accum += xt2 * w[2];\n" ++
                "        accum += xt3 * w[3];\n" ++
                "        accum += xt4 * w[4];\n" ++
                "        accum += xt5 * w[5];\n" ++
                "        accum += xt6 * w[6];\n" ++
                "        accum += xt7 * w[7];";
            const rev_repl =
                "        accum += xt7 * w[7];\n" ++
                "        accum += xt6 * w[6];\n" ++
                "        accum += xt5 * w[5];\n" ++
                "        accum += xt4 * w[4];\n" ++
                "        accum += xt3 * w[3];\n" ++
                "        accum += xt2 * w[2];\n" ++
                "        accum += xt1 * w[1];\n" ++
                "        accum += xt0 * w[0];";
            const mut_msl = try replaceUniqueAlloc(alloc, orig_bundle.msl_source.?, fwd_needle, rev_repl);
            defer alloc.free(mut_msl);

            var mut_cache = qs.PipelineCache.init(alloc);
            defer mut_cache.deinit();
            const mut_pso = try mut_cache.getOrCompileLangFc(
                ctx.dev,
                .msl,
                mut_msl,
                orig_bundle.fn_name_z,
                orig_bundle.math_mode,
                &.none,
            );

            const y_mut = try arena.allocTensor(&.{ 1, n_i }, .bfloat16);
            @memset(y_mut.hostSlice(u16).?, 0);

            const root = nax_bf16.row_exact_qmv_graphs.graph_q8_g64_r1_rps4_bf16.single;
            const abi = comptime fusion.params.deriveRootAbiLayout(root, .metal);
            const mf: qs.op_contract.Facts(MutantRps4Arg) = .init(.{
                .x_in = x.facts(),
                .w_q = wq.facts(),
                .scales = sc.facts(),
                .biases = bi.facts(),
                .y_out = y_mut.facts(),
            });
            const mv = try qs.op_contract.validate(&MUTANT_RPS4_CONTRACT, .metal, &mf, {});
            const mp: nax_bf16.row_exact_qmv.RowExactSingleParams = .{ .m_dim = 1, .n_dim = sh.n, .k_dim = K };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(mv.ticket(), mut_pso);
                try enc.setValue(nax_bf16.row_exact_qmv.RowExactSingleParams, &mp, abi.params_buffer_index);
                inline for (abi.buffers) |b| {
                    if (std.mem.eql(u8, b.name, "x_in")) try enc.setTensorReadOnly(x, b.index)
                    else if (std.mem.eql(u8, b.name, "w_q")) try enc.setTensorReadOnly(wq, b.index)
                    else if (std.mem.eql(u8, b.name, "scales")) try enc.setTensorReadOnly(sc, b.index)
                    else if (std.mem.eql(u8, b.name, "biases")) try enc.setTensorReadOnly(bi, b.index)
                    else if (std.mem.eql(u8, b.name, "y_out")) try enc.setTensor(y_mut, b.index);
                }
                try enc.launchThreadgroups(mv.ticket(), .{ 1, sh.n / 8, 1 }, .{ 32, 2, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const ref_s = y_ref.hostSlice(u16).?;
            const mut_s = y_mut.hostSlice(u16).?;
            var diffs: usize = 0;
            for (ref_s, mut_s) |a, b| {
                if (a != b) diffs += 1;
            }
            std.debug.print("[R1-RPS4-MUTANT-RED] reversed xt7..xt0 qdot8 differs on {d}/{d} outputs vs stock MLX affine_qmv_fast\n", .{ diffs, sh.n });
            try std.testing.expect(diffs > 0);
        }
    }

    // 2. Both served Group4 M=1 shapes (GDN [8192,4096,32,32]x2048, QSA [8192,512,512,640]x2048) vs 4x stock MLX affine_qmv_fast.
    for ([_]struct { ns: [4]u32, seed: u64 }{
        .{ .ns = .{ 8192, 4096, 32, 32 }, .seed = 9101 },
        .{ .ns = .{ 8192, 512, 512, 640 }, .seed = 9102 },
    }) |g4| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ 1, K }, .bfloat16);
        fillNearCancelX(x.hostSlice(u16).?, K);

        var ws: [4]qs.Tensor = undefined;
        var ss: [4]qs.Tensor = undefined;
        var bs: [4]qs.Tensor = undefined;
        var y_refs: [4]qs.Tensor = undefined;
        var y_rts: [4]qs.Tensor = undefined;
        var y_fcs: [4]qs.Tensor = undefined;
        var total_tiles: u32 = 0;
        for (0..4) |p| {
            const np = g4.ns[p];
            const np_i: i32 = @intCast(np);
            total_tiles += (np + 7) / 8;
            ws[p] = try arena.allocTensor(&.{ np_i, K / 4 }, .uint32);
            ss[p] = try arena.allocTensor(&.{ np_i, K / 64 }, .bfloat16);
            bs[p] = try arena.allocTensor(&.{ np_i, K / 64 }, .bfloat16);
            y_refs[p] = try arena.allocTensor(&.{ 1, np_i }, .bfloat16);
            y_rts[p] = try arena.allocTensor(&.{ 1, np_i }, .bfloat16);
            y_fcs[p] = try arena.allocTensor(&.{ 1, np_i }, .bfloat16);
            fillNearCancelW(ws[p].hostSlice(u32).?, np, K, g4.seed + p * 17);
            fillBf16Range(ss[p].hostSlice(u16).?, g4.seed + p * 17 + 1, 0.5, 1.5);
            fillBf16(bs[p].hostSlice(u16).?, g4.seed + p * 17 + 2, 0.02);
        }

        // Reference: 4x stock MLX affine_qmv_fast.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            for (0..4) |p| {
                _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, fmt, x, ws[p], ss[p], bs[p], y_refs[p], null);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }

        const rt_spec: nax_bf16.row_exact_qmv.Group4Spec = .{
            .x_in = x,
            .m0 = .{ .w_q = ws[0], .scales = ss[0], .biases = bs[0] },
            .m1 = .{ .w_q = ws[1], .scales = ss[1], .biases = bs[1] },
            .m2 = .{ .w_q = ws[2], .scales = ss[2], .biases = bs[2] },
            .m3 = .{ .w_q = ws[3], .scales = ss[3], .biases = bs[3] },
            .y0 = y_rts[0],
            .y1 = y_rts[1],
            .y2 = y_rts[2],
            .y3 = y_rts[3],
        };
        var fc_spec = rt_spec;
        fc_spec.y0 = y_fcs[0];
        fc_spec.y1 = y_fcs[1];
        fc_spec.y2 = y_fcs[2];
        fc_spec.y3 = y_fcs[3];

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, rt_spec);
            try std.testing.expectEqual([3]u32{ 1, total_tiles, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        for (0..4) |p| try expectBitsEqual(u16, y_refs[p].hostSlice(u16).?, y_rts[p].hostSlice(u16).?);

        const count_before = ctx.pipelines.count();
        _ = try nax_bf16.prewarmGroup4Q8G64M1Fc(ctx.dev, &ctx.pipelines, K, g4.ns[0], g4.ns[1], g4.ns[2], g4.ns[3]);
        try std.testing.expectEqual(count_before + 1, ctx.pipelines.count());
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const r = try nax_bf16.encodeGroup4Q8G64Fc(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            try std.testing.expectEqual([3]u32{ 1, total_tiles, 1 }, r.grid);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_before + 1, ctx.pipelines.count());
        for (0..4) |p| try expectBitsEqual(u16, y_refs[p].hostSlice(u16).?, y_fcs[p].hostSlice(u16).?);
    }

    std.debug.print(
        "[R1-RPS4-PARITY] PASS all 4 served M=1 shapes (12352x2048, 9856x2048, group4 GDN/QSA) 0-ULP vs stock MLX affine_qmv_fast + RED mutant verified\n",
        .{},
    );
}
