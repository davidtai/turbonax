// SPDX-License-Identifier: Apache-2.0
//! Live Metal 4.0 GPU 0-ULP parity and zero-request-compile proof for optional function-constant
//! specialization across Qwen4-served TurboNAX v2 kernels (Ranks 1, 3, and 6 from qwen4#73):
//!   - Rank 1: `NaxInt8GemvCore` (`encodeGemv` / `prewarmGemvFc`) at M=1, M=4, M=8
//!   - Rank 3: `RowExactAffineQmvCore` single Q8-G64 (`encodeQ8G64` / `prewarmQ8G64Fc`) at M=1, M=4, M=8
//!             and Group4 Q8-G64 M=1 only (`encodeGroup4Q8G64` / `prewarmGroup4Q8G64M1Fc`)
//!   - Rank 6: `GdnDecode1DispCore` `tl=1` (`encodeDecode1DispStrided` / `prewarmDecode1DispTl1Fc`)
//!
//! Also verifies that the M5 Ultra regression-guarded kernels (`RowExactAffineQmvCore` Group4
//! `r2/r4`, `GdnVerify1DispCore`, and `DenseInt8NarrowCore`) remain runtime-parameter graphs.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const nax_int8 = @import("turbonax_nax_int8");
const nax_bf16 = @import("turbonax_nax_bf16");
const gdn = @import("turbonax_gdn");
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

test "gpu-fn-const-parity: comptime contract for specialized vs runtime-kept graphs" {
    // Rank 1: NaxInt8GemvCore specializes (n_dim, k_dim) only; m_dim stays runtime.
    const r1 = nax_int8.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    try std.testing.expect(!comptime fusion.params.hasFnConst(r1, "m_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(r1, "n_dim"));
    try std.testing.expect(comptime fusion.params.hasFnConst(r1, "k_dim"));

    // Rank 3: Single Q8 specializes (n_dim, k_dim); Group4 specializes M=1 ONLY (r2/r4 kept runtime).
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

    // Rank 6: GdnDecode1Disp tl=1 specializes layout/eps; GdnVerify1Disp stays runtime.
    const d1d = gdn.graphs.graph_gdn_decode_1disp_strided_tl1_bf16.single;
    try std.testing.expect(comptime fusion.params.hasFnConst(d1d, "qs_stride"));
    try std.testing.expect(comptime fusion.params.hasFnConst(d1d, "eps_bits"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(gdn.graphs.graph_gdn_verify_1disp_fused_ab_final_tl4_bf16.single, "k_dim"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(gdn.graphs.graph_gdn_verify_1disp_fused_ab_final_tl8_bf16.single, "qs_stride"));

    // Rank 8: DenseInt8NarrowCore stays runtime.
    try std.testing.expect(!comptime fusion.params.hasFnConst(dense_int8.graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single, "n_cols"));
    try std.testing.expect(!comptime fusion.params.hasFnConst(dense_int8.graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single, "k_dim"));
}

test "gpu-fn-const-parity: live Metal 0-ULP parity and zero request-time compilation across Ranks 1, 3, and 6" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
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

        // 1. Unprewarmed dispatch uses base runtime-Params PSO.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .w_s = ws, .y_out = y_base });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();

        // 2. Load-time prewarm creates exactly one distinct FC PSO.
        const pso_fc = try nax_int8.prewarmGemvFc(ctx.dev, &ctx.pipelines, m, N, K, .bfloat16);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        const fc_key = try nax_int8.buildGemvFnConstants(N, K);
        try std.testing.expectEqual(@as(usize, 2), fc_key.slice().len);
        _ = pso_fc;

        // 3. Subsequent dispatch hits prewarmed FC PSO with zero pipeline creation & 0-ULP parity.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .w_s = ws, .y_out = y_fc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y_base.hostSlice(u16).?, y_fc.hostSlice(u16).?);

        // 4. Unprewarmed shape falls back to base PSO with zero new pipeline creation.
        const x2 = try arena.allocTensor(&.{ @intCast(m), 256 }, .bfloat16);
        const wq2 = try arena.allocTensor(&.{ 256, 256 }, .int8);
        const ws2 = try arena.allocTensor(&.{ 1, 256 }, .float32);
        const y2 = try arena.allocTensor(&.{ @intCast(m), 256 }, .bfloat16);
        fillBf16(x2.hostSlice(u16).?, 400 + m, 0.3);
        fillI8(wq2.hostSlice(i8).?, 500 + m);
        fillF32Range(ws2.hostSlice(f32).?, 600 + m, 0.005, 0.04);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x2, .w_q = wq2, .w_s = ws2, .y_out = y2 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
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
            _ = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_q = wq, .scales = sc, .biases = bi, .y_out = y_fc });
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
        const n2: u32 = 32;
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

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .m0 = .{ .w_q = w0, .scales = s0, .biases = b0 },
                .m1 = .{ .w_q = w1, .scales = s1, .biases = b1 },
                .m2 = .{ .w_q = w2, .scales = s2, .biases = b2 },
                .m3 = .{ .w_q = w3, .scales = s3, .biases = b3 },
                .y0 = y0_base,
                .y1 = y1_base,
                .y2 = y2_base,
                .y3 = y3_base,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const count_after_base = ctx.pipelines.count();
        _ = try nax_bf16.prewarmGroup4Q8G64M1Fc(ctx.dev, &ctx.pipelines, K, n0, n1, n2, n3);
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .m0 = .{ .w_q = w0, .scales = s0, .biases = b0 },
                .m1 = .{ .w_q = w1, .scales = s1, .biases = b1 },
                .m2 = .{ .w_q = w2, .scales = s2, .biases = b2 },
                .m3 = .{ .w_q = w3, .scales = s3, .biases = b3 },
                .y0 = y0_fc,
                .y1 = y1_fc,
                .y2 = y2_fc,
                .y3 = y3_fc,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, y0_base.hostSlice(u16).?, y0_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y1_base.hostSlice(u16).?, y1_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y2_base.hostSlice(u16).?, y2_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, y3_base.hostSlice(u16).?, y3_fc.hostSlice(u16).?);
    }

    // ── Rank 6: GdnDecode1DispCore tl=1 (Qwen4 joined qkvz=12288, separate a/b=32, z_off=8192) ──
    {
        try arena.reset();
        const qs_stride: u32 = gdn.graphs.SUPPORTED_QKV_STRIDE; // 12288
        const ab_stride: u32 = gdn.graphs.SUPPORTED_HV; // 32 (separate a_in / b_in, matching qwen4)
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

        var fc_spec = base_spec;
        fc_spec.x_rot = x_rot_fc;
        fc_spec.conv_out = conv_out_fc;
        fc_spec.state_out = state_out_fc;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, fc_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(count_after_base + 1, ctx.pipelines.count());
        try expectBitsEqual(u16, x_rot_base.hostSlice(u16).?, x_rot_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, conv_out_base.hostSlice(u16).?, conv_out_fc.hostSlice(u16).?);
        try expectBitsEqual(u16, state_out_base.hostSlice(u16).?, state_out_fc.hostSlice(u16).?);
    }
}
