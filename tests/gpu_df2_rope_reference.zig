// SPDX-License-Identifier: Apache-2.0
//! DFlash2 Q and K after norm and rotation, against the kernels of MLX 0.33.0 (`rms_norm.metal`, then `rope.metal`).
//! mlx-vlm's DFlash2 runs these two through `nn.RMSNorm` and `nn.RoPE`.

const std = @import("std");
const qs = @import("quicksilver");
const dflash2 = @import("turbonax_dflash2");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const catalog = @import("quickgroup_catalog");

const D = dflash2.graphs.SUPPORTED_HEAD_DIM;
const HQ = dflash2.graphs.SUPPORTED_HQ;
const HKV = dflash2.graphs.SUPPORTED_HKV;
const eps: f32 = 1e-6;
const rope_theta: f32 = 10_000_000.0;
const log2_theta: f32 = @log2(rope_theta);

const positions = [_]i32{ 0, 1023, 17_720, 131_072, 262_000 };

fn fillBf16(slice: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (slice) |*v| v.* = qs.f32ToBf16(lo + (hi - lo) * prng.random().float(f32));
}

fn ordered(b: u16) i32 {
    const mag: i32 = b & 0x7fff;
    return if (b & 0x8000 != 0) -mag else mag;
}

const Count = struct {
    values: usize = 0,
    differ: usize = 0,
    over_1_ulp: usize = 0,
    max_abs: f32 = 0,

    fn add(self: *Count, got: []const u16, want: []const u16) void {
        std.debug.assert(got.len == want.len);
        self.values += got.len;
        for (got, want) |g, w| {
            if (g == w) continue;
            self.differ += 1;
            if (@abs(ordered(g) - ordered(w)) > 1) self.over_1_ulp += 1;
            self.max_abs = @max(self.max_abs, @abs(qs.bf16ToF32(g) - qs.bf16ToF32(w)));
        }
    }

    fn print(self: Count, name: []const u8) void {
        std.debug.print("[df2-rope] {s}: {d} of {d} differ ({d:.2} %), {d} by more than 1 ULP, largest difference {d:.6}\n", .{
            name,            self.differ,  self.values, 100.0 * @as(f64, @floatFromInt(self.differ)) / @as(f64, @floatFromInt(self.values)),
            self.over_1_ulp, self.max_abs,
        });
    }
};

/// MLX's two kernels, launched as `RMSNorm::eval_gpu` and `RoPE::eval_gpu` launch them.
const Stock = struct {
    rms: qs.Pipeline,
    rope: qs.Pipeline,
    rope_fc: qs.FnConstants,

    fn init(ctx: *qs.Context) !Stock {
        var fc: qs.FnConstants = .none;
        try fc.putBool(1, true); // forward
        try fc.putBool(2, false); // traditional
        try fc.putBool(3, false); // hs_transpose
        return .{
            .rms = try harness.compileRuntimeMsl(ctx, catalog.metal_units.get(.kg_ops_rms_norm_mlx).source, "rmsbfloat16", .mlx_stock),
            .rope = try harness.compileRuntimeMslFc(ctx, catalog.metal_units.get(.kg_ops_rope_mlx).source, "rope_bfloat16", .mlx_stock, &fc),
            .rope_fc = fc,
        };
    }

    /// `raw`, `normed` and `rotated` are [heads, rows, D].
    fn encode(self: *const Stock, enc: *qs.Encoder, raw: qs.Tensor, weight: qs.Tensor, normed: qs.Tensor, rotated: qs.Tensor, heads: u32, rows: u32, offset: i32) !void {
        const ticket = qs.op_contract.mintTestTicket();
        try enc.bindPipeline(ticket, self.rms);
        try enc.setTensorReadOnly(raw, 0);
        try enc.setTensorReadOnly(weight, 1);
        try enc.setTensor(normed, 2);
        try enc.setValue(f32, &eps, 3);
        try enc.setValue(u32, &@as(u32, D), 4);
        try enc.setValue(u32, &@as(u32, 1), 5);
        try enc.launchThreadgroups(ticket, .{ heads * rows, 1, 1 }, .{ 32, 1, 1 });
        enc.memoryBarrierBuffers();

        const strides = [3]i64{ @as(i64, rows) * D, D, 1 };
        try enc.bindSpecializedPipeline(ticket, self.rope, &self.rope_fc);
        try enc.setTensorReadOnly(normed, 0);
        try enc.setTensor(rotated, 1);
        try enc.setValue(i32, &offset, 2);
        try enc.setValue(f32, &@as(f32, 1.0), 3);
        try enc.setValue([3]i64, &strides, 4);
        try enc.setValue([3]i64, &strides, 5);
        try enc.setValue(i64, &@as(i64, 0), 6);
        try enc.setValue(i32, &@as(i32, @intCast(heads)), 7);
        try enc.setValue(f32, &log2_theta, 10);
        try enc.launchThreads(ticket, .{ D / 2, rows, (heads + 3) / 4 }, .{ 32, 8, 1 });
    }
};

/// Heads `first..first + heads` of `packed_rows` [rows, total, D], as [heads, rows, D].
fn splitHeads(dst: []u16, packed_rows: []const u16, rows: usize, total: usize, first: usize, heads: usize) void {
    for (0..heads) |h| for (0..rows) |t| {
        @memcpy(dst[(h * rows + t) * D ..][0..D], packed_rows[(t * total + first + h) * D ..][0..D]);
    };
}

/// One step of our kernel replaced by the step of MLX.
const Step = struct { name: []const u8, edits: []const [2][]const u8 };

const steps = [_]Step{
    .{ .name = "norm rounded to BF16", .edits = &.{
        .{ "const float a = float(in_row[i]) * inv * float(k_norm[i]);", "const float a = float(k_norm[i] * bfloat(float(in_row[i]) * inv));" },
        .{ "const float bv = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);", "const float bv = float(k_norm[i + HALF] * bfloat(float(in_row[i + HALF]) * inv));" },
    } },
    .{ .name = "sum order of the norm", .edits = &.{
        .{ "for (int i = lane; i < D; i += 32) {\n            const float v", "for (int i = 4 * lane; i < 4 * lane + 4; ++i) {\n            const float v" },
    } },
    .{ .name = "precise rsqrt", .edits = &.{
        .{ "const float inv = rsqrt(", "const float inv = precise::rsqrt(" },
    } },
    .{ .name = "frequency by exp2", .edits = &.{
        .{ "const float freq = exp(-log_theta * (2.0f * float(i) / float(D)));", std.fmt.comptimePrint("const float freq = exp2(-(float(i) / float(HALF)) * as_type<float>({d}u));", .{@as(u32, @bitCast(log2_theta))}) },
    } },
    .{ .name = "fast sin and cos", .edits = &.{
        .{ "const float ca = cos(ang);", "const float ca = fast::cos(ang);" },
        .{ "const float sa = sin(ang);", "const float sa = fast::sin(ang);" },
    } },
    .{ .name = "order of the products", .edits = &.{
        .{ "bfloat(bv * ca + a * sa)", "bfloat(a * sa + bv * ca)" },
    } },
};

fn compileKvWith(ctx: *qs.Context, chosen: []const Step) !qs.Pipeline {
    const gpa = std.testing.allocator;
    var msl: []u8 = try gpa.dupe(u8, fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_msl);
    defer gpa.free(msl);
    for (chosen) |step| for (step.edits) |edit| {
        try std.testing.expectEqual(1, std.mem.count(u8, msl, edit[0]));
        const next = try std.mem.replaceOwned(u8, gpa, msl, edit[0], edit[1]);
        gpa.free(msl);
        msl = next;
    };
    return harness.compileRuntimeMsl(
        ctx,
        msl,
        fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_fn,
        fusion_gen.dflash2_kv_norm_rope_ring_bf16_metal_math_mode,
    );
}

fn countKv(ctx: *qs.Context, arena: *qs.Arena, stock: *const Stock, pso: qs.Pipeline) !Count {
    var count: Count = .{};
    for ([_]u32{ 1, 8, 1279 }) |rows| for (positions) |pos| {
        try arena.reset();
        const kv = try arena.allocTensor(&.{ @intCast(rows), 2 * HKV * D }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        fillBf16(kv.hostSlice(u16).?, 0xDF2_388 + rows, -4.0, 4.0);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_389, 0.25, 2.0);
        pos_arr.hostSlice(i32).?[0..2].* = .{ pos, @intCast(rows) };

        const shape = [_]i32{ HKV, @intCast(rows), D };
        const raw = try arena.allocTensor(&shape, .bfloat16);
        const normed = try arena.allocTensor(&shape, .bfloat16);
        const want = try arena.allocTensor(&shape, .bfloat16);
        const k_out = try arena.allocTensor(&shape, .bfloat16);
        const v_out = try arena.allocTensor(&shape, .bfloat16);
        splitHeads(raw.hostSlice(u16).?, kv.hostSlice(u16).?, rows, 2 * HKV, 0, HKV);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try stock.encode(&enc, raw, k_norm, normed, want, HKV, rows, pos);
        try dflash2.encodeKvNormRopeRingWithPso(&enc, pso, .{
            .b_len = rows,
            .write_start = 0,
            .ring_cap = rows,
            .eps = eps,
            .rope_theta = rope_theta,
        }, kv, k_norm, pos_arr, k_out, v_out);
        enc.end();
        _ = try cb.commitAndWait();
        count.add(k_out.hostSlice(u16).?, want.hostSlice(u16).?);
    };
    return count;
}

test "gpu-df2-rope-reference: context K == MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const stock = try Stock.init(&ctx);

    const today = try countKv(&ctx, &arena, &stock, try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle));
    today.print("context K, today");
    for (0..steps.len) |i| {
        const only = try countKv(&ctx, &arena, &stock, try compileKvWith(&ctx, steps[i .. i + 1]));
        only.print(steps[i].name);
    }
    for (0..steps.len) |skip| {
        var rest: [steps.len - 1]Step = undefined;
        @memcpy(rest[0..skip], steps[0..skip]);
        @memcpy(rest[skip..], steps[skip + 1 ..]);
        const without = try countKv(&ctx, &arena, &stock, try compileKvWith(&ctx, &rest));
        std.debug.print("[df2-rope] all steps of MLX except: ", .{});
        without.print(steps[skip].name);
    }
    const all = try countKv(&ctx, &arena, &stock, try compileKvWith(&ctx, &steps));
    all.print("context K, all steps of MLX");

    try std.testing.expectEqual(0, all.differ);
    try std.testing.expectEqual(0, today.differ);
}

test "gpu-df2-rope-reference: draft Q and K == MLX 0.33.0" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const stock = try Stock.init(&ctx);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_bundle);

    var q_count: Count = .{};
    var k_count: Count = .{};
    for ([_]u32{ 2, 3, 4, 8 }) |rows| for (positions) |pos| {
        try arena.reset();
        const heads = HQ + 2 * HKV;
        const qkv = try arena.allocTensor(&.{ @intCast(rows), heads * D }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{D}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{1}, .int32);
        fillBf16(qkv.hostSlice(u16).?, 0xDF2_38A + rows, -4.0, 4.0);
        fillBf16(q_norm.hostSlice(u16).?, 0xDF2_38B, 0.25, 2.0);
        fillBf16(k_norm.hostSlice(u16).?, 0xDF2_38C, 0.25, 2.0);
        pos_arr.hostSlice(i32).?[0] = pos;

        const q_shape = [_]i32{ HQ, @intCast(rows), D };
        const k_shape = [_]i32{ HKV, @intCast(rows), D };
        const q_raw = try arena.allocTensor(&q_shape, .bfloat16);
        const q_normed = try arena.allocTensor(&q_shape, .bfloat16);
        const q_want = try arena.allocTensor(&q_shape, .bfloat16);
        const q_out = try arena.allocTensor(&q_shape, .bfloat16);
        const k_raw = try arena.allocTensor(&k_shape, .bfloat16);
        const k_normed = try arena.allocTensor(&k_shape, .bfloat16);
        const k_want = try arena.allocTensor(&k_shape, .bfloat16);
        const k_out = try arena.allocTensor(&k_shape, .bfloat16);
        const v_out = try arena.allocTensor(&k_shape, .bfloat16);
        splitHeads(q_raw.hostSlice(u16).?, qkv.hostSlice(u16).?, rows, heads, 0, HQ);
        splitHeads(k_raw.hostSlice(u16).?, qkv.hostSlice(u16).?, rows, heads, HQ, HKV);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try stock.encode(&enc, q_raw, q_norm, q_normed, q_want, HQ, rows, pos);
        try stock.encode(&enc, k_raw, k_norm, k_normed, k_want, HKV, rows, pos);
        try dflash2.encodeQkvNormRopeWithPso(&enc, pso, .{ .q_len = rows, .eps = eps, .rope_theta = rope_theta }, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
        enc.end();
        _ = try cb.commitAndWait();
        q_count.add(q_out.hostSlice(u16).?, q_want.hostSlice(u16).?);
        k_count.add(k_out.hostSlice(u16).?, k_want.hostSlice(u16).?);
    };
    q_count.print("draft Q, today");
    k_count.print("draft K, today");
    try std.testing.expectEqual(0, q_count.differ + k_count.differ);
}
