// SPDX-License-Identifier: Apache-2.0
//! HINT4L experts of a drafted check step (2 to 8 rows) against plain decode, one row at a time (qwen4#84).
//!
//! The reference is what plain decode runs: `encodeHint4lMoeDecodeS1SharedFast` and
//! `encodeHint4lMoeDecodeS2WsumInlineShared` with one row. Every output bit must be the same.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");

const dec = nax_int8.hint4l_moe_decode;
const E = 64;
const TOPK = 8;

fn view(t: qs.Tensor, byte_off: usize, dims: []const i32, dt: qs.DType) !qs.Tensor {
    return qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_off, t.hostPtr().? + byte_off, dims, dt);
}

const Values = enum {
    /// Random inputs and scales.
    random,
    /// Small integers and scales that are powers of two: the sums are exact, and many of them lie half way between
    /// two bf16 values.
    ties,
};

const Weights = struct {
    gu_w: qs.Tensor,
    gu_m: qs.Tensor,
    gu_s: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_s: qs.Tensor,

    fn init(a: *qs.Arena, r: std.Random, values: Values) !Weights {
        const w: Weights = .{
            .gu_w = try a.allocTensor(&.{ E, 1024, 1024 }, .uint8),
            .gu_m = try a.allocTensor(&.{ E, 1024, 8 }, .uint64),
            .gu_s = try a.allocTensor(&.{ E, 1024, 8 }, .float32),
            .sgu_w = try a.allocTensor(&.{ 1024, 2048 }, .int8),
            .sgu_s = try a.allocTensor(&.{ 8, 1024 }, .float32),
        };
        for ([_]qs.Tensor{ w.gu_w, w.gu_m, w.sgu_w }) |t| r.bytes(t.hostPtr().?[0..t.nbytes()]);
        for ([_]qs.Tensor{ w.gu_s, w.sgu_s }) |t| {
            for (t.hostSlice(f32).?) |*v| v.* = switch (values) {
                .random => 0.0005 + r.float(f32) * 0.0005,
                .ties => 1.0 / 1024.0,
            };
        }
        return w;
    }
};

fn fillX(t: qs.Tensor, r: std.Random, values: Values) void {
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(switch (values) {
        .random => (r.float(f32) * 2.0 - 1.0) * 4.0,
        .ties => @floatFromInt(r.intRangeAtMost(i32, -2, 2)),
    });
}

/// The expert lists of the rows. 0 to 8: this many experts are shared by all rows, each at another place in every row's
/// list; the others are the row's own while there are enough. 9 and 10: 8 random experts of 20 or 12, so that many
/// experts are shared by some rows only.
const LISTS = TOPK + 3;

fn fillInds(inds: []u32, list: usize) void {
    if (list <= TOPK) {
        for (inds, 0..) |*v, i| {
            const row = i / TOPK;
            const place = (i % TOPK * (2 * row + 1) + row) % TOPK;
            v.* = @intCast((if (place < list) place else row * TOPK + place) % E);
        }
        return;
    }
    var pool: [20]u32 = undefined;
    for (&pool, 0..) |*v, i| v.* = @intCast(i);
    var prng = std.Random.DefaultPrng.init(0x84_7004 + list);
    const n: usize = if (list == TOPK + 1) 20 else 12;
    for (0..inds.len / TOPK) |row| {
        prng.random().shuffle(u32, pool[0..n]);
        @memcpy(inds[row * TOPK ..][0..TOPK], pool[0..TOPK]);
    }
}

const Step = struct {
    ctx: *qs.Context,
    cb: qs.CommandBuffer,
    enc: qs.Encoder,

    fn begin(ctx: *qs.Context) !Step {
        var cb = try ctx.beginCommandBuffer(false);
        const enc = try cb.beginComputeConcurrent();
        return .{ .ctx = ctx, .cb = cb, .enc = enc };
    }

    fn end(self: *Step) !void {
        self.enc.end();
        _ = try self.cb.commitAndWait();
    }
};

test "gpu-hint4l-check-rows: grouped stage 1 has plain decode's bits for the routed experts" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    var failed = false;
    for (std.enums.values(Values)) |values| {
        var arena = try ctx.createArena(192 * 1024 * 1024);
        defer arena.deinit();
        var prng = std.Random.DefaultPrng.init(0x84_7001);
        const r = prng.random();
        const w = try Weights.init(&arena, r, values);

        var half_way: usize = 0;
        // Two and three rows run decode's own kernel.
        for (4..9) |m| {
            const n: i32 = @intCast(m);
            const x = try arena.allocTensor(&.{ n, 2048 }, .bfloat16);
            fillX(x, r, values);
            const inds = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const active = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const off = try arena.allocTensor(&.{n * TOPK + 1}, .uint32);
            const n_active = try arena.allocTensor(&.{1}, .uint32);
            const pairs = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const y = try arena.allocTensor(&.{ n * TOPK, 1024 }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ n * (TOPK + 1), 1024 }, .bfloat16);
            for (0..LISTS) |common| {
                fillInds(inds.hostSlice(u32).?, common);
                @memset(y.hostSlice(u16).?, 0x7FC0);
                @memset(y1.hostSlice(u16).?, 0x7FC0);

                var step = try Step.begin(&ctx);
                _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &step.enc, .{ .inds = inds, .active_exp = active, .exp_off = off, .num_active = n_active, .sorted_pair = pairs });
                step.enc.memoryBarrierBuffers();
                _ = try nax_int8.encodeHint4lMoeGroupedS1(ctx.dev, &ctx.pipelines, &step.enc, .{
                    .x_rot = x,
                    .w = w.gu_w,
                    .ms = w.gu_m,
                    .ws = w.gu_s,
                    .active_exp = active,
                    .exp_off = off,
                    .num_active = n_active,
                    .sorted_pair = pairs,
                    .y = y,
                });
                for (0..m) |row| {
                    _ = try dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &step.enc, .{
                        .x_rot = try view(x, row * 2048 * 2, &.{ 1, 2048 }, .bfloat16),
                        .w = w.gu_w,
                        .ms = w.gu_m,
                        .ws = w.gu_s,
                        .inds = try view(inds, row * TOPK * 4, &.{TOPK}, .uint32),
                        .w_sgu = w.sgu_w,
                        .ws_sgu = w.sgu_s,
                        .y = try view(y1, row * (TOPK + 1) * 1024 * 2, &.{ TOPK + 1, 1024 }, .bfloat16),
                    });
                }
                try step.end();

                var bad: usize = 0;
                const got = y.hostSlice(u16).?;
                const want = y1.hostSlice(u16).?;
                for (0..m) |row| {
                    for (got[row * TOPK * 1024 ..][0 .. TOPK * 1024], want[row * (TOPK + 1) * 1024 ..][0 .. TOPK * 1024]) |g, d| {
                        if (!std.math.isFinite(qs.bf16ToF32(d))) return error.TestUnexpectedResult;
                        if (g != d) bad += 1;
                    }
                }
                if (values == .ties) half_way += countHalfWay(x, w, inds.hostSlice(u32).?, m);
                if (bad > 0) {
                    failed = true;
                    std.debug.print("[hint4l check rows] stage 1, {s}, {d} rows, expert lists {d}: {d} of {d} values differ\n", .{ @tagName(values), m, common, bad, m * TOPK * 1024 });
                }
            }
        }
        // The tie rows prove something only if ties are there.
        if (values == .ties) {
            std.debug.print("[hint4l check rows] stage 1: {d} sums half way between two bf16 values\n", .{half_way});
            try std.testing.expect(half_way > 100);
        }
    }
    try std.testing.expect(!failed);
}

const Down = struct {
    w: qs.Tensor,
    m: qs.Tensor,
    s: qs.Tensor,
    sh_w: qs.Tensor,
    sh_s: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,
};

/// Stage 1, activation and stage 2 of plain decode for one row.
fn encodeDecodeRow(ctx: *qs.Context, enc: *qs.Encoder, stage: usize, row: usize, x: qs.Tensor, inds: qs.Tensor, w: Weights, d: Down, y: qs.Tensor, act: qs.Tensor, out: qs.Tensor) !void {
    const y1 = try view(y, row * (TOPK + 1) * 1024 * 2, &.{ TOPK + 1, 1024 }, .bfloat16);
    const a1 = try view(act, row * (TOPK + 1) * 512 * 2, &.{ TOPK + 1, 512 }, .bfloat16);
    const ids = try view(inds, row * TOPK * 4, &.{TOPK}, .uint32);
    switch (stage) {
        0 => _ = try dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, enc, .{
            .x_rot = try view(x, row * 2048 * 2, &.{ 1, 2048 }, .bfloat16),
            .w = w.gu_w,
            .ms = w.gu_m,
            .ws = w.gu_s,
            .inds = ids,
            .w_sgu = w.sgu_w,
            .ws_sgu = w.sgu_s,
            .y = y1,
        }),
        1 => _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, enc, .{ .y1 = y1, .act_rot = a1 }),
        else => _ = try dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, enc, .{
            .act_rot = a1,
            .w_dn = d.w,
            .ms_dn = d.m,
            .ws_dn = d.s,
            .inds = ids,
            .scores = try view(d.scores, row * TOPK * 2, &.{TOPK}, .bfloat16),
            .w_sdn = d.sh_w,
            .ws_sdn = d.sh_s,
            .gate = try view(d.gate, row * 2, &.{1}, .bfloat16),
            .out = try view(out, row * 2048 * 2, &.{ 1, 2048 }, .bfloat16),
        }),
    }
}

test "gpu-hint4l-check-rows: all stages have plain decode's bits, and repeat them" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const RUNS = 20;
    var failed = false;
    for (std.enums.values(Values)) |values| {
        var arena = try ctx.createArena(256 * 1024 * 1024);
        defer arena.deinit();
        var prng = std.Random.DefaultPrng.init(0x84_7002);
        const r = prng.random();
        const w = try Weights.init(&arena, r, values);
        var d: Down = .{
            .w = try arena.allocTensor(&.{ E, 2048, 256 }, .uint8),
            .m = try arena.allocTensor(&.{ E, 2048, 2 }, .uint64),
            .s = try arena.allocTensor(&.{ E, 2048, 2 }, .float32),
            .sh_w = try arena.allocTensor(&.{ 2048, 512 }, .int8),
            .sh_s = try arena.allocTensor(&.{ 2, 2048 }, .float32),
            .scores = undefined,
            .gate = undefined,
        };
        for ([_]qs.Tensor{ d.w, d.m, d.sh_w }) |t| r.bytes(t.hostPtr().?[0..t.nbytes()]);
        for ([_]qs.Tensor{ d.s, d.sh_s }) |t| {
            for (t.hostSlice(f32).?) |*v| v.* = if (values == .random) 0.0005 + r.float(f32) * 0.0005 else 1.0 / 1024.0;
        }

        for (4..9) |m| {
            const n: i32 = @intCast(m);
            const x = try arena.allocTensor(&.{ n, 2048 }, .bfloat16);
            fillX(x, r, values);
            d.scores = try arena.allocTensor(&.{n * TOPK}, .bfloat16);
            for (d.scores.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(if (values == .random) r.float(f32) * 0.25 else 0.125);
            d.gate = try arena.allocTensor(&.{n}, .bfloat16);
            for (d.gate.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(if (values == .random) r.float(f32) * 4 - 2 else 0);
            const inds = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const active = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const off = try arena.allocTensor(&.{n * TOPK + 1}, .uint32);
            const n_active = try arena.allocTensor(&.{1}, .uint32);
            const pairs = try arena.allocTensor(&.{n * TOPK}, .uint32);
            const y = try arena.allocTensor(&.{ n * (TOPK + 1), 1024 }, .bfloat16);
            const act = try arena.allocTensor(&.{ n * (TOPK + 1), 512 }, .bfloat16);
            const out = try arena.allocTensor(&.{ n, 2048 }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ n * (TOPK + 1), 1024 }, .bfloat16);
            const act1 = try arena.allocTensor(&.{ n * (TOPK + 1), 512 }, .bfloat16);
            const out1 = try arena.allocTensor(&.{ n, 2048 }, .bfloat16);
            const first = try alloc.alloc(u16, m * 2048);
            defer alloc.free(first);

            for (0..LISTS) |common| {
                fillInds(inds.hostSlice(u32).?, common);
                {
                    var step = try Step.begin(&ctx);
                    for (0..3) |stage| {
                        for (0..m) |row| try encodeDecodeRow(&ctx, &step.enc, stage, row, x, inds, w, d, y1, act1, out1);
                        step.enc.memoryBarrierBuffers();
                    }
                    try step.end();
                }
                var changed: usize = 0;
                for (0..RUNS) |run| {
                    for ([_]qs.Tensor{ y, act, out }) |t| @memset(t.hostSlice(u16).?, 0x7FC0);
                    var step = try Step.begin(&ctx);
                    const enc = &step.enc;
                    const pc = &ctx.pipelines;
                    _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, pc, enc, .{ .inds = inds, .active_exp = active, .exp_off = off, .num_active = n_active, .sorted_pair = pairs });
                    _ = try dec.encodeHint4lMoeDecodeS1SharedRows(ctx.dev, pc, enc, .{
                        .x_rot = x,
                        .w_sgu = w.sgu_w,
                        .ws_sgu = w.sgu_s,
                        .y = try view(y, m * TOPK * 1024 * 2, &.{ n, 1024 }, .bfloat16),
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeHint4lMoeGroupedS1(ctx.dev, pc, enc, .{
                        .x_rot = x,
                        .w = w.gu_w,
                        .ms = w.gu_m,
                        .ws = w.gu_s,
                        .active_exp = active,
                        .exp_off = off,
                        .num_active = n_active,
                        .sorted_pair = pairs,
                        .y = try view(y, 0, &.{ n * TOPK, 1024 }, .bfloat16),
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeSwigluRot(ctx.dev, pc, enc, .{ .y1 = y, .act_rot = act });
                    enc.memoryBarrierBuffers();
                    _ = try dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, pc, enc, .{
                        .act_rot = act,
                        .w_dn = d.w,
                        .ms_dn = d.m,
                        .ws_dn = d.s,
                        .inds = inds,
                        .scores = d.scores,
                        .w_sdn = d.sh_w,
                        .ws_sdn = d.sh_s,
                        .gate = d.gate,
                        .out = out,
                    });
                    try step.end();
                    if (run == 0) {
                        @memcpy(first, out.hostSlice(u16).?);
                    } else if (!std.mem.eql(u16, first, out.hostSlice(u16).?)) changed += 1;
                }

                var bad: usize = 0;
                var bad_shared: usize = 0;
                for (first, out1.hostSlice(u16).?) |g, want| {
                    if (!std.math.isFinite(qs.bf16ToF32(want))) return error.TestUnexpectedResult;
                    if (g != want) bad += 1;
                }
                for (0..m) |row| {
                    const got = y.hostSlice(u16).?[(m * TOPK + row) * 1024 ..][0..1024];
                    const want = y1.hostSlice(u16).?[(row * (TOPK + 1) + TOPK) * 1024 ..][0..1024];
                    for (got, want) |g, v| bad_shared += @intFromBool(g != v);
                }
                if (bad + bad_shared + changed > 0) {
                    failed = true;
                    std.debug.print("[hint4l check rows] all stages, {s}, {d} rows, expert lists {d}: {d} of {d} outputs differ, {d} values of the shared expert's stage 1 differ, {d} of {d} repeats changed\n", .{ @tagName(values), m, common, bad, m * 2048, bad_shared, changed, RUNS - 1 });
                }
            }
        }
    }
    try std.testing.expect(!failed);
}

test "gpu-hint4l-check-rows: another sum order in the shared expert's stage 1 is seen" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_7003);
    const r = prng.random();
    const w = try Weights.init(&arena, r, .random);

    const M = 8;
    const x = try arena.allocTensor(&.{ M, 2048 }, .bfloat16);
    fillX(x, r, .random);
    // Large products that cancel: the rest of each sum depends on the order in which the kernel adds.
    const xs = x.hostSlice(u16).?;
    const ws = w.sgu_w.hostSlice(i8).?;
    @memset(w.sgu_s.hostSlice(f32).?, 1.0 / 2048.0);
    for (0..1016) |k| {
        for (0..1024) |n| ws[n * 2048 + k + 1024] = ws[n * 2048 + k];
        for (0..M) |row| {
            const v = (r.float(f32) * 2.0 - 1.0) * 30000.0;
            xs[row * 2048 + k] = qs.f32ToBf16(v);
            xs[row * 2048 + k + 1024] = qs.f32ToBf16(-v);
        }
    }

    const want = try harness.allocGuardedTensor(&arena, &.{ M, 1024 }, .bfloat16, false);
    const got = try harness.allocGuardedTensor(&arena, &.{ M, 1024 }, .bfloat16, true);
    const inds = try arena.allocTensor(&.{M * TOPK}, .uint32);
    fillInds(inds.hostSlice(u32).?, 0);
    const y1 = try arena.allocTensor(&.{ M * (TOPK + 1), 1024 }, .bfloat16);
    {
        var step = try Step.begin(&ctx);
        for (0..M) |row| {
            _ = try dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &step.enc, .{
                .x_rot = try view(x, row * 2048 * 2, &.{ 1, 2048 }, .bfloat16),
                .w = w.gu_w,
                .ms = w.gu_m,
                .ws = w.gu_s,
                .inds = try view(inds, row * TOPK * 4, &.{TOPK}, .uint32),
                .w_sgu = w.sgu_w,
                .ws_sgu = w.sgu_s,
                .y = try view(y1, row * (TOPK + 1) * 1024 * 2, &.{ TOPK + 1, 1024 }, .bfloat16),
            });
        }
        try step.end();
    }
    for (0..M) |row| {
        @memcpy(want.view.hostSlice(u16).?[row * 1024 ..][0..1024], y1.hostSlice(u16).?[(row * (TOPK + 1) + TOPK) * 1024 ..][0..1024]);
    }

    const bundle = dec.HINT4L_DECODE_S1_SHARED_ROWS_BUNDLE;
    const spec: dec.Hint4lDecodeS1SharedRowsSpec = .{ .x_rot = x, .w_sgu = w.sgu_w, .ws_sgu = w.sgu_s, .y = got.view };
    // The suite first runs the kernel as it is, which must have plain decode's bits on this input too.
    try harness.runGpuMutantSuite(
        dec.Hint4lDecodeS1SharedRowsSpec,
        alloc,
        &ctx,
        "hint4l_s1_shared_rows",
        bundle.fn_name_z,
        bundle.msl_source orelse return error.MissingMslSource,
        bundle.math_mode,
        &.{.{ .name = "y", .v1 = want, .v2 = got }},
        &.{.{
            .patch = .{
                .name = "exact_variant_of_the_shared_hook",
                .site_class = .reduction,
                .needle = "template maybe_run_shared<false>(",
                .replacement = "template maybe_run_shared<true>(",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }},
        spec,
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, s: dec.Hint4lDecodeS1SharedRowsSpec) !void {
                var step = try Step.begin(c);
                _ = try dec.encodeHint4lMoeDecodeS1SharedRowsWithPso(&step.enc, pso, s);
                try step.end();
            }
        }.run,
    );
}

test "gpu-hint4l-check-rows: a parked product of another expert is seen" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x84_7005);
    const r = prng.random();

    const M = 8;
    const want = try harness.allocGuardedTensor(&arena, &.{ M, 2048 }, .bfloat16, false);
    const got = try harness.allocGuardedTensor(&arena, &.{ M, 2048 }, .bfloat16, true);
    const spec: dec.Hint4lDecodeS2Spec = .{
        .act_rot = try arena.allocTensor(&.{ M * (TOPK + 1), 512 }, .bfloat16),
        .w_dn = try arena.allocTensor(&.{ E, 2048, 256 }, .uint8),
        .ms_dn = try arena.allocTensor(&.{ E, 2048, 2 }, .uint64),
        .ws_dn = try arena.allocTensor(&.{ E, 2048, 2 }, .float32),
        .inds = try arena.allocTensor(&.{M * TOPK}, .uint32),
        .scores = try arena.allocTensor(&.{M * TOPK}, .bfloat16),
        .w_sdn = try arena.allocTensor(&.{ 2048, 512 }, .int8),
        .ws_sdn = try arena.allocTensor(&.{ 2, 2048 }, .float32),
        .gate = try arena.allocTensor(&.{M}, .bfloat16),
        .out = got.view,
    };
    fillX(spec.act_rot, r, .random);
    for ([_]qs.Tensor{ spec.w_dn, spec.ms_dn, spec.w_sdn }) |t| r.bytes(t.hostPtr().?[0..t.nbytes()]);
    for ([_]qs.Tensor{ spec.ws_dn, spec.ws_sdn }) |t| {
        for (t.hostSlice(f32).?) |*v| v.* = 0.0005 + r.float(f32) * 0.0005;
    }
    for (spec.scores.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.05 + r.float(f32) * 0.2);
    for (spec.gate.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(r.float(f32) * 4 - 2);
    // All rows have the same 8 experts, so that every place for a parked product is used.
    fillInds(spec.inds.hostSlice(u32).?, TOPK);

    // Plain decode takes a row's 8 routed activations and the shared one behind them.
    const act1 = try arena.allocTensor(&.{ M * (TOPK + 1), 512 }, .bfloat16);
    const act = spec.act_rot.hostSlice(u16).?;
    for (0..M) |row| {
        const dst = act1.hostSlice(u16).?[row * (TOPK + 1) * 512 ..][0 .. (TOPK + 1) * 512];
        @memcpy(dst[0 .. TOPK * 512], act[row * TOPK * 512 ..][0 .. TOPK * 512]);
        @memcpy(dst[TOPK * 512 ..], act[(M * TOPK + row) * 512 ..][0..512]);
    }
    {
        var step = try Step.begin(&ctx);
        for (0..M) |row| {
            var one = spec;
            one.act_rot = try view(act1, row * (TOPK + 1) * 512 * 2, &.{ TOPK + 1, 512 }, .bfloat16);
            one.inds = try view(spec.inds, row * TOPK * 4, &.{TOPK}, .uint32);
            one.scores = try view(spec.scores, row * TOPK * 2, &.{TOPK}, .bfloat16);
            one.gate = try view(spec.gate, row * 2, &.{1}, .bfloat16);
            one.out = try view(want.view, row * 2048 * 2, &.{ 1, 2048 }, .bfloat16);
            _ = try dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &step.enc, one);
        }
        try step.end();
    }

    const bundle = try dec.stage2BundleForM(M);
    try harness.runGpuMutantSuite(
        dec.Hint4lDecodeS2Spec,
        alloc,
        &ctx,
        "hint4l_s2_rows",
        bundle.fn_name_z,
        bundle.msl_source orelse return error.MissingMslSource,
        bundle.math_mode,
        &.{.{ .name = "out", .v1 = want, .v2 = got }},
        &.{.{
            .patch = .{
                .name = "parked_product_of_the_neighbour",
                .site_class = .indexing,
                .needle = "parked[(pair - first_parked) * 256u + tid]",
                .replacement = "parked[((pair - first_parked) ^ 1u) * 256u + tid]",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }},
        spec,
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, s: dec.Hint4lDecodeS2Spec) !void {
                var step = try Step.begin(c);
                _ = try dec.encodeHint4lMoeDecodeS2WsumInlineSharedWithPso(&step.enc, pso, s);
                try step.end();
            }
        }.run,
    );
}

/// The upper half of each row of the kernels' weight table; the lower half is its mirror image.
const LUT_HIGH = [16][8]i64{
    .{ 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ 6, 18, 31, 44, 58, 75, 91, 127 },
};

/// Sums of the first 64 outputs of every pair that are exactly half way between two bf16 values. All terms are integers
/// times 2^-10, so the f64 sum is exact.
fn countHalfWay(x: qs.Tensor, w: Weights, inds: []const u32, m: usize) usize {
    var n: usize = 0;
    for (0..m * TOPK) |pair| {
        const ex: usize = inds[pair];
        const xs = x.hostSlice(u16).?[(pair / TOPK) * 2048 ..][0..2048];
        for (0..64) |out| {
            const row = ex * 1024 + out;
            const packed4 = w.gu_w.hostSlice(u8).?[row * 1024 ..][0..1024];
            const micro = w.gu_m.hostSlice(u64).?[row * 8 ..][0..8];
            var sum: i64 = 0;
            for (xs, 0..) |xv, k| {
                const nibble: u8 = if (k % 2 == 0) packed4[k / 2] & 0xF else packed4[k / 2] >> 4;
                const scale: usize = @intCast((micro[k / 256] >> @intCast(4 * ((k % 256) / 16))) & 0xF);
                const weight: i64 = if (nibble < 8) -LUT_HIGH[scale][7 - nibble] else LUT_HIGH[scale][nibble - 8];
                sum += weight * @as(i64, @intFromFloat(qs.bf16ToF32(xv)));
            }
            const mag: u64 = @abs(sum);
            if (mag < 256) continue;
            const drop: u6 = @intCast(63 - @clz(mag) - 7);
            if (mag & ((@as(u64, 1) << drop) - 1) == @as(u64, 1) << (drop - 1)) n += 1;
        }
    }
    return n;
}
