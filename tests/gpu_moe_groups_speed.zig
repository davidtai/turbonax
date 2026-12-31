// SPDX-License-Identifier: Apache-2.0
//! The experts of one step with many rows, on the existing HINT4L kernels: today's `encodeMoeUnifiedVerify` in calls of
//! up to 16 rows against the RegDirect launches, which put the rows of one expert together.
//!
//! LAYER JUDGE NOT PROVEN: a server test decides what is served. The gain is an upper bound for HINT4v2, which unpacks
//! without a table, and it says nothing about quality.
//!
//! Both arms start from the same rows, experts and scores and end with the same output: experts, shared expert and sum.
//! The rotated input is given, because the router makes it in both cases. RegDirect also quantizes, sorts, rotates between
//! the stages and runs the shared expert as launches of its own; all of that is in its time.
//!
//! The parity test comes first: with RegDirect a row must have the same bits alone, in any place and beside any other
//! rows. Its output is only close to today's, because its activations are INT8 and today's are BF16.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const nax_int8 = @import("turbonax_nax_int8");
const dense_int8 = @import("turbonax_dense_int8");
const quant = @import("turbonax_quant");
const harness = @import("gpu_gate_harness.zig");

const moe = nax_int8.moe_unified;
const legacy = nax_int8.legacy_moe;
const route = nax_int8.prefill_route_sort;

const K: i32 = 2048;
const INTER: i32 = 512;
const TOPK: usize = 8;
const N_EXPERTS: usize = 256;
/// Rows of one of today's calls.
const CALL_ROWS: usize = moe.VERIFY_DISPATCH_MAX_M;
/// Largest relative distance (root of the summed squares) between the outputs of the two arms.
const MAX_DISTANCE: f64 = 0.05;

/// The choices of a step, made up from counts of real steps: how many different experts all rows choose together, and by
/// how many rows the most wanted one is chosen.
const Choices = struct {
    label: []const u8,
    rows: usize,
    /// Rows of one request. One call of today's kernels holds whole requests.
    per_request: usize,
    experts: usize,
    longest: usize,
};

const RACES = [_]Choices{
    .{ .label = "r16", .rows = 16, .per_request = 1, .experts = 70, .longest = 8 },
    // 9 requests: today's calls take 4 and 5 of them, 8 and 10 rows.
    .{ .label = "r18", .rows = 18, .per_request = 2, .experts = 70, .longest = 9 },
    .{ .label = "r32", .rows = 32, .per_request = 2, .experts = 96, .longest = 15 },
    .{ .label = "r64", .rows = 64, .per_request = 4, .experts = 123, .longest = 30 },
};
/// An expert with more than 32 rows needs a second tile.
const HOT: Choices = .{ .label = "hot", .rows = 64, .per_request = 4, .experts = 100, .longest = 40 };

fn countOf(place: usize, longest: usize, slope: f64) usize {
    const l: f64 = @floatFromInt(longest);
    const c: usize = @intFromFloat(@round(l * std.math.pow(f64, @floatFromInt(place + 1), -slope)));
    return std.math.clamp(c, 1, longest);
}

/// Fills `inds` with `TOPK` different experts for each row. The numbers of `c` hold exactly.
fn fillChoices(rand: std.Random, c: Choices, inds: []u32) !void {
    const total = c.rows * TOPK;
    try std.testing.expectEqual(total, inds.len);
    try std.testing.expect(c.experts <= N_EXPERTS and c.longest <= c.rows);
    try std.testing.expect(c.longest + c.experts - 1 <= total and total <= c.longest * c.experts);
    var flat: f64 = 0;
    var steep: f64 = 64;
    for (0..80) |_| {
        const slope = (flat + steep) / 2;
        var sum: usize = 0;
        for (0..c.experts) |i| sum += countOf(i, c.longest, slope);
        if (sum > total) flat = slope else steep = slope;
    }
    var counts: [N_EXPERTS]usize = undefined;
    var left = total;
    for (counts[0..c.experts], 0..) |*n, i| {
        n.* = countOf(i, c.longest, steep);
        left -= n.*;
    }
    while (left > 0) {
        for (counts[0..c.experts]) |*n| {
            if (left == 0) break;
            if (n.* == c.longest) continue;
            n.* += 1;
            left -= 1;
        }
    }

    var names: [N_EXPERTS]u32 = undefined;
    for (&names, 0..) |*n, i| n.* = @intCast(i);
    rand.shuffle(u32, &names);
    var order: [64]usize = undefined;
    for (order[0..c.rows], 0..) |*o, i| o.* = i;
    rand.shuffle(usize, order[0..c.rows]);
    // The rows of an expert follow each other in `order`, so no row gets an expert twice, and every row gets `TOPK`.
    var at: usize = 0;
    for (counts[0..c.experts], names[0..c.experts]) |n, name| {
        for (0..n) |_| {
            inds[order[at % c.rows] * TOPK + at / c.rows] = name;
            at += 1;
        }
    }
    for (0..c.rows) |r| rand.shuffle(u32, inds[r * TOPK ..][0..TOPK]);
}

const Seen = struct { experts: usize = 0, longest: usize = 0, in_groups_of_4: usize = 0, tiles: usize = 0 };

fn look(inds: []const u32) Seen {
    var counts: [N_EXPERTS]usize = @splat(0);
    for (inds) |e| counts[e] += 1;
    var s: Seen = .{};
    for (counts) |n| {
        s.experts += @intFromBool(n > 0);
        s.longest = @max(s.longest, n);
        if (n >= 4) s.in_groups_of_4 += n;
        s.tiles += std.math.divCeil(usize, n, 32) catch unreachable;
    }
    return s;
}

const Weights = struct {
    gu_w: qs.Tensor,
    gu_m: qs.Tensor,
    gu_s: qs.Tensor,
    dn_w: qs.Tensor,
    dn_m: qs.Tensor,
    dn_s: qs.Tensor,
    sgu_w: qs.Tensor,
    sgu_s: qs.Tensor,
    sdn_w: qs.Tensor,
    sdn_s: qs.Tensor,

    const BYTES: usize = 448 * 1024 * 1024;

    fn init(arena: *qs.Arena, rand: std.Random) !Weights {
        const e: i32 = @intCast(N_EXPERTS);
        const w: Weights = .{
            .gu_w = try arena.allocTensor(&.{ e, 2 * INTER, K / 2 }, .uint8),
            .gu_m = try arena.allocTensor(&.{ e, 2 * INTER, K / 256 }, .uint64),
            .gu_s = try arena.allocTensor(&.{ e, 2 * INTER, K / 256 }, .float32),
            .dn_w = try arena.allocTensor(&.{ e, K, INTER / 2 }, .uint8),
            .dn_m = try arena.allocTensor(&.{ e, K, INTER / 256 }, .uint64),
            .dn_s = try arena.allocTensor(&.{ e, K, INTER / 256 }, .float32),
            .sgu_w = try arena.allocTensor(&.{ 2 * INTER, K }, .int8),
            .sgu_s = try arena.allocTensor(&.{ K / 256, 2 * INTER }, .float32),
            .sdn_w = try arena.allocTensor(&.{ K, INTER }, .int8),
            .sdn_s = try arena.allocTensor(&.{ INTER / 256, K }, .float32),
        };
        rand.bytes(w.gu_w.hostSlice(u8).?);
        rand.bytes(w.dn_w.hostSlice(u8).?);
        for ([_]qs.Tensor{ w.gu_m, w.dn_m }) |t| rand.bytes(std.mem.sliceAsBytes(t.hostSlice(u64).?));
        for ([_]qs.Tensor{ w.sgu_w, w.sdn_w }) |t| {
            for (t.hostSlice(i8).?) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
        }
        // With these sizes the activations and the outputs are near 1.
        for ([_]qs.Tensor{ w.gu_s, w.dn_s, w.sgu_s, w.sdn_s }, [_]f32{ 6e-4, 2.5e-3, 3e-4, 1.2e-3 }) |t, size| {
            for (t.hostSlice(f32).?) |*v| v.* = size * (0.5 + rand.float(f32));
        }
        return w;
    }
};

/// What the experts of a step read.
const Rows = struct {
    n: usize,
    per_request: usize = 1,
    x: qs.Tensor,
    x_rot: qs.Tensor,
    inds: qs.Tensor,
    scores: qs.Tensor,
    gate: qs.Tensor,

    fn alloc(arena: *qs.Arena, n: usize) !Rows {
        const m: i32 = @intCast(n);
        const p: i32 = @intCast(n * TOPK);
        return .{
            .n = n,
            .x = try arena.allocTensor(&.{ m, K }, .bfloat16),
            .x_rot = try arena.allocTensor(&.{ m, K }, .bfloat16),
            .inds = try arena.allocTensor(&.{p}, .uint32),
            .scores = try arena.allocTensor(&.{p}, .bfloat16),
            .gate = try arena.allocTensor(&.{m}, .bfloat16),
        };
    }

    fn init(ctx: *qs.Context, arena: *qs.Arena, rand: std.Random, c: Choices) !Rows {
        var r = try alloc(arena, c.rows);
        r.per_request = c.per_request;
        for (r.x.hostSlice(u16).?) |*v| v.* = harness.f32ToBf16Bits(rand.float(f32) * 2 - 1);
        for (r.gate.hostSlice(u16).?) |*v| v.* = harness.f32ToBf16Bits(rand.float(f32) * 4 - 2);
        try fillChoices(rand, c, r.inds.hostSlice(u32).?);
        for (0..c.rows) |row| {
            var s: [TOPK]f32 = undefined;
            var sum: f32 = 0;
            for (&s) |*v| {
                v.* = 0.2 + rand.float(f32);
                sum += v.*;
            }
            for (r.scores.hostSlice(u16).?[row * TOPK ..][0..TOPK], s) |*d, v| d.* = harness.f32ToBf16Bits(v / sum);
        }
        try r.rotate(ctx);
        return r;
    }

    /// The given rows, in the given order.
    fn pick(self: Rows, ctx: *qs.Context, arena: *qs.Arena, rows: []const usize) !Rows {
        const r = try alloc(arena, rows.len);
        const k: usize = @intCast(K);
        for (rows, 0..) |from, to| {
            @memcpy(r.x.hostSlice(u16).?[to * k ..][0..k], self.x.hostSlice(u16).?[from * k ..][0..k]);
            @memcpy(r.inds.hostSlice(u32).?[to * TOPK ..][0..TOPK], self.inds.hostSlice(u32).?[from * TOPK ..][0..TOPK]);
            @memcpy(r.scores.hostSlice(u16).?[to * TOPK ..][0..TOPK], self.scores.hostSlice(u16).?[from * TOPK ..][0..TOPK]);
            r.gate.hostSlice(u16).?[to] = self.gate.hostSlice(u16).?[from];
        }
        try r.rotate(ctx);
        return r;
    }

    fn rotate(self: Rows, ctx: *qs.Context) !void {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = self.x, .x_rot = self.x_rot });
        enc.end();
        _ = try cb.commitAndWait();
    }
};

/// Today's kernels, in calls of up to 16 rows. Each call reads its own rows.
const Today = struct {
    sw: qs.Tensor,
    act: qs.Tensor,

    fn callsFor(rows: usize) usize {
        return std.math.divCeil(usize, rows, CALL_ROWS) catch unreachable;
    }

    fn init(arena: *qs.Arena) !Today {
        const n: i32 = @intCast(CALL_ROWS * (TOPK + 1) * @as(usize, @intCast(INTER)));
        return .{ .sw = try arena.allocTensor(&.{n}, .float32), .act = try arena.allocTensor(&.{n}, .bfloat16) };
    }

    /// Call `i` reads the weight set after the one of call `i - 1`, starting with `first_set`: in service the second call
    /// of a layer comes a whole forward pass later, when the experts of the first one have left the cache.
    fn encode(self: Today, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, sets: []const Weights, first_set: usize, r: Rows, out: qs.Tensor) !void {
        const calls = callsFor(r.n);
        const requests = r.n / r.per_request;
        const inter: u32 = @intCast(INTER);
        for (0..calls) |i| {
            const w = sets[(first_set + i) % sets.len];
            const first = requests * i / calls * r.per_request;
            const n = requests * (i + 1) / calls * r.per_request - first;
            if (i > 0) enc.memoryBarrierBuffers();
            _ = try moe.encodeMoeUnifiedVerify(dev, cache, enc, .{
                .pack = .hint4l,
                .m_rows = @intCast(n),
                .k_dim = @intCast(K),
                .h_dim = @intCast(K),
                .inter = inter,
                .ns = inter,
                .e_dim = @intCast(N_EXPERTS),
                .x_in = try r.x_rot.sliceDim0(@intCast(first), @intCast(n)),
                .inds = try r.inds.sliceDim0(@intCast(first * TOPK), @intCast(n * TOPK)),
                .scores = try r.scores.sliceDim0(@intCast(first * TOPK), @intCast(n * TOPK)),
                .gate = try r.gate.sliceDim0(@intCast(first), @intCast(n)),
                .w_gu_q = w.gu_w,
                .w_gu_ms = w.gu_m,
                .w_gu_s = w.gu_s,
                .w_sgu = w.sgu_w,
                .ws_sgu = w.sgu_s,
                .w_dn_q = w.dn_w,
                .w_dn_ms = w.dn_m,
                .w_dn_s = w.dn_s,
                .w_sdn = w.sdn_w,
                .ws_sdn = w.sdn_s,
                .sw_scratch_f32 = self.sw,
                .act_scratch = self.act,
                .out = try out.sliceDim0(@intCast(first), @intCast(n)),
            });
        }
    }
};

/// v1's RegDirect order (`moeRegDirectH4lForward`) on the v2 kernels, all rows at once. The quantizer between the stages is
/// the one that main's rule takes for so few choices, not v1's. The shared expert is the one of the prompt path and runs
/// beside the experts.
const RegDirect = struct {
    max_tiles: u32,
    xq: qs.Tensor,
    xs: qs.Tensor,
    sorted_pair: qs.Tensor,
    rmap: qs.Tensor,
    tiles: qs.Tensor,
    tile_meta: qs.Tensor,
    inv_pair: qs.Tensor,
    act_sw: qs.Tensor,
    act_q: qs.Tensor,
    act_s: qs.Tensor,
    y2: qs.Tensor,
    sh_q: qs.Tensor,
    sh_s: qs.Tensor,
    shared: qs.Tensor,

    fn init(arena: *qs.Arena, rows: usize) !RegDirect {
        const m: i32 = @intCast(rows);
        const p: i32 = @intCast(rows * TOPK);
        const max_tiles = route.parMaxTiles(@intCast(p));
        return .{
            .max_tiles = max_tiles,
            .xq = try arena.allocTensor(&.{ m, K }, .int8),
            .xs = try arena.allocTensor(&.{ K / 256, m }, .float32),
            .sorted_pair = try arena.allocTensor(&.{p}, .uint32),
            .rmap = try arena.allocTensor(&.{p}, .uint32),
            .tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32),
            .tile_meta = try arena.allocTensor(&.{4}, .uint32),
            .inv_pair = try arena.allocTensor(&.{p}, .uint32),
            .act_sw = try arena.allocTensor(&.{ p, INTER }, .bfloat16),
            .act_q = try arena.allocTensor(&.{ p, INTER }, .int8),
            .act_s = try arena.allocTensor(&.{ INTER / 256, p }, .float32),
            .y2 = try arena.allocTensor(&.{ p, K }, .bfloat16),
            .sh_q = try arena.allocTensor(&.{ m, INTER }, .int8),
            .sh_s = try arena.allocTensor(&.{ INTER / 256, m }, .float32),
            .shared = try arena.allocTensor(&.{ m, K }, .bfloat16),
        };
    }

    fn encode(self: RegDirect, dev: qs.Device, cache: *qs.PipelineCache, enc: *qs.Encoder, w: Weights, r: Rows, out: qs.Tensor) !void {
        // Compiled at the first call, as the server does at load.
        _ = try quant.prewarmQuantB256GenericFc(dev, cache, @intCast(INTER));
        _ = try quant.encodeQuantB256Fc(dev, cache, enc, .{ .x = r.x, .q = self.xq, .s = self.xs });
        _ = try route.encodeMoeRouteParFastInv(dev, cache, enc, .{
            .inds = r.inds,
            .sorted_pair = self.sorted_pair,
            .rmap = self.rmap,
            .tiles = self.tiles,
            .tile_meta = self.tile_meta,
            .inv_pair = self.inv_pair,
        });
        enc.memoryBarrierBuffers();
        _ = try legacy.encodeHint4lMoeRegdirectS1(dev, cache, enc, .{
            .xq = self.xq,
            .w_q = w.gu_w,
            .w_m = w.gu_m,
            .xs = self.xs,
            .ws = w.gu_s,
            .tiles = self.tiles,
            .tile_meta = self.tile_meta,
            .rmap = self.rmap,
            .act_sw = self.act_sw,
            .max_tiles = self.max_tiles,
        });
        _ = try nax_int8.encodeMoeDenseStage1SwigluQuantB256(dev, cache, enc, .{
            .xq = self.xq,
            .w_gu = w.sgu_w,
            .xs = self.xs,
            .ws_gu = w.sgu_s,
            .act_q = self.sh_q,
            .act_s = self.sh_s,
        });
        enc.memoryBarrierBuffers();
        // In place of `rotQuant256` of v1.
        _ = try quant.encodeQuantB256Fc(dev, cache, enc, .{ .x = self.act_sw, .q = self.act_q, .s = self.act_s });
        _ = try dense_int8.encodeDenseFold(dev, cache, enc, .{ .x = self.sh_q, .w = w.sdn_w, .xs = self.sh_s, .ws = w.sdn_s, .y = self.shared });
        enc.memoryBarrierBuffers();
        _ = try legacy.encodeHint4lMoeRegdirectS2(dev, cache, enc, .{
            .act_q = self.act_q,
            .w_dn_q = w.dn_w,
            .w_dn_m = w.dn_m,
            .act_s = self.act_s,
            .ws_dn = w.dn_s,
            .tiles = self.tiles,
            .tile_meta = self.tile_meta,
            .sorted_pair = self.sorted_pair,
            .scores = r.scores,
            .y2_sorted = self.y2,
            .max_tiles = self.max_tiles,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSumTopkSharedInv(dev, cache, enc, .{
            .y_pairs = self.y2,
            .inv_pair = self.inv_pair,
            .shared = self.shared,
            .gate = r.gate,
            .out = out,
        });
    }
};

const UNTOUCHED: u16 = 0x7FC1;

/// Runs one arm and copies its output to `got`.
fn run(ctx: *qs.Context, arena: *qs.Arena, w: Weights, r: Rows, arm: enum { today, regdirect }, got: []u16) !void {
    const out = try arena.allocTensor(&.{ @intCast(r.n), K }, .bfloat16);
    @memset(out.hostSlice(u16).?, UNTOUCHED);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    switch (arm) {
        .today => try (try Today.init(arena)).encode(ctx.dev, &ctx.pipelines, &enc, &.{w}, 0, r, out),
        .regdirect => try (try RegDirect.init(arena, r.n)).encode(ctx.dev, &ctx.pipelines, &enc, w, r, out),
    }
    enc.end();
    _ = try cb.commitAndWait();
    @memcpy(got, out.hostSlice(u16).?);
    for (got) |v| try std.testing.expect(std.math.isFinite(harness.bf16BitsToF32(v)));
}

fn distance(want: []const u16, got: []const u16) f64 {
    var off: f64 = 0;
    var all: f64 = 0;
    for (want, got) |a, b| {
        const x: f64 = harness.bf16BitsToF32(a);
        const y: f64 = harness.bf16BitsToF32(b);
        off += (x - y) * (x - y);
        all += x * x;
    }
    return @sqrt(off / all);
}

fn rowOf(all: []const u16, row: usize) []const u16 {
    const k: usize = @intCast(K);
    return all[row * k ..][0..k];
}

const WORK_BYTES: usize = 96 * 1024 * 1024;

test "gpu-moe-groups-parity: with RegDirect a row has the same bits beside any other rows" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var weights = try ctx.createArena(Weights.BYTES);
    defer weights.deinit();
    var prng = std.Random.DefaultPrng.init(0x3E4);
    const rand = prng.random();
    const w = try Weights.init(&weights, rand);
    var arena = try ctx.createArena(WORK_BYTES);
    defer arena.deinit();
    var given = try ctx.createArena(WORK_BYTES);
    defer given.deinit();

    const full = try gpa.alloc(u16, 64 * @as(usize, @intCast(K)));
    defer gpa.free(full);
    const some = try gpa.alloc(u16, full.len);
    defer gpa.free(some);

    for ([_]Choices{ RACES[RACES.len - 1], HOT }) |c| {
        try given.reset();
        const r = try Rows.init(&ctx, &given, rand, c);
        // The most wanted expert has more than 16 rows here and fewer in the small groups, so the kernels take both forms.
        try std.testing.expect(look(r.inds.hostSlice(u32).?).longest > 16);
        try arena.reset();
        try run(&ctx, &arena, w, r, .regdirect, full);

        var order: [64]usize = undefined;
        for (&order, 0..) |*o, i| o.* = i;
        // All 64 in the same order, all shuffled, 32, 18 and 16 of them, and each one alone.
        var n_compared: usize = 0;
        for ([_]usize{ 64, 64, 32, 18, 16, 1 }, 0..) |n, round| {
            if (round > 0) rand.shuffle(usize, &order);
            var first: usize = 0;
            while (first + n <= order.len) : (first += n) {
                try arena.reset();
                const rows = order[first..][0..n];
                const part = try r.pick(&ctx, &arena, rows);
                const got = some[0 .. n * @as(usize, @intCast(K))];
                try run(&ctx, &arena, w, part, .regdirect, got);
                for (rows, 0..) |row, i| {
                    errdefer std.debug.print("{s}: row {d} differs as row {d} of {d}\n", .{ c.label, row, i, n });
                    try std.testing.expectEqualSlices(u16, rowOf(full, row), rowOf(got, i));
                    n_compared += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 64 * 5 + 54), n_compared);

        // Another input for one row changes this row and no other one.
        r.x.hostSlice(u16).?[3 * @as(usize, @intCast(K)) + 7] ^= 0x8000;
        try r.rotate(&ctx);
        try arena.reset();
        try run(&ctx, &arena, w, r, .regdirect, some);
        for (0..r.n) |row| {
            try std.testing.expectEqual(row != 3, std.mem.eql(u16, rowOf(full, row), rowOf(some, row)));
        }
        std.debug.print("[moe groups] {s}: {d} rows compared, all bits equal\n", .{ c.label, n_compared });
    }
}

test "gpu-moe-groups-parity: both arms of the race do the same work" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var weights = try ctx.createArena(Weights.BYTES);
    defer weights.deinit();
    var prng = std.Random.DefaultPrng.init(0x5A3E);
    const rand = prng.random();
    const w = try Weights.init(&weights, rand);
    var arena = try ctx.createArena(WORK_BYTES);
    defer arena.deinit();
    const k: usize = @intCast(K);
    const today = try gpa.alloc(u16, 64 * k);
    defer gpa.free(today);
    const new = try gpa.alloc(u16, 64 * k);
    defer gpa.free(new);

    for (RACES) |c| {
        try arena.reset();
        const r = try Rows.init(&ctx, &arena, rand, c);
        const s = look(r.inds.hostSlice(u32).?);
        try std.testing.expectEqual(c.experts, s.experts);
        try std.testing.expectEqual(c.longest, s.longest);
        const n = c.rows * k;
        try run(&ctx, &arena, w, r, .today, today[0..n]);
        try run(&ctx, &arena, w, r, .regdirect, new[0..n]);
        var worst: f64 = 0;
        for (0..c.rows) |row| worst = @max(worst, distance(rowOf(today, row), rowOf(new, row)));
        std.debug.print("[moe groups] {s}: {d} different experts, longest {d}, {d} tiles, {d:.1} % of the choices in groups of 4 or more; largest distance of a row {d:.4}\n", .{
            c.label, s.experts, s.longest, s.tiles, 100 * @as(f64, @floatFromInt(s.in_groups_of_4)) / @as(f64, @floatFromInt(c.rows * TOPK)), worst,
        });
        try std.testing.expect(worst <= MAX_DISTANCE);
        // The check sees a missing piece: without the shared expert, or with one expert less, the distance is far larger.
        for (0..2) |missing| {
            const rows = try r.pick(&ctx, &arena, &.{0});
            if (missing == 0) {
                rows.gate.hostSlice(u16).?[0] = harness.f32ToBf16Bits(-80);
            } else {
                rows.scores.hostSlice(u16).?[0] = 0;
            }
            try run(&ctx, &arena, w, rows, .regdirect, new[0..k]);
            try std.testing.expect(distance(rowOf(today, 0), new[0..k]) > MAX_DISTANCE);
        }
    }
}

/// A device whose compiler adds an unused type to every text. The served encoders then make the control's copy: the same
/// code and constants, but a program of its own.
const CopyDevice = struct {
    const Compiled = qs.backend.CompiledKernel;
    const SUFFIX = "\nnamespace { struct paired_copy_today { int unused; }; }\n";
    var real: *const qs.backend.VTable = undefined;
    var table: qs.backend.VTable = undefined;

    fn of(dev: qs.Device) qs.Device {
        real = dev.vt;
        table = dev.vt.*;
        table.kernelCompile = compile;
        table.kernelCompileFc = compileFc;
        var copy = dev;
        copy.vt = &table;
        return copy;
    }

    fn text(source: []const u8) qs.Error![]u8 {
        return std.mem.concat(std.testing.allocator, u8, &.{ source, SUFFIX }) catch error.OutOfMemory;
    }

    fn compile(dev: *anyopaque, lang: qs.KernelLanguage, source: []const u8, name: [:0]const u8, mode: qs.MathMode) qs.Error!Compiled {
        const copy = try text(source);
        defer std.testing.allocator.free(copy);
        return real.kernelCompile(dev, lang, copy, name, mode);
    }

    fn compileFc(dev: *anyopaque, lang: qs.KernelLanguage, source: []const u8, name: [:0]const u8, mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!Compiled {
        const copy = try text(source);
        defer std.testing.allocator.free(copy);
        return real.kernelCompileFc.?(dev, lang, copy, name, mode, fc);
    }
};

/// Weight sets. Each launch of the experts in a command buffer uses the next one, today's calls as well as RegDirect's
/// single pass, so that the experts come from memory, not from the cache.
const N_LAYERS = 4;

const SpeedArm = struct {
    ctx: *qs.Context,
    copy_dev: qs.Device,
    today_cache: qs.PipelineCache,
    copy_cache: qs.PipelineCache,
    new_cache: qs.PipelineCache,
    weights: [N_LAYERS]Weights,
    rows: [N_LAYERS]Rows,
    today: Today,
    regdirect: RegDirect,
    out: qs.Tensor,

    const Which = enum { today, copy, new };

    fn encode(a: *@This(), comptime which: Which, enc: *qs.Encoder, step: usize) !void {
        const r = a.rows[step % N_LAYERS];
        const first_set = step * Today.callsFor(r.n);
        switch (which) {
            .today => try a.today.encode(a.ctx.dev, &a.today_cache, enc, &a.weights, first_set, r, a.out),
            .copy => try a.today.encode(a.copy_dev, &a.copy_cache, enc, &a.weights, first_set, r, a.out),
            .new => try a.regdirect.encode(a.ctx.dev, &a.new_cache, enc, a.weights[step % N_LAYERS], r, a.out),
        }
    }

    /// Encoding compiles the pipelines. Nothing runs: the command buffer is dropped.
    fn Make(comptime which: Which) type {
        return struct {
            fn make(a: *SpeedArm) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                defer enc.end();
                try a.encode(which, &enc, 0);
            }

            fn run(a: *SpeedArm, batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |i| {
                    if (i > 0) enc.memoryBarrierBuffers();
                    try a.encode(which, &enc, i);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };
    }
};

test "gpu-moe-groups-paired: RegDirect against today's calls of 16 rows" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const race = try harness.pairedCase(Choices, &RACES);
    var arena = try ctx.createArena(N_LAYERS * Weights.BYTES + WORK_BYTES);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5EED);
    const rand = prng.random();
    var arm: SpeedArm = .{
        .ctx = &ctx,
        .copy_dev = CopyDevice.of(ctx.dev),
        .today_cache = .init(gpa),
        .copy_cache = .init(gpa),
        .new_cache = .init(gpa),
        .weights = undefined,
        .rows = undefined,
        .today = try .init(&arena),
        .regdirect = try .init(&arena, race.rows),
        .out = try arena.allocTensor(&.{ @intCast(race.rows), K }, .bfloat16),
    };
    defer arm.today_cache.deinit();
    defer arm.copy_cache.deinit();
    defer arm.new_cache.deinit();
    for (&arm.weights, &arm.rows) |*w, *r| {
        w.* = try .init(&arena, rand);
        r.* = try .init(&ctx, &arena, rand, race);
    }
    std.debug.print("[moe groups] LAYER JUDGE NOT PROVEN; HINT4L, an upper bound for HINT4v2; says nothing about quality\n", .{});

    // No retries: the paired gate counts a noisy row too, and averages over its processes.
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 8_000_000.0, .initial_batch = N_LAYERS, .max_noise_retries = 0 };
    const T = SpeedArm.Make(.today);
    const C = SpeedArm.Make(.copy);
    const N = SpeedArm.Make(.new);
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "today", .make = T.make },
        .{ .name = "copy", .make = C.make },
        .{ .name = "regdirect", .make = N.make },
    });
    _ = try gate.time(gpa, .control, race.label, &arm, T.run, C.run, &.{}, cfg);
    _ = try gate.time(gpa, .pair, race.label, &arm, T.run, N.run, &.{}, cfg);
    try gate.finish(1, "moe_groups");
    try harness.doneSpeedGate();
    speed_done = true;
}
