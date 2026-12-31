// SPDX-License-Identifier: Apache-2.0
//! Score and select of many requests in one launch each, against single requests on the served kernels, bit for bit.
//!
//! The reference runs `encodeScoreDecode` or `encodeScoreDecodeExtra` and then `encodeSelectPackedFc` once per request,
//! on that request's slices. Scores outside a request's rows and blocks must keep their old bits.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");
const commit = @import("gpu_qsa_requests_parity.zig");

const requests_mod = qsa.many_requests;
const Request = requests_mod.Request;

const HEADS: usize = 4;
const IDX: usize = 128;
const TAIL_CAP: usize = 4;
const TOPK: usize = 512;
/// Three tail tokens and twelve rows complete at most three blocks.
const MAX_EXTRA: usize = 3;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000_000.0;
const UNTOUCHED: u32 = 0x7FC0_1234;

const Shape = struct {
    label: []const u8,
    n_requests: usize,
    places: usize,
    /// Pooled blocks of a request: from `nb_min` to `pool_cap`.
    nb_min: u32 = TOPK,
    pool_cap: u32 = 640,
    max_rows: u32 = 8,
};

fn view(base: qs.Tensor, first: usize, shape: []const i32) !qs.Tensor {
    const bytes = first * base.dtype.byteSize();
    const host: [*]u8 = @ptrCast(base.hostPtr().?);
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset() + bytes, host + bytes, shape, base.dtype);
    v.owner = base.owner;
    return v;
}

/// Fills the entries of one request as qwen4 does for a tree: `parents[r]` is the row before row `r`, or null.
fn fillExtraTables(vflags: []i32, gids: []i32, parents: []const ?u32, tail: u32, extra: u32) void {
    const rows = parents.len;
    for (0..rows) |row| {
        var path: [requests_mod.MAX_ROWS]u32 = undefined;
        var depth: usize = 0;
        var node: ?u32 = @intCast(row);
        while (node) |n| : (node = parents[n]) {
            path[depth] = n;
            depth += 1;
        }
        for (0..extra) |block| {
            const entry = block * rows + row;
            const visible = (block + 1) * 4 <= tail + depth;
            vflags[entry] = @intFromBool(visible);
            for (0..4) |j| {
                const token = block * 4 + j;
                gids[entry * 4 + j] = if (!visible)
                    0
                else if (token < tail)
                    @intCast(token)
                else
                    @intCast(tail + path[depth - 1 - (token - tail)]);
            }
        }
    }
}

const ScoreCase = struct {
    spec: requests_mod.ScoreSelectRequestsSpec,
    want_scores: qs.Tensor,
    want_ids: qs.Tensor,

    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: Shape, seed: u64) !ScoreCase {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        const order = try gpa.alloc(u32, s.places);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        rand.shuffle(u32, order);

        const requests = try gpa.alloc(Request, s.n_requests);
        errdefer gpa.free(requests);
        const extra_blocks = try gpa.alloc(u32, s.n_requests);
        errdefer gpa.free(extra_blocks);
        const parents = try gpa.alloc(?u32, s.n_requests * s.max_rows);
        defer gpa.free(parents);
        var m_tot: u32 = 0;
        var nb_max: u32 = 0;
        for (requests, extra_blocks, 0..) |*r, *extra, i| {
            const rows = if (i == 0) s.max_rows else rand.intRangeAtMost(u32, 1, s.max_rows);
            // The last request has the longest history, so the others leave threadgroups without work.
            const nb = if (i + 1 == s.n_requests) s.pool_cap else rand.intRangeAtMost(u32, s.nb_min, s.pool_cap);
            const tail: u32 = @intCast((i + 3) % 4);
            // Even requests draft a chain, odd ones a tree.
            var depths: [requests_mod.MAX_ROWS]u32 = undefined;
            var max_depth: u32 = 0;
            for (parents[m_tot..][0..rows], 0..) |*parent, row| {
                parent.* = if (row == 0) null else if (i % 2 == 0) @intCast(row - 1) else rand.uintLessThan(u32, @intCast(row));
                depths[row] = if (parent.*) |up| depths[up] + 1 else 1;
                max_depth = @max(max_depth, depths[row]);
            }
            extra.* = (tail + max_depth) / 4;
            r.* = .{ .place = order[i], .row0 = m_tot, .rows = rows, .pos = nb * 4 + tail };
            m_tot += rows;
            nb_max = @max(nb_max, nb + extra.*);
        }
        nb_max = std.mem.alignForward(u32, nb_max, 4);

        const n: i32 = @intCast(s.n_requests);
        const m: i32 = @intCast(m_tot);
        const p: i32 = @intCast(s.places);
        // A place must have room for the rows of the step, even if this step only scores them.
        const pool_cap = s.pool_cap + MAX_EXTRA + 1;
        const case: ScoreCase = .{
            .spec = .{
                .requests = requests,
                .extra_blocks = extra_blocks,
                .table = try arena.allocTensor(&.{ n, requests_mod.REQUEST_WORDS }, .uint32),
                .extra_table = try arena.allocTensor(&.{n}, .uint32),
                .q = try arena.allocTensor(&.{ 1, HEADS, m, IDX }, .bfloat16),
                .k_raw = try arena.allocTensor(&.{ m, IDX }, .bfloat16),
                .norm_w = try arena.allocTensor(&.{IDX}, .bfloat16),
                .idx_pool = try arena.allocTensor(&.{ p, @intCast(pool_cap), IDX }, .bfloat16),
                .raw_tail = try arena.allocTensor(&.{ p, TAIL_CAP, IDX }, .bfloat16),
                .vflags = try arena.allocTensor(&.{ m, MAX_EXTRA }, .int32),
                .gids = try arena.allocTensor(&.{ m, MAX_EXTRA, 4 }, .int32),
                .scores = try arena.allocTensor(&.{ n, @intCast(s.max_rows), @intCast(nb_max) }, .float32),
                .ids = try arena.allocTensor(&.{ m, TOPK }, .int32),
                .eps = EPS,
                .rope_theta = THETA,
            },
            .want_scores = try arena.allocTensor(&.{ n, @intCast(s.max_rows), @intCast(nb_max) }, .float32),
            .want_ids = try arena.allocTensor(&.{ m, TOPK }, .int32),
        };
        const spec = case.spec;
        for ([_]qs.Tensor{ spec.q, spec.k_raw, spec.norm_w, spec.idx_pool, spec.raw_tail }) |t| commit.randomBf16(rand, t.hostSlice(u16).?);
        // A NaN query and a NaN key belong to one request each.
        if (s.n_requests > 2) {
            spec.q.hostSlice(u16).?[(@as(usize, m_tot) + requests[1].row0) * IDX + 9] = 0x7FC0;
            spec.idx_pool.hostSlice(u16).?[(@as(usize, requests[2].place) * pool_cap + 17) * IDX + 3] = 0x7FC0;
        }
        @memset(spec.vflags.hostSlice(i32).?, 1);
        @memset(spec.gids.hostSlice(i32).?, 0);
        @memset(case.want_scores.hostSlice(u32).?, UNTOUCHED);

        _ = try qsa.prewarmSelectPackedFc(ctx.dev, &ctx.pipelines, .f32_t512_k512_d11, 4);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const row_scores = s.max_rows * @as(usize, nb_max);
        const own_scores = try gpa.alloc(qs.Tensor, s.n_requests);
        defer gpa.free(own_scores);
        for (requests, extra_blocks, own_scores) |r, extra, *own| {
            const rows: i32 = @intCast(r.rows);
            const entries = @as(usize, r.rows) * extra;
            const vflags = spec.vflags.hostSlice(i32).?[r.row0 * MAX_EXTRA ..][0..entries];
            const gids = spec.gids.hostSlice(i32).?[r.row0 * MAX_EXTRA * 4 ..][0 .. entries * 4];
            fillExtraTables(vflags, gids, parents[r.row0..][0..r.rows], r.pos % 4, extra);

            const q = try arena.allocTensor(&.{ 1, HEADS, rows, IDX }, .bfloat16);
            for (0..HEADS) |h| {
                @memcpy(q.hostSlice(u16).?[h * r.rows * IDX ..][0 .. r.rows * IDX], spec.q.hostSlice(u16).?[(h * m_tot + r.row0) * IDX ..][0 .. r.rows * IDX]);
            }
            const nb_hist = r.pos / 4;
            const pool = try view(spec.idx_pool, @as(usize, r.place) * pool_cap * IDX, &.{ @intCast(nb_hist), IDX });
            own.* = try arena.allocTensor(&.{ 1, rows, @intCast(nb_hist + extra) }, .float32);
            if (extra == 0) {
                _ = try qsa.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .pool = pool, .out = own.* });
            } else {
                _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                    .q = q,
                    .pool = pool,
                    .tail = try view(spec.raw_tail, r.place * TAIL_CAP * IDX, &.{ TAIL_CAP, IDX }),
                    .kraw = try view(spec.k_raw, r.row0 * IDX, &.{ rows, IDX }),
                    .knorm = spec.norm_w,
                    .gids = try view(spec.gids, r.row0 * MAX_EXTRA * 4, &.{@intCast(entries * 4)}),
                    .vflags = try view(spec.vflags, r.row0 * MAX_EXTRA, &.{@intCast(entries)}),
                    .out = own.*,
                    .nb_hist = nb_hist,
                    .n_extra = extra,
                    .n_htail = r.pos % 4,
                    .abs_blk0 = @intCast(nb_hist * 4),
                    .rope_theta = THETA,
                    .eps = EPS,
                });
            }
        }
        enc.memoryBarrierBuffers();
        for (requests, extra_blocks, own_scores) |r, extra, own| {
            _ = try qsa.encodeSelectPackedFc(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = own,
                .ids = try view(case.want_ids, r.row0 * TOPK, &.{ 1, @intCast(r.rows), TOPK }),
                .q_offset = @intCast((r.pos / 4 + extra) * 4),
                .policy = .f32_t512_k512_d11,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();
        for (requests, extra_blocks, own_scores, 0..) |r, extra, own, line| {
            const blocks = r.pos / 4 + extra;
            for (0..r.rows) |row| {
                @memcpy(case.want_scores.hostSlice(u32).?[line * row_scores + row * nb_max ..][0..blocks], own.hostSlice(u32).?[row * blocks ..][0..blocks]);
            }
        }
        return case;
    }

    fn deinit(self: *ScoreCase, gpa: std.mem.Allocator) void {
        gpa.free(self.spec.requests);
        gpa.free(self.spec.extra_blocks);
    }

    /// Differing scores and block ids with `psos`.
    fn run(self: ScoreCase, ctx: *qs.Context, psos: requests_mod.ScoreSelectRequestsPsos) ![2]usize {
        @memset(self.spec.scores.hostSlice(u32).?, UNTOUCHED);
        @memset(self.spec.ids.hostSlice(i32).?, -1);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try requests_mod.encodeScoreRequestsWithPso(&enc, psos.score, self.spec);
        enc.memoryBarrierBuffers();
        try requests_mod.encodeSelectRequestsWithPso(&enc, psos.select, self.spec);
        enc.end();
        _ = try cb.commitAndWait();
        var diff = [2]usize{ 0, 0 };
        for (self.want_scores.hostSlice(u32).?, self.spec.scores.hostSlice(u32).?) |a, b| diff[0] += @intFromBool(a != b);
        for (self.want_ids.hostSlice(i32).?, self.spec.ids.hostSlice(i32).?) |a, b| diff[1] += @intFromBool(a != b);
        return diff;
    }
};

const SAME = [2]usize{ 0, 0 };

test "gpu-qsa-requests-score-parity: score and select of many requests equal single requests" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const psos = try requests_mod.prewarmScoreSelectRequests(ctx.dev, &ctx.pipelines);

    const shapes = [_]Shape{
        .{ .label = "1 request, 1 place", .n_requests = 1, .places = 1 },
        .{ .label = "2 requests", .n_requests = 2, .places = 5 },
        .{ .label = "17 requests, plain decode", .n_requests = 17, .places = 32, .max_rows = 1 },
        .{ .label = "17 requests, 12 rows", .n_requests = 17, .places = 17, .max_rows = 12 },
        .{ .label = "64 requests, 512 to 4500 blocks", .n_requests = 64, .places = 80, .pool_cap = 4500 },
        .{ .label = "256 requests", .n_requests = 256, .places = 256, .max_rows = 4 },
        // One threadgroup of the select reads up to 8192 blocks at once and streams more.
        .{ .label = "2 requests at 1M tokens", .n_requests = 2, .places = 2, .nb_min = 8190, .pool_cap = 262_144 - MAX_EXTRA, .max_rows = 4 },
    };
    for (shapes, 0..) |s, i| {
        const pool_bytes = s.places * (@as(usize, s.pool_cap) + 8) * IDX * 2;
        const score_bytes = s.n_requests * s.max_rows * (@as(usize, s.pool_cap) + 8) * 4;
        var arena = try ctx.createArena(pool_bytes + 3 * score_bytes + 64 * 1024 * 1024);
        defer arena.deinit();
        for (0..2) |round| {
            if (round > 0 and s.pool_cap > 65_536) break;
            try arena.reset();
            var case = try ScoreCase.init(gpa, &ctx, &arena, s, 0x5C0 + i * 16 + round);
            defer case.deinit(gpa);
            const diff = try case.run(&ctx, psos);
            errdefer std.debug.print("{s}, round {d}: differing scores {d}, ids {d}\n", .{ s.label, round, diff[0], diff[1] });
            try std.testing.expectEqual(SAME, diff);
        }
    }
}

test "gpu-qsa-requests-score-parity: broken score and select kernels are caught" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const good = try requests_mod.prewarmScoreSelectRequests(ctx.dev, &ctx.pipelines);
    const select_fc = try requests_mod.selectFnConstants();

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var case = try ScoreCase.init(gpa, &ctx, &arena, .{ .label = "mutants", .n_requests = 24, .places = 30 }, 0xBAD);
    defer case.deinit(gpa);
    try std.testing.expectEqual(SAME, try case.run(&ctx, good));

    const Kernel = enum { score, select };
    const Mutant = struct { kernel: Kernel, name: []const u8, needle: []const u8, replacement: []const u8 };
    for ([_]Mutant{
        .{ .kernel = .score, .name = "history of the wrong place", .needle = "pool_buf += size_t(req.place)", .replacement = "pool_buf += size_t(line)" },
        .{ .kernel = .score, .name = "tail of the wrong place", .needle = "tail_buf += size_t(req.place)", .replacement = "tail_buf += size_t(QS_BLOCK_IDX_Y())" },
        .{ .kernel = .score, .name = "queries of the first request", .needle = "q_buf += size_t(req.row0) * 128ul;", .replacement = "" },
        .{ .kernel = .score, .name = "raw keys of the first request", .needle = "kraw_buf += size_t(req.row0) * 128ul;", .replacement = "" },
        .{ .kernel = .score, .name = "new blocks of the first request", .needle = "table_row0 = req.row0 * p.qs__op_max_extra;", .replacement = "" },
        .{ .kernel = .score, .name = "tail length ignored", .needle = "n_htail = int(req.pos % uint(RATIO));", .replacement = "n_htail = 0;" },
        .{ .kernel = .score, .name = "new blocks at position 0", .needle = "abs_blk0 = int(nb_hist) * RATIO;", .replacement = "abs_blk0 = 0;" },
        .{ .kernel = .select, .name = "scores of the wrong request", .needle = "Loader::row_ptr(b, line * p.qs__op_w_max + row", .replacement = "Loader::row_ptr(b, req.row0 + row" },
        .{ .kernel = .select, .name = "ids of the wrong row", .needle = "Store::row_ptr(b, req.row0 + row, KTOP)", .replacement = "Store::row_ptr(b, line + row, KTOP)" },
        .{ .kernel = .select, .name = "new blocks never selected", .needle = " + b.qs__op_extra_blocks[line];", .replacement = ";" },
    }) |m| {
        const bundle = switch (m.kernel) {
            .score => requests_mod.SCORE_REQUESTS_BUNDLE,
            .select => requests_mod.SELECT_REQUESTS_BUNDLE,
        };
        const pso = try harness.compileMutatedMslWithCache(
            gpa,
            ctx.dev,
            &ctx.pipelines,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            if (m.kernel == .score) &.none else &select_fc,
            .{ .name = m.name, .site_class = .bounds, .needle = m.needle, .replacement = m.replacement },
        );
        var psos = good;
        switch (m.kernel) {
            inline else => |k| @field(psos, @tagName(k)) = pso,
        }
        const diff = try case.run(&ctx, psos);
        errdefer std.debug.print("not caught: {s}\n", .{m.name});
        try std.testing.expect(!std.meta.eql(SAME, diff));
    }
}
