// SPDX-License-Identifier: Apache-2.0
//! Score and select of many requests in one launch each, against single requests on the served kernels, bit for bit.
//!
//! The reference runs `encodeScoreDecode` or `encodeScoreDecodeExtra` and then `encodeSelectPackedFc` once per request,
//! on that request's slices. Scores outside a request's rows and blocks must keep their old bits.
//!
//! The speed gate runs against v1's launches for many requests, `QSA_KERNEL` 43 and `QSA_SELECT_BATCH` with
//! `QSA_SELECT_PACKED` and `K2_FAST`. Their scores of history blocks are the same bits; those of new blocks differ in
//! the last bits. Cases with `solo` time one launch per request on the served kernels in place of the new launches.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const qmlx = @import("quickmlx");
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
    /// Every request has `max_rows` rows, and no key or query is NaN.
    even: bool = false,
    /// Whatever the seed, the first request has `nb_min` blocks and the second one has one row. A NaN tail key puts the
    /// new block of the first request before its many old ones, so every row must select it.
    uneven: bool = false,
    /// The group takes the split select.
    split: bool = false,
    norm_add: f32 = 0.0,
};

/// One request on the served kernels: its own slices, scores and block ids.
const Solo = struct {
    q: qs.Tensor,
    pool: qs.Tensor,
    tail: qs.Tensor,
    kraw: qs.Tensor,
    knorm: qs.Tensor,
    norm_add: f32,
    /// Null when the rows complete no block.
    tables: ?struct { gids: qs.Tensor, vflags: qs.Tensor, extra: u32 },
    scores: qs.Tensor,
    ids: qs.Tensor,
    pos: u32,

    fn encodeScore(self: Solo, ctx: *qs.Context, enc: *qs.Encoder) !void {
        const t = self.tables orelse {
            _ = try qsa.encodeScoreDecode(ctx.dev, &ctx.pipelines, enc, .{ .q = self.q, .pool = self.pool, .out = self.scores });
            return;
        };
        _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, enc, .{
            .q = self.q,
            .pool = self.pool,
            .tail = self.tail,
            .kraw = self.kraw,
            .knorm = self.knorm,
            .gids = t.gids,
            .vflags = t.vflags,
            .out = self.scores,
            .nb_hist = self.pos / 4,
            .n_extra = t.extra,
            .n_htail = self.pos % 4,
            .abs_blk0 = @intCast(self.pos / 4 * 4),
            .rope_theta = THETA,
            .eps = EPS,
            .norm_add = self.norm_add,
        });
    }

    fn encodeSelect(self: Solo, ctx: *qs.Context, enc: *qs.Encoder) !void {
        _ = try qsa.encodeSelectPackedFc(ctx.dev, &ctx.pipelines, enc, .{
            .scores = self.scores,
            .ids = self.ids,
            .q_offset = self.scores.shape[2] * 4,
            .policy = .f32_t512_k512_d11,
        });
    }

    /// Whether the served select for this request splits a row over several threadgroups.
    fn splits(self: Solo) bool {
        return qsa.shouldUseSplitSelect(.float32, @intCast(self.scores.shape[1]), @intCast(self.scores.shape[2]), TOPK);
    }

    fn allocSplitScratch(self: Solo, arena: *qs.Arena) !qs.Tensor {
        return arena.allocTensor(&.{ 1, self.scores.shape[1], qsa.SELECT_SPLIT_G * qsa.SELECT_SPLIT_TOPK }, .int32);
    }

    fn encodeSplitLocal(self: Solo, ctx: *qs.Context, enc: *qs.Encoder, scratch: qs.Tensor) !void {
        _ = try qsa.encodeSelectSplitLocal(ctx.dev, &ctx.pipelines, enc, .{ .scores = self.scores, .local_ids = scratch, .q_offset = self.scores.shape[2] * 4 });
    }

    fn encodeSplitMerge(self: Solo, ctx: *qs.Context, enc: *qs.Encoder, scratch: qs.Tensor, ids: qs.Tensor) !void {
        _ = try qsa.encodeSelectSplitMerge(ctx.dev, &ctx.pipelines, enc, .{ .scores = self.scores, .local_ids = scratch, .ids = ids });
    }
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
    solos: []const Solo,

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
            const rows = if (i == 0 or s.even) s.max_rows else if (i == 1 and s.uneven) 1 else rand.intRangeAtMost(u32, 1, s.max_rows);
            // The last request has the longest history, so the others leave threadgroups without work.
            const nb = if (i + 1 == s.n_requests) s.pool_cap else if (i == 0 and s.uneven) s.nb_min else rand.intRangeAtMost(u32, s.nb_min, s.pool_cap);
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
        const solos = try gpa.alloc(Solo, s.n_requests);
        errdefer gpa.free(solos);
        const case: ScoreCase = .{
            .solos = solos,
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
                .local_ids = if (requests_mod.selectRequestsSplit(requests, extra_blocks)) try arena.allocTensor(&.{ m, requests_mod.SELECT_LOCAL_IDS }, .int32) else null,
                .eps = EPS,
                .norm_add = s.norm_add,
                .rope_theta = THETA,
            },
            .want_scores = try arena.allocTensor(&.{ n, @intCast(s.max_rows), @intCast(nb_max) }, .float32),
            .want_ids = try arena.allocTensor(&.{ m, TOPK }, .int32),
        };
        const spec = case.spec;
        for ([_]qs.Tensor{ spec.q, spec.k_raw, spec.norm_w, spec.idx_pool, spec.raw_tail }) |t| commit.randomBf16(rand, t.hostSlice(u16).?);
        // A NaN query and a NaN key belong to one request each.
        if (s.n_requests > 2 and !s.even) {
            spec.q.hostSlice(u16).?[(@as(usize, m_tot) + requests[1].row0) * IDX + 9] = 0x7FC0;
            spec.idx_pool.hostSlice(u16).?[(@as(usize, requests[2].place) * pool_cap + 17) * IDX + 3] = 0x7FC0;
        }
        if (s.uneven) spec.raw_tail.hostSlice(u16).?[@as(usize, requests[0].place) * TAIL_CAP * IDX + 5] = 0x7FC0;
        @memset(spec.vflags.hostSlice(i32).?, 1);
        @memset(spec.gids.hostSlice(i32).?, 0);
        @memset(case.want_scores.hostSlice(u32).?, UNTOUCHED);

        _ = try qsa.prewarmSelectPackedFc(ctx.dev, &ctx.pipelines, .f32_t512_k512_d11, 4);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const row_scores = s.max_rows * @as(usize, nb_max);
        for (requests, extra_blocks, solos) |r, extra, *solo| {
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
            solo.* = .{
                .q = q,
                .pool = try view(spec.idx_pool, @as(usize, r.place) * pool_cap * IDX, &.{ @intCast(nb_hist), IDX }),
                .tail = try view(spec.raw_tail, r.place * TAIL_CAP * IDX, &.{ TAIL_CAP, IDX }),
                .kraw = try view(spec.k_raw, r.row0 * IDX, &.{ rows, IDX }),
                .knorm = spec.norm_w,
                .norm_add = s.norm_add,
                .tables = if (extra == 0) null else .{
                    .gids = try view(spec.gids, r.row0 * MAX_EXTRA * 4, &.{@intCast(entries * 4)}),
                    .vflags = try view(spec.vflags, r.row0 * MAX_EXTRA, &.{@intCast(entries)}),
                    .extra = extra,
                },
                .scores = try arena.allocTensor(&.{ 1, rows, @intCast(nb_hist + extra) }, .float32),
                .ids = try view(case.want_ids, r.row0 * TOPK, &.{ 1, rows, TOPK }),
                .pos = r.pos,
            };
            try solo.encodeScore(ctx, &enc);
        }
        enc.memoryBarrierBuffers();
        for (solos) |solo| try solo.encodeSelect(ctx, &enc);
        enc.end();
        _ = try cb.commitAndWait();
        for (requests, extra_blocks, solos, 0..) |r, extra, solo, line| {
            const blocks = r.pos / 4 + extra;
            for (0..r.rows) |row| {
                @memcpy(case.want_scores.hostSlice(u32).?[line * row_scores + row * nb_max ..][0..blocks], solo.scores.hostSlice(u32).?[row * blocks ..][0..blocks]);
            }
        }
        return case;
    }

    fn deinit(self: *ScoreCase, gpa: std.mem.Allocator) void {
        gpa.free(self.solos);
        gpa.free(self.spec.requests);
        gpa.free(self.spec.extra_blocks);
    }

    /// Compares the ids of the many-request select, from the last `run`, with the served split select of each long
    /// request. Returns the number of requests that split.
    fn expectSplitIds(self: ScoreCase, ctx: *qs.Context, arena: *qs.Arena) !usize {
        var n: usize = 0;
        for (self.spec.requests, self.solos) |r, solo| {
            if (!solo.splits()) continue;
            n += 1;
            const scratch = try solo.allocSplitScratch(arena);
            const ids = try arena.allocTensor(&.{ 1, solo.scores.shape[1], TOPK }, .int32);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try solo.encodeSplitLocal(ctx, &enc, scratch);
            enc.memoryBarrierBuffers();
            try solo.encodeSplitMerge(ctx, &enc, scratch, ids);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqualSlices(i32, ids.hostSlice(i32).?, self.spec.ids.hostSlice(i32).?[r.row0 * TOPK ..][0 .. r.rows * TOPK]);
        }
        return n;
    }

    /// A server reuses the scratch of the split with old ids in it. Every entry of a row gets the row's best block here:
    /// one that the first stage leaves out then wins again in the second stage and changes the result.
    fn fillWithBestBlocks(self: ScoreCase, local_ids: []i32) void {
        const w_max: usize = @intCast(self.want_scores.shape[1]);
        const nb_max: usize = @intCast(self.want_scores.shape[2]);
        const scores = self.want_scores.hostSlice(f32).?;
        for (self.spec.requests, self.spec.extra_blocks, 0..) |r, extra, line| {
            for (0..r.rows) |row| {
                var best: usize = 0;
                const own = scores[(line * w_max + row) * nb_max ..][0 .. r.pos / 4 + extra];
                for (own, 0..) |score, block| {
                    // NaN ranks above every number.
                    if (std.math.isNan(own[best])) break;
                    if (std.math.isNan(score) or score > own[best]) best = block;
                }
                @memset(local_ids[(r.row0 + row) * requests_mod.SELECT_LOCAL_IDS ..][0..requests_mod.SELECT_LOCAL_IDS], @intCast(best));
            }
        }
    }

    /// Differing scores and block ids with `psos`.
    fn run(self: ScoreCase, ctx: *qs.Context, psos: requests_mod.ScoreSelectRequestsPsos) ![2]usize {
        @memset(self.spec.scores.hostSlice(u32).?, UNTOUCHED);
        @memset(self.spec.ids.hostSlice(i32).?, -1);
        if (self.spec.local_ids) |t| self.fillWithBestBlocks(t.hostSlice(i32).?);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try requests_mod.encodeScoreRequestsWithPso(&enc, psos.score, self.spec);
        enc.memoryBarrierBuffers();
        try requests_mod.encodeSelectRequestsWithPsos(&enc, psos, self.spec);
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
        .{ .label = "8 requests, 8000 to 10000 blocks", .n_requests = 8, .places = 9, .nb_min = 8000, .pool_cap = 10_000 },
        .{ .label = "24 requests, 512 to 17000 blocks", .n_requests = 24, .places = 25, .pool_cap = 17_000 },
        // One short request keeps the group from the split.
        .{ .label = "4 requests, 512 to 65536 blocks", .n_requests = 4, .places = 5, .pool_cap = 65_536, .max_rows = 4, .uneven = true },
        .{ .label = "4 requests, 65536 to 70000 blocks", .n_requests = 4, .places = 5, .nb_min = 65_536, .pool_cap = 70_000, .max_rows = 4, .uneven = true, .split = true },
        // A slice of the split has up to 16384 blocks here; it streams more than 8192.
        .{ .label = "2 requests at 1M tokens", .n_requests = 2, .places = 2, .nb_min = 65_536, .pool_cap = 262_144 - MAX_EXTRA, .max_rows = 4, .split = true },
    };
    for (shapes, 0..) |s, i| {
        const pool_bytes = s.places * (@as(usize, s.pool_cap) + 8) * IDX * 2;
        const score_bytes = s.n_requests * s.max_rows * (@as(usize, s.pool_cap) + 8) * 4;
        var arena = try ctx.createArena(pool_bytes + 3 * score_bytes + 64 * 1024 * 1024);
        defer arena.deinit();
        for (0..2) |round| {
            if (round > 0 and s.pool_cap > 65_536) break;
            try arena.reset();
            var shape = s;
            shape.norm_add = if (round == 1) 1.0 else 0.0;
            var case = try ScoreCase.init(gpa, &ctx, &arena, shape, 0x5C0 + i * 16 + round);
            defer case.deinit(gpa);
            try std.testing.expectEqual(s.split, case.spec.local_ids != null);
            const diff = try case.run(&ctx, psos);
            errdefer std.debug.print("{s}, round {d}: differing scores {d}, ids {d}\n", .{ s.label, round, diff[0], diff[1] });
            try std.testing.expectEqual(SAME, diff);
            const n_split = try case.expectSplitIds(&ctx, &arena);
            // The last request of a shape has the longest history.
            try std.testing.expectEqual(s.pool_cap >= qsa.SELECT_SPLIT_MIN_NB, n_split > 0);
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
    var case = try ScoreCase.init(gpa, &ctx, &arena, .{ .label = "mutants", .n_requests = 24, .places = 30, .norm_add = 1.0 }, 0xBAD);
    defer case.deinit(gpa);
    try std.testing.expectEqual(SAME, try case.run(&ctx, good));
    var long = try ScoreCase.init(gpa, &ctx, &arena, .{ .label = "mutants of the split", .n_requests = 4, .places = 5, .nb_min = 65_536, .pool_cap = 70_000, .max_rows = 4, .uneven = true }, 0xBAD);
    defer long.deinit(gpa);
    try std.testing.expect(long.spec.local_ids != null);
    try std.testing.expectEqual(SAME, try long.run(&ctx, good));

    const Kernel = enum { score, select, select_local, select_merge };
    const Mutant = struct { kernel: Kernel, name: []const u8, needle: []const u8, replacement: []const u8 };
    for ([_]Mutant{
        .{ .kernel = .score, .name = "history of the wrong place", .needle = "pool_buf += size_t(req.place)", .replacement = "pool_buf += size_t(line)" },
        .{ .kernel = .score, .name = "tail of the wrong place", .needle = "tail_buf += size_t(req.place)", .replacement = "tail_buf += size_t(QS_BLOCK_IDX_Y())" },
        .{ .kernel = .score, .name = "queries of the first request", .needle = "q_buf += size_t(req.row0) * 128ul;", .replacement = "" },
        .{ .kernel = .score, .name = "raw keys of the first request", .needle = "kraw_buf += size_t(req.row0) * 128ul;", .replacement = "" },
        .{ .kernel = .score, .name = "new blocks of the first request", .needle = "table_row0 = req.row0 * p.qs__op_max_extra;", .replacement = "" },
        .{ .kernel = .score, .name = "tail length ignored", .needle = "n_htail = int(req.pos % uint(RATIO));", .replacement = "n_htail = 0;" },
        .{ .kernel = .score, .name = "the weight is taken as 1 + w", .needle = "const float norm_add = p.qs__op_norm_add;", .replacement = "const float norm_add = 0.0f;" },
        .{ .kernel = .score, .name = "new blocks at position 0", .needle = "abs_blk0 = int(nb_hist) * RATIO;", .replacement = "abs_blk0 = 0;" },
        .{ .kernel = .select, .name = "scores of the wrong request", .needle = "Loader::row_ptr(b, line * p.qs__op_w_max + row", .replacement = "Loader::row_ptr(b, req.row0 + row" },
        .{ .kernel = .select, .name = "ids of the wrong row", .needle = "Store::row_ptr(b, req.row0 + row, KTOP)", .replacement = "Store::row_ptr(b, line + row, KTOP)" },
        .{ .kernel = .select, .name = "new blocks never selected", .needle = " + b.qs__op_extra_blocks[line];", .replacement = ";" },
        .{ .kernel = .select_local, .name = "split: scores of the wrong request", .needle = "Loader::row_ptr(b, line * p.qs__op_w_max + row", .replacement = "Loader::row_ptr(b, req.row0 + row" },
        .{ .kernel = .select_local, .name = "split: slices of the wrong row", .needle = "Store::slice_ptr(b, req.row0 + row, g, G, KTOP)", .replacement = "Store::slice_ptr(b, line + row, g, G, KTOP)" },
        .{ .kernel = .select_local, .name = "split: new blocks never selected", .needle = " + b.qs__op_extra_blocks[line];", .replacement = ";" },
        .{ .kernel = .select_merge, .name = "split: merge scores of the wrong request", .needle = "Loader::scores_row_ptr(b, QS_BLOCK_IDX_Z() * p.qs__op_w_max + row", .replacement = "Loader::scores_row_ptr(b, req.row0 + row" },
        .{ .kernel = .select_merge, .name = "split: merge slices of the wrong row", .needle = "Loader::local_ids_row_ptr(b, req.row0 + row, NC)", .replacement = "Loader::local_ids_row_ptr(b, QS_BLOCK_IDX_Z() + row, NC)" },
        .{ .kernel = .select_merge, .name = "split: ids of the wrong row", .needle = "Store::row_ptr(b, req.row0 + row, KTOP)", .replacement = "Store::row_ptr(b, QS_BLOCK_IDX_Z() + row, KTOP)" },
    }) |m| {
        const bundle = switch (m.kernel) {
            .score => requests_mod.SCORE_REQUESTS_BUNDLE,
            .select => requests_mod.SELECT_REQUESTS_BUNDLE,
            .select_local => requests_mod.SELECT_LOCAL_REQUESTS_BUNDLE,
            .select_merge => requests_mod.SELECT_MERGE_REQUESTS_BUNDLE,
        };
        const pso = try harness.compileMutatedMslWithCache(
            gpa,
            ctx.dev,
            &ctx.pipelines,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            if (m.kernel == .select) &select_fc else &.none,
            .{ .name = m.name, .site_class = .bounds, .needle = m.needle, .replacement = m.replacement },
        );
        var psos = good;
        switch (m.kernel) {
            inline else => |k| @field(psos, @tagName(k)) = pso,
        }
        const diff = try switch (m.kernel) {
            .score, .select => case,
            .select_local, .select_merge => long,
        }.run(&ctx, psos);
        errdefer std.debug.print("not caught: {s}\n", .{m.name});
        try std.testing.expect(!std.meta.eql(SAME, diff));
    }
}

const v1_qsa_src = @embedFile("ref/v1/attention/qsa.metal");

/// v1's score and select of the same step. It reads the inputs of the new launches and writes the same buffers.
const V1Step = struct {
    score_ins: [10]qs.Tensor,
    select_ins: [3]qs.Tensor,
    scores: qs.Tensor,
    ids: qs.Tensor,
    score_grid: [3]u32,
    select_grid: [3]u32,

    fn init(arena: *qs.Arena, c: ScoreCase) !V1Step {
        const spec = c.spec;
        const n: i32 = @intCast(spec.requests.len);
        const m = spec.k_raw.shape[0];
        const w_max = spec.scores.shape[1];
        const nb_max = spec.scores.shape[2];
        const places = try arena.allocTensor(&.{n}, .int32);
        const dep_in = try arena.allocTensor(&.{1}, .int32);
        dep_in.hostSlice(i32).?[0] = 0;
        const score_meta = try arena.allocTensor(&.{16 + n * 8}, .int32);
        const select_meta = try arena.allocTensor(&.{@max(8, n * 4)}, .int32);
        const sm = score_meta.hostSlice(i32).?;
        var hist_tgs: u32 = 0;
        var extra_max: u32 = 0;
        for (spec.requests, spec.extra_blocks, 0..) |r, extra, i| {
            const nb = r.pos / 4;
            hist_tgs = @max(hist_tgs, std.math.divCeil(u32, nb, 16) catch unreachable);
            extra_max = @max(extra_max, extra);
            places.hostSlice(i32).?[i] = @intCast(r.place);
            const entry: u32 = @intCast(r.row0 * MAX_EXTRA);
            const line = [8]u32{ r.row0, r.rows, nb, extra, r.pos % 4, nb * 4, entry * 4, entry };
            @memcpy(sm[16 + i * 8 ..][0..8], @as(*const [8]i32, @ptrCast(&line)));
            const select_line = [4]u32{ r.row0, r.rows, nb + extra, (nb + extra) * 4 };
            @memcpy(select_meta.hostSlice(i32).?[i * 4 ..][0..4], @as(*const [4]i32, @ptrCast(&select_line)));
        }
        const head = [16]i32{ m, n, w_max, nb_max, 4, 64, @intCast(hist_tgs), @bitCast(THETA), @bitCast(EPS), spec.idx_pool.shape[0], spec.idx_pool.shape[1], TAIL_CAP, 0, 0, 0, 0 };
        @memcpy(sm[0..16], &head);
        const select_params = try arena.allocTensor(&.{8}, .int32);
        const select_values = [8]i32{ 4, n, w_max, m, 0, 0, 0, 0 };
        @memcpy(select_params.hostSlice(i32).?, &select_values);
        return .{
            .score_ins = .{ spec.q, spec.k_raw, spec.idx_pool, spec.raw_tail, spec.norm_w, spec.gids, spec.vflags, places, score_meta, dep_in },
            .select_ins = .{ spec.scores, select_params, select_meta },
            .scores = spec.scores,
            .ids = spec.ids,
            .score_grid = .{ (hist_tgs + extra_max) * 256, 1, @intCast(n) },
            .select_grid = .{ v1SelectThreads(nb_max), @intCast(w_max), @intCast(n) },
        };
    }

    /// Fails when v1 skipped work: the scores of history blocks are the same bits, and so are the ids of requests
    /// without a new block.
    fn expectSameWork(self: V1Step, c: ScoreCase) !void {
        const w_max: usize = @intCast(self.scores.shape[1]);
        const nb_max: usize = @intCast(self.scores.shape[2]);
        for (c.spec.requests, c.spec.extra_blocks, 0..) |r, extra, line| {
            for (0..r.rows) |row| {
                const at = (line * w_max + row) * nb_max;
                try std.testing.expectEqualSlices(u32, c.want_scores.hostSlice(u32).?[at..][0 .. r.pos / 4], self.scores.hostSlice(u32).?[at..][0 .. r.pos / 4]);
                if (extra > 0) continue;
                const id_at = (r.row0 + row) * TOPK;
                try std.testing.expectEqualSlices(i32, c.want_ids.hostSlice(i32).?[id_at..][0..TOPK], self.ids.hostSlice(i32).?[id_at..][0..TOPK]);
            }
        }
    }
};

/// v1's threadgroup size for fewer than 64 rows per request.
fn v1SelectThreads(nb_max: i32) u32 {
    return if (nb_max <= 8192) 512 else 1024;
}

const V1Launches = struct {
    score: commit.V1Kernel,
    select: commit.V1Kernel,

    /// The kernels' names hold `tag`, so two tags are two programs of one kernel.
    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, step: V1Step, tag: []const u8) !V1Launches {
        // MLX compiled v1's kernels with its default, fast math.
        var score_name: [64]u8 = undefined;
        var score = try commit.V1Kernel.init(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&score_name, "tnx_qsa_score_dec_pooled_{s}", .{tag}),
            .input_names = &.{ "q_bat", "kraw_bat", "pooled_k_pool", "raw_tail_pool", "knorm_b", "gids_b", "vflags_b", "slot_rows", "meta_b", "dep_in" },
            .output_names = &.{"out_bat"},
            .source = "#define QSA_KERNEL 43\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &step.score_ins, step.scores, &.{
            .{ .name = "ROWS", .value = .{ .int = step.scores.shape[1] } },
            .{ .name = "KNORM_T", .value = .{ .dtype = .bfloat16 } },
        });
        errdefer score.gen.deinit(gpa);
        var select_name: [64]u8 = undefined;
        return .{ .score = score, .select = try commit.V1Kernel.init(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&select_name, "tnx_qsa_select_batch_packed_{s}", .{tag}),
            .input_names = &.{ "scores", "params", "meta" },
            .output_names = &.{"ids"},
            .source = "#define QSA_KERNEL 2\n#define QSA_SELECT_BATCH 1\n#define QSA_SELECT_PACKED 1\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &step.select_ins, step.ids, &.{
            .{ .name = "T", .value = .{ .dtype = .float32 } },
            .{ .name = "TGS", .value = .{ .int = @intCast(step.select_grid[0]) } },
            .{ .name = "K", .value = .{ .int = TOPK } },
            .{ .name = "DIGITS", .value = .{ .int = 11 } },
            .{ .name = "K2_FAST", .value = .{ .int = 1 } },
            .{ .name = "ITEMS_THR", .value = .{ .int = 16 } },
        }) };
    }

    fn deinit(self: *V1Launches, gpa: std.mem.Allocator) void {
        self.score.gen.deinit(gpa);
        self.select.gen.deinit(gpa);
    }

    fn encode(self: *const V1Launches, ctx: *qs.Context, enc: *qs.Encoder, step: *const V1Step) !void {
        try self.score.encode(ctx, enc, &step.score_ins, step.scores, step.score_grid, 256);
        enc.memoryBarrierBuffers();
        try self.select.encode(ctx, enc, &step.select_ins, step.ids, step.select_grid, step.select_grid[0]);
    }
};

const Race = struct {
    label: []const u8,
    shape: Shape,
    /// Time one launch per request in place of the new launches.
    solo: bool = false,
};

fn even(comptime n: usize, comptime blocks: u32) Shape {
    return .{ .label = "race", .n_requests = n, .places = n, .nb_min = blocks, .pool_cap = blocks, .max_rows = 4, .even = true };
}

const MIXED: Shape = .{ .label = "race", .n_requests = 16, .places = 16, .nb_min = 600, .pool_cap = 16_384, .max_rows = 4, .even = true };
const RACES = [_]Race{
    .{ .label = "n1_16k", .shape = even(1, 4096) },
    .{ .label = "n16_16k", .shape = even(16, 4096) },
    .{ .label = "n64_16k", .shape = even(64, 4096) },
    .{ .label = "n4_64k", .shape = even(4, 16_384) },
    .{ .label = "n16_64k", .shape = even(16, 16_384) },
    .{ .label = "n4_256k", .shape = even(4, 65_536) },
    .{ .label = "n16_256k", .shape = even(16, 65_536) },
    .{ .label = "n16_mixed", .shape = MIXED },
    .{ .label = "n16_16k_solo", .shape = even(16, 4096), .solo = true },
    .{ .label = "n4_64k_solo", .shape = even(4, 16_384), .solo = true },
    .{ .label = "n16_64k_solo", .shape = even(16, 16_384), .solo = true },
    .{ .label = "n4_256k_solo", .shape = even(4, 65_536), .solo = true },
    .{ .label = "n16_256k_solo", .shape = even(16, 65_536), .solo = true },
};
const RACE_ARENA_BYTES = 1024 * 1024 * 1024;
const RACE_SEED = 0x5EED;

test "gpu-qsa-requests-score-parity: v1 does the same work in the speed gate" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(RACE_ARENA_BYTES);
    defer arena.deinit();
    for (RACES) |race| {
        if (race.solo) continue;
        try arena.reset();
        var case = try ScoreCase.init(gpa, &ctx, &arena, race.shape, RACE_SEED);
        defer case.deinit(gpa);
        const step = try V1Step.init(&arena, case);
        var v1 = try V1Launches.init(gpa, &ctx, step, "parity");
        defer v1.deinit(gpa);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1.encode(&ctx, &enc, &step);
        enc.end();
        _ = try cb.commitAndWait();
        errdefer std.debug.print("{s}: v1 differs from the reference\n", .{race.label});
        try step.expectSameWork(case);
    }
}

const SpeedArm = struct {
    ctx: *qs.Context,
    case: ScoreCase,
    solo: bool,
    /// Scratch of the split select, one tensor per request.
    local_ids: []const qs.Tensor,
    v1_step: V1Step,
    v1_a: ?V1Launches = null,
    v1_b: ?V1Launches = null,
    psos: ?requests_mod.ScoreSelectRequestsPsos = null,

    fn makeOldA(a: *@This()) anyerror!void {
        a.v1_a = try V1Launches.init(std.testing.allocator, a.ctx, a.v1_step, "a");
    }

    fn makeOldB(a: *@This()) anyerror!void {
        a.v1_b = try V1Launches.init(std.testing.allocator, a.ctx, a.v1_step, "b");
    }

    /// Encoding compiles the pipelines of the other launches. Nothing runs: the command buffer is dropped.
    fn makeNew(a: *@This()) anyerror!void {
        a.psos = try requests_mod.prewarmScoreSelectRequests(a.ctx.dev, &a.ctx.pipelines);
        var cb = try a.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try a.encodeNew(&enc);
    }

    fn encodeNew(a: *@This(), enc: *qs.Encoder) !void {
        if (!a.solo) {
            try requests_mod.encodeScoreRequestsWithPso(enc, a.psos.?.score, a.case.spec);
            enc.memoryBarrierBuffers();
            return requests_mod.encodeSelectRequestsWithPsos(enc, a.psos.?, a.case.spec);
        }
        for (a.case.solos) |solo| try solo.encodeScore(a.ctx, enc);
        enc.memoryBarrierBuffers();
        for (a.case.solos, a.local_ids) |solo, local_ids| {
            if (solo.splits()) try solo.encodeSplitLocal(a.ctx, enc, local_ids) else try solo.encodeSelect(a.ctx, enc);
        }
        enc.memoryBarrierBuffers();
        for (a.case.solos, a.local_ids) |solo, local_ids| {
            if (solo.splits()) try solo.encodeSplitMerge(a.ctx, enc, local_ids, solo.ids);
        }
    }

    fn runV1(a: *@This(), v1: *const V1Launches, batch: usize) !void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            try v1.encode(a.ctx, &enc, &a.v1_step);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(a: *@This(), batch: usize) anyerror!void {
        return a.runV1(&a.v1_a.?, batch);
    }

    fn runOldB(a: *@This(), batch: usize) anyerror!void {
        return a.runV1(&a.v1_b.?, batch);
    }

    fn runNew(a: *@This(), batch: usize) anyerror!void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            try a.encodeNew(&enc);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-qsa-requests-score-paired: score and select of many requests against v1" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(RACE_ARENA_BYTES);
    defer arena.deinit();
    const race = try harness.pairedCase(Race, &RACES);
    var case = try ScoreCase.init(gpa, &ctx, &arena, race.shape, RACE_SEED);
    defer case.deinit(gpa);
    var local_ids: [16]qs.Tensor = undefined;
    const n_local = if (race.solo) case.solos.len else 0;
    for (local_ids[0..n_local], case.solos[0..n_local]) |*t, solo| {
        t.* = try solo.allocSplitScratch(&arena);
    }
    var arm: SpeedArm = .{
        .ctx = &ctx,
        .case = case,
        .solo = race.solo,
        .local_ids = local_ids[0..n_local],
        .v1_step = try V1Step.init(&arena, case),
    };
    defer if (arm.v1_a) |*v| v.deinit(gpa);
    defer if (arm.v1_b) |*v| v.deinit(gpa);

    // No retries: the paired gate counts a noisy row too, and averages over its processes.
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 8_000_000.0, .max_noise_retries = 0 };
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "v1", .make = SpeedArm.makeOldA },
        .{ .name = "copy", .make = SpeedArm.makeOldB },
        .{ .name = "new", .make = SpeedArm.makeNew },
    });
    _ = try gate.time(gpa, .control, race.label, &arm, SpeedArm.runOldA, SpeedArm.runOldB, &.{}, cfg);
    _ = try gate.time(gpa, .pair, race.label, &arm, SpeedArm.runOldA, SpeedArm.runNew, &.{}, cfg);
    try gate.finish(1, "qsa_requests_score");
    try harness.doneSpeedGate();
    speed_done = true;
}
