// SPDX-License-Identifier: Apache-2.0
//! QSA launches for many requests against single requests on the served kernels, bit for bit.
//!
//! Commit: all pools are compared as a whole, so a write outside a request's rows, or into a place that no request
//! owns, fails too. The reference runs `encodePoolKPrepWithTail` once per request on that request's slices; K and V
//! are plain copies and the host makes their reference.
//!
//! The speed gate runs against v1's launches for many requests, `QSA_KERNEL` 41 and 42 with packed paths. Their
//! block keys differ in the last bits (v1 adds the squares of the norm in another order), so v1 is no bit reference.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const mb = @import("microbench_core");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const requests_mod = qsa.many_requests;
const Request = requests_mod.Request;
const v1_qsa_src = @embedFile("ref/v1/attention/qsa.metal");

const HKV: usize = 2;
const HD: usize = 256;
const IDX: usize = 128;
const TAIL_CAP: usize = 4;
const V1_TAIL_CAP: usize = 3;
const EPS: f32 = 1e-6;
const THETA: f32 = 10_000_000.0;

pub fn randomBf16(rand: std.Random, out: []u16) void {
    for (out) |*v| {
        const x: f32 = (rand.float(f32) * 2.0 - 1.0) * 1.3;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
}

fn sliceOf(base: qs.Tensor, first: usize, shape: []const i32) !qs.Tensor {
    const bytes = first * 2;
    const host: [*]u8 = @ptrCast(base.hostPtr().?);
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset() + bytes, host + bytes, shape, .bfloat16);
    v.owner = base.owner;
    return v;
}

const Shape = struct {
    label: []const u8,
    n_requests: usize,
    places: usize,
    kv_cap: usize = 96,
    pool_cap: usize = 24,
    max_rows: u32 = 8,
    /// Every request starts this many tokens or fewer before the end of its place.
    near_end: ?u32 = null,
    norm_add: f32 = 0.0,
};

const Pools = struct {
    k: qs.Tensor,
    v: qs.Tensor,
    idx: qs.Tensor,
    tail: qs.Tensor,

    fn alloc(arena: *qs.Arena, s: Shape) !Pools {
        const p: i32 = @intCast(s.places);
        return .{
            .k = try arena.allocTensor(&.{ p, HKV, @intCast(s.kv_cap), HD }, .bfloat16),
            .v = try arena.allocTensor(&.{ p, HKV, @intCast(s.kv_cap), HD }, .bfloat16),
            .idx = try arena.allocTensor(&.{ p, @intCast(s.pool_cap), IDX }, .bfloat16),
            .tail = try arena.allocTensor(&.{ p, TAIL_CAP, IDX }, .bfloat16),
        };
    }

    fn bits(self: Pools) [4][]u16 {
        return .{
            self.k.hostSlice(u16).?,
            self.v.hostSlice(u16).?,
            self.idx.hostSlice(u16).?,
            self.tail.hostSlice(u16).?,
        };
    }

    fn copyFrom(self: Pools, other: Pools) void {
        for (self.bits(), other.bits()) |dst, src| @memcpy(dst, src);
    }

    fn differing(self: Pools, other: Pools) [4]usize {
        var out: [4]usize = @splat(0);
        for (&out, self.bits(), other.bits()) |*n, a, b| {
            for (a, b) |x, y| n.* += @intFromBool(x != y);
        }
        return out;
    }
};

/// One commit of `n_requests` requests: inputs, the pools before it, and the pools it must produce.
const CommitCase = struct {
    spec: requests_mod.CommitRequestsSpec,
    before: Pools,
    expected: Pools,
    got: Pools,

    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: Shape, seed: u64) !CommitCase {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        const order = try gpa.alloc(u32, s.places);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        rand.shuffle(u32, order);

        const table = try arena.allocTensor(&.{ @intCast(s.n_requests), requests_mod.REQUEST_WORDS }, .uint32);
        const acc_lens = try arena.allocTensor(&.{@intCast(s.n_requests)}, .int32);
        const requests = try gpa.alloc(Request, s.n_requests);
        errdefer gpa.free(requests);
        const cap: u32 = @intCast(@min(s.kv_cap, s.pool_cap * 4));
        var m_tot: u32 = 0;
        for (requests, 0..) |*r, i| {
            const rows = if (i == 0) s.max_rows else rand.intRangeAtMost(u32, 1, s.max_rows);
            const room = cap - rows;
            const back = rand.intRangeAtMost(u32, 0, @min(room, s.near_end orelse room));
            r.* = .{ .place = order[i], .row0 = m_tot, .rows = rows, .pos = room - back };
            m_tot += rows;
        }

        const m: i32 = @intCast(m_tot);
        const path = try arena.allocTensor(&.{m}, .int32);
        const k_new = try arena.allocTensor(&.{ 1, HKV, m, HD }, .bfloat16);
        const v_new = try arena.allocTensor(&.{ 1, HKV, m, HD }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ m, IDX }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{IDX}, .bfloat16);
        for ([_]qs.Tensor{ k_new, v_new, k_raw, norm_w }) |t| randomBf16(rand, t.hostSlice(u16).?);

        // Accepted rows form a path through the tree: rising row numbers with holes. Unused entries hold garbage.
        const acc = acc_lens.hostSlice(i32).?;
        const nodes = path.hostSlice(i32).?;
        @memset(nodes, std.math.maxInt(i32));
        for (requests, acc, 0..) |r, *a, i| {
            const rows: i32 = @intCast(r.rows);
            a.* = switch (i % 8) {
                0 => rows,
                5 => 0,
                6 => -1,
                7 => rows + 3, // more than the request has: all its rows
                else => rand.intRangeAtMost(i32, 1, rows),
            };
            const taken: u32 = @intCast(std.math.clamp(a.*, 0, rows));
            var left = taken;
            var next: u32 = 0;
            for (0..r.rows) |row| {
                if (rand.uintLessThan(u32, r.rows - @as(u32, @intCast(row))) >= left) continue;
                nodes[r.row0 + next] = @intCast(row);
                next += 1;
                left -= 1;
            }
            if (i % 8 == 3) nodes[r.row0] = rows; // outside the request: its first row
        }
        // A NaN key belongs to one request only.
        if (s.n_requests > 1) k_raw.hostSlice(u16).?[@as(usize, requests[1].row0) * IDX + 5] = 0x7FC0;

        const before = try Pools.alloc(arena, s);
        for (before.bits()) |b| randomBf16(rand, b);
        const expected = try Pools.alloc(arena, s);
        const got = try Pools.alloc(arena, s);
        expected.copyFrom(before);

        const picked = try arena.allocTensor(&.{ m, IDX }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (requests, acc) |r, a| {
            const taken: usize = @intCast(std.math.clamp(a, 0, @as(i32, @intCast(r.rows))));
            if (taken == 0) continue;
            const dst = picked.hostSlice(u16).?[@as(usize, r.row0) * IDX ..];
            for (0..taken) |j| {
                const node = nodes[r.row0 + j];
                const row: usize = r.row0 + @as(usize, if (node < r.rows) @intCast(node) else 0);
                @memcpy(dst[j * IDX ..][0..IDX], k_raw.hostSlice(u16).?[row * IDX ..][0..IDX]);
                for ([_]qs.Tensor{ k_new, v_new }, [_]qs.Tensor{ expected.k, expected.v }) |src, pool| {
                    for (0..HKV) |h| {
                        const from = (h * m_tot + row) * HD;
                        const to = ((r.place * HKV + h) * s.kv_cap + r.pos + j) * HD;
                        @memcpy(pool.hostSlice(u16).?[to..][0..HD], src.hostSlice(u16).?[from..][0..HD]);
                    }
                }
            }
            _ = try qsa.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
                .raw_tail = try sliceOf(expected.tail, r.place * TAIL_CAP * IDX, &.{ TAIL_CAP, IDX }),
                .k_raw = try sliceOf(picked, r.row0 * IDX, &.{ @intCast(taken), IDX }),
                .norm_w = norm_w,
                .k_pool = try sliceOf(expected.idx, r.place * s.pool_cap * IDX, &.{ @intCast(s.pool_cap), IDX }),
                .t_len = r.pos % 4,
                .k_commit = @intCast(taken),
                .nb_cached = r.pos / 4,
                .eps = EPS,
                .norm_add = s.norm_add,
                .rope_theta = THETA,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();

        return .{
            .spec = .{
                .requests = requests,
                .table = table,
                .acc_lens = acc_lens,
                .path = path,
                .k_new = k_new,
                .v_new = v_new,
                .k_raw = k_raw,
                .norm_w = norm_w,
                .k_pool = got.k,
                .v_pool = got.v,
                .idx_pool = got.idx,
                .raw_tail = got.tail,
                .eps = EPS,
                .norm_add = s.norm_add,
                .rope_theta = THETA,
            },
            .before = before,
            .expected = expected,
            .got = got,
        };
    }

    fn deinit(self: *CommitCase, gpa: std.mem.Allocator) void {
        gpa.free(self.spec.requests);
    }

    /// Differing values in K, V, pooled keys and tails after one commit with `psos`.
    fn run(self: CommitCase, ctx: *qs.Context, psos: requests_mod.CommitRequestsPsos) ![4]usize {
        self.got.copyFrom(self.before);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try requests_mod.encodeCommitRequestsWithPsos(&enc, psos, self.spec);
        enc.end();
        _ = try cb.commitAndWait();
        return self.got.differing(self.expected);
    }
};

const SAME: [4]usize = @splat(0);

test "gpu-qsa-requests-parity: commit of many requests equals one commit per request" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const psos = try requests_mod.prewarmCommitRequests(ctx.dev, &ctx.pipelines);

    const shapes = [_]Shape{
        .{ .label = "1 request, 1 place", .n_requests = 1, .places = 1 },
        .{ .label = "2 requests", .n_requests = 2, .places = 5 },
        .{ .label = "17 requests, plain decode", .n_requests = 17, .places = 32, .max_rows = 1 },
        .{ .label = "17 requests, 16 rows", .n_requests = 17, .places = 17, .max_rows = 16 },
        .{ .label = "64 requests", .n_requests = 64, .places = 80 },
        .{ .label = "64 requests, full places", .n_requests = 64, .places = 64, .near_end = 3 },
        .{ .label = "256 requests", .n_requests = 256, .places = 256 },
        .{ .label = "2 requests at 1M tokens", .n_requests = 2, .places = 2, .kv_cap = 1_048_576, .pool_cap = 262_144, .near_end = 9 },
    };
    for (shapes, 0..) |s, i| {
        const pool_bytes = s.places * (2 * HKV * s.kv_cap * HD + s.pool_cap * IDX + TAIL_CAP * IDX) * 2;
        var arena = try ctx.createArena(3 * pool_bytes + 64 * 1024 * 1024);
        defer arena.deinit();
        for (0..3) |round| {
            if (round > 0 and s.kv_cap > 65536) break;
            try arena.reset();
            var shape = s;
            shape.norm_add = if (round == 1) 1.0 else 0.0;
            var case = try CommitCase.init(gpa, &ctx, &arena, shape, 0xC0117 + i * 16 + round);
            defer case.deinit(gpa);
            const diff = try case.run(&ctx, psos);
            errdefer std.debug.print("{s}, round {d}: differing K {d}, V {d}, pooled {d}, tail {d}\n", .{ s.label, round, diff[0], diff[1], diff[2], diff[3] });
            try std.testing.expectEqual(SAME, diff);
        }
    }
}

test "gpu-qsa-requests-parity: broken commit kernels are caught" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const good = try requests_mod.prewarmCommitRequests(ctx.dev, &ctx.pipelines);
    const fc = try qsa.qsa_unified.makePoolKPrepFnConstants(4, 64);

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var case = try CommitCase.init(gpa, &ctx, &arena, .{ .label = "mutants", .n_requests = 64, .places = 80, .norm_add = 1.0 }, 0xBAD);
    defer case.deinit(gpa);
    try std.testing.expectEqual(SAME, try case.run(&ctx, good));

    const Kernel = enum { kv_append, pool_k_tail };
    const Mutant = struct { kernel: Kernel, name: []const u8, needle: []const u8, replacement: []const u8 };
    for ([_]Mutant{
        .{ .kernel = .kv_append, .name = "append ignores the path", .needle = "r.row0 + ::tnx_requests::path_row(b.qs__op_path, r, j)", .replacement = "r.row0 + j" },
        .{ .kernel = .kv_append, .name = "append ignores the accepted count", .needle = "if (j >= ::tnx_requests::accepted(b.qs__op_acc_lens, req, r.rows)) return;", .replacement = "if (j >= r.rows) return;" },
        .{ .kernel = .kv_append, .name = "append takes the request number as place", .needle = "ulong(r.place) * ulong(hkv)", .replacement = "ulong(req) * ulong(hkv)" },
        .{ .kernel = .kv_append, .name = "append trusts the path", .needle = "return (node < r.rows) ? node : 0u;", .replacement = "return metal::min(node, 65535u);" },
        .{ .kernel = .pool_k_tail, .name = "pooled keys go to the wrong place", .needle = "k_pool += size_t(req.place)", .replacement = "k_pool += size_t(QS_BLOCK_IDX_Y())" },
        .{ .kernel = .pool_k_tail, .name = "tails go to the wrong place", .needle = "raw_tail += size_t(req.place)", .replacement = "raw_tail += size_t(QS_BLOCK_IDX_Y())" },
        .{ .kernel = .pool_k_tail, .name = "raw keys of the first request", .needle = "k_raw += size_t(req.row0) * 128ul;", .replacement = "" },
        .{ .kernel = .pool_k_tail, .name = "all rows count as accepted", .needle = "k_commit = ::tnx_requests::accepted(b.qs__op_acc_lens, QS_BLOCK_IDX_Y(), req.rows);", .replacement = "k_commit = req.rows;" },
        .{ .kernel = .pool_k_tail, .name = "the weight is taken as 1 + w", .needle = "const float norm_add = p.qs__op_norm_add;", .replacement = "const float norm_add = 0.0f;" },
        .{ .kernel = .pool_k_tail, .name = "block positions start at 0", .needle = "(blocks_before<Binding>(p, req, ratio) + b_idx) * ratio", .replacement = "b_idx * ratio" },
    }) |m| {
        const bundle = switch (m.kernel) {
            .kv_append => requests_mod.KV_APPEND_REQUESTS_BUNDLE,
            .pool_k_tail => requests_mod.POOL_K_TAIL_REQUESTS_BUNDLE,
        };
        const pso = try harness.compileMutatedMslWithCache(
            gpa,
            ctx.dev,
            &ctx.pipelines,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            if (m.kernel == .kv_append) &.none else &fc,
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

fn acceptedRows(r: Request, acc: i32) u32 {
    return @intCast(std.math.clamp(acc, 0, @as(i32, @intCast(r.rows))));
}

pub const V1Kernel = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    pub fn init(
        gpa: std.mem.Allocator,
        ctx: *qs.Context,
        desc: qmlx.custom_kernel.KernelDesc,
        ins: []const qs.Tensor,
        out: qs.Tensor,
        templates: []const qmlx.custom_kernel.TemplateBinding,
    ) !V1Kernel {
        return initOuts(gpa, ctx, desc, ins, &.{out}, templates);
    }

    pub fn initOuts(
        gpa: std.mem.Allocator,
        ctx: *qs.Context,
        desc: qmlx.custom_kernel.KernelDesc,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        templates: []const qmlx.custom_kernel.TemplateBinding,
    ) !V1Kernel {
        var gen = try qmlx.custom_kernel.generateSource(gpa, desc, ins, outs, templates);
        errdefer gen.deinit(gpa);
        return .{ .gen = gen, .pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, desc.math_mode) };
    }

    pub fn encode(self: *const V1Kernel, ctx: *qs.Context, enc: *qs.Encoder, ins: []const qs.Tensor, out: qs.Tensor, grid: [3]u32, tg: u32) !void {
        return self.encodeOuts(ctx, enc, ins, &.{out}, grid, tg);
    }

    pub fn encodeOuts(self: *const V1Kernel, ctx: *qs.Context, enc: *qs.Encoder, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, tg: u32) !void {
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, self.pso, self.gen.shape_infos, ins, outs, grid, .{ tg, 1, 1 }, null);
    }
};

/// The same step in v1's layout, on pools of its own: K and V in one tensor, three tail rows per place.
const V1Step = struct {
    append_ins: [9]qs.Tensor,
    commit_ins: [11]qs.Tensor,
    append_dep: qs.Tensor,
    commit_dep: qs.Tensor,
    kv: qs.Tensor,
    idx: qs.Tensor,
    tail: qs.Tensor,

    fn init(arena: *qs.Arena, s: Shape, c: CommitCase) !V1Step {
        const n: i32 = @intCast(s.n_requests);
        const p: i32 = @intCast(s.places);
        const kv = try arena.allocTensor(&.{ p, 2, HKV, @intCast(s.kv_cap), HD }, .bfloat16);
        const idx = try arena.allocTensor(&.{ p, @intCast(s.pool_cap), IDX }, .bfloat16);
        const tail = try arena.allocTensor(&.{ p, V1_TAIL_CAP, IDX }, .bfloat16);
        const per_place = HKV * s.kv_cap * HD;
        const tail_values = V1_TAIL_CAP * IDX;
        for (0..s.places) |place| {
            for ([_]qs.Tensor{ c.before.k, c.before.v }, 0..) |src, i| {
                @memcpy(kv.hostSlice(u16).?[(place * 2 + i) * per_place ..][0..per_place], src.hostSlice(u16).?[place * per_place ..][0..per_place]);
            }
            @memcpy(tail.hostSlice(u16).?[place * tail_values ..][0..tail_values], c.before.tail.hostSlice(u16).?[place * TAIL_CAP * IDX ..][0..tail_values]);
        }
        @memcpy(idx.hostSlice(u16).?, c.before.idx.hostSlice(u16).?);

        const place_list = try arena.allocTensor(&.{n}, .int32);
        const row0 = try arena.allocTensor(&.{n}, .int32);
        const packs = try arena.allocTensor(&.{n}, .int32);
        const pos = try arena.allocTensor(&.{n}, .int32);
        const tail_len = try arena.allocTensor(&.{n}, .int32);
        const block0 = try arena.allocTensor(&.{n}, .int32);
        for (c.spec.requests, c.spec.acc_lens.hostSlice(i32).?, 0..) |r, acc, i| {
            const taken = acceptedRows(r, acc);
            var pack = taken;
            for (0..taken) |j| {
                const node = c.spec.path.hostSlice(i32).?[r.row0 + j];
                pack |= (if (node < r.rows) @as(u32, @intCast(node)) else 0) << @intCast(4 + 2 * j);
            }
            const values = [_]u32{ r.place, r.row0, pack, r.pos, r.pos % 4, r.pos / 4 };
            for ([_]qs.Tensor{ place_list, row0, packs, pos, tail_len, block0 }, values) |t, v| t.hostSlice(i32).?[i] = @bitCast(v);
        }
        const m_tot: i32 = @intCast(c.spec.path.hostSlice(i32).?.len);
        const append_params = try arena.allocTensor(&.{8}, .int32);
        const append_values = [8]i32{ n, p, HKV, @intCast(s.kv_cap), m_tot, @intCast(s.max_rows), 0, 0 };
        @memcpy(append_params.hostSlice(i32).?, &append_values);
        const commit_params = try arena.allocTensor(&.{8}, .int32);
        const commit_values = [8]i32{ n, p, @intCast(s.pool_cap), m_tot, 64, @bitCast(THETA), @bitCast(EPS), 0 };
        @memcpy(commit_params.hostSlice(i32).?, &commit_values);
        const dep_in = try arena.allocTensor(&.{1}, .int32);
        dep_in.hostSlice(i32).?[0] = 0;
        return .{
            .append_ins = .{ kv, c.spec.k_new, c.spec.v_new, place_list, pos, row0, packs, append_params, dep_in },
            .commit_ins = .{ tail, idx, c.spec.k_raw, c.spec.norm_w, place_list, row0, packs, tail_len, block0, commit_params, dep_in },
            .append_dep = try arena.allocTensor(&.{1}, .int32),
            .commit_dep = try arena.allocTensor(&.{1}, .int32),
            .kv = kv,
            .idx = idx,
            .tail = tail,
        };
    }

    /// Fails when v1 skipped work: K, V and tails are equal, block keys agree up to their last bits.
    fn expectSameWork(self: V1Step, s: Shape, c: CommitCase) !void {
        const per_place = HKV * s.kv_cap * HD;
        var blocks: usize = 0;
        for (c.spec.requests, c.spec.acc_lens.hostSlice(i32).?) |r, acc| {
            for ([_]qs.Tensor{ c.expected.k, c.expected.v }, 0..) |want, i| {
                try std.testing.expectEqualSlices(
                    u16,
                    want.hostSlice(u16).?[r.place * per_place ..][0..per_place],
                    self.kv.hostSlice(u16).?[(r.place * 2 + i) * per_place ..][0..per_place],
                );
            }
            const taken = acceptedRows(r, acc);
            if (taken == 0) continue;
            const tail_values = (r.pos + taken) % 4 * IDX;
            try std.testing.expectEqualSlices(
                u16,
                c.expected.tail.hostSlice(u16).?[r.place * TAIL_CAP * IDX ..][0..tail_values],
                self.tail.hostSlice(u16).?[r.place * V1_TAIL_CAP * IDX ..][0..tail_values],
            );
            for (r.pos / 4..(r.pos + taken) / 4) |block| {
                const at = (r.place * s.pool_cap + block) * IDX;
                for (c.expected.idx.hostSlice(u16).?[at..][0..IDX], self.idx.hostSlice(u16).?[at..][0..IDX]) |want, got| {
                    const w = harness.bf16BitsToF32(want);
                    if (std.math.isNan(w)) continue;
                    try std.testing.expectApproxEqAbs(w, harness.bf16BitsToF32(got), 0.05);
                }
                blocks += 1;
            }
        }
        try std.testing.expect(blocks > 0);
    }
};

const V1Commit = struct {
    append: V1Kernel,
    commit: V1Kernel,

    /// The kernels' names hold `tag`, so two tags are two programs of one kernel.
    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, step: V1Step, tag: []const u8) !V1Commit {
        // MLX compiled v1's kernels with its default, fast math.
        var append_name: [64]u8 = undefined;
        var append = try V1Kernel.init(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&append_name, "tnx_qsa_kv_pool_append_batch_pathpack_{s}", .{tag}),
            .input_names = &.{ "kv_pool", "k_acc", "v_acc", "slot_rows", "dst_offsets", "acc_src_offsets", "acc_lens", "params", "dep_in" },
            .output_names = &.{"dep_out"},
            .source = "#define QSA_KERNEL 41\n#define PATH_PACK 1\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &step.append_ins, step.append_dep, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }});
        errdefer append.gen.deinit(gpa);
        var commit_name: [64]u8 = undefined;
        return .{ .append = append, .commit = try V1Kernel.init(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&commit_name, "tnx_qsa_pool_commit_tails_blocks_pathpack_{s}", .{tag}),
            .input_names = &.{ "raw_tail_pool", "pooled_k_pool", "raw_k_all", "knorm", "slot_rows", "acc_src_offsets", "acc_lens", "old_tail_lens", "dst_blk_offsets", "params", "dep_in" },
            .output_names = &.{"dep_out"},
            .source = "#define QSA_KERNEL 42\n#define PATH_PACK 1\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &step.commit_ins, step.commit_dep, &.{.{ .name = "KNORM_T", .value = .{ .dtype = .bfloat16 } }}) };
    }

    fn deinit(self: *V1Commit, gpa: std.mem.Allocator) void {
        self.append.gen.deinit(gpa);
        self.commit.gen.deinit(gpa);
    }

    fn encode(self: *const V1Commit, ctx: *qs.Context, enc: *qs.Encoder, step: *const V1Step, s: Shape) !void {
        const n: u32 = @intCast(s.n_requests);
        try self.append.encode(ctx, enc, &step.append_ins, step.append_dep, .{ 32 * s.max_rows, 2 * HKV, n }, 32);
        try self.commit.encode(ctx, enc, &step.commit_ins, step.commit_dep, .{ 32, n, 1 }, 32);
    }
};

/// v1 packs a path of at most four rows.
const RACES = [_]Shape{
    .{ .label = "commit_1", .n_requests = 1, .places = 1, .kv_cap = 256, .pool_cap = 64, .max_rows = 4 },
    .{ .label = "commit_16", .n_requests = 16, .places = 16, .kv_cap = 256, .pool_cap = 64, .max_rows = 4 },
    .{ .label = "commit_64", .n_requests = 64, .places = 64, .kv_cap = 256, .pool_cap = 64, .max_rows = 4 },
    .{ .label = "commit_256", .n_requests = 256, .places = 256, .kv_cap = 256, .pool_cap = 64, .max_rows = 4 },
};
const RACE_ARENA_BYTES = 1024 * 1024 * 1024;
const RACE_SEED = 0x5EED;

test "gpu-qsa-requests-parity: v1 does the same work in the speed gate" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(RACE_ARENA_BYTES);
    defer arena.deinit();
    for (RACES) |s| {
        try arena.reset();
        var case = try CommitCase.init(gpa, &ctx, &arena, s, RACE_SEED);
        defer case.deinit(gpa);
        const step = try V1Step.init(&arena, s, case);
        var v1 = try V1Commit.init(gpa, &ctx, step, "parity");
        defer v1.deinit(gpa);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try v1.encode(&ctx, &enc, &step, s);
        enc.end();
        _ = try cb.commitAndWait();
        errdefer std.debug.print("{s}: v1 differs from the reference\n", .{s.label});
        try step.expectSameWork(s, case);
    }
}

const SpeedArm = struct {
    ctx: *qs.Context,
    shape: Shape,
    case: CommitCase,
    v1_step: V1Step,
    v1_a: ?V1Commit = null,
    v1_b: ?V1Commit = null,
    psos: ?requests_mod.CommitRequestsPsos = null,

    fn makeOldA(a: *@This()) anyerror!void {
        a.v1_a = try V1Commit.init(std.testing.allocator, a.ctx, a.v1_step, "a");
    }

    fn makeOldB(a: *@This()) anyerror!void {
        a.v1_b = try V1Commit.init(std.testing.allocator, a.ctx, a.v1_step, "b");
    }

    fn makeNew(a: *@This()) anyerror!void {
        a.psos = try requests_mod.prewarmCommitRequests(a.ctx.dev, &a.ctx.pipelines);
    }

    fn runV1(a: *@This(), v1: *const V1Commit, batch: usize) !void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            try v1.encode(a.ctx, &enc, &a.v1_step, a.shape);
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
            try requests_mod.encodeCommitRequestsWithPsos(&enc, a.psos.?, a.case.spec);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-qsa-requests-paired: commit of many requests against v1" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(RACE_ARENA_BYTES);
    defer arena.deinit();
    const s = try harness.pairedCase(Shape, &RACES);
    var case = try CommitCase.init(gpa, &ctx, &arena, s, RACE_SEED);
    defer case.deinit(gpa);
    var arm: SpeedArm = .{ .ctx = &ctx, .shape = s, .case = case, .v1_step = try V1Step.init(&arena, s, case) };
    defer if (arm.v1_a) |*v| v.deinit(gpa);
    defer if (arm.v1_b) |*v| v.deinit(gpa);

    // No retries: the paired gate counts a noisy row too, and averages over its processes. A commit takes about 10 us,
    // so with 2 ms per command buffer v1 differed from itself by 0.5 %.
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 8_000_000.0, .max_noise_retries = 0 };
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "v1", .make = SpeedArm.makeOldA },
        .{ .name = "copy", .make = SpeedArm.makeOldB },
        .{ .name = "v2", .make = SpeedArm.makeNew },
    });
    _ = try gate.time(gpa, .control, s.label, &arm, SpeedArm.runOldA, SpeedArm.runOldB, &.{}, cfg);
    _ = try gate.time(gpa, .pair, s.label, &arm, SpeedArm.runOldA, SpeedArm.runNew, &.{}, cfg);
    try gate.finish(1, "qsa_requests");
    try harness.doneSpeedGate();
    speed_done = true;
}
