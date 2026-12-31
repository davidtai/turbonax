// SPDX-License-Identifier: Apache-2.0
//! Attention of many requests in one launch per stage, against single requests on the served kernels, bit for bit.
//!
//! The reference runs `encodeDecodePartsTree` and `encodeDecodeMergeGate` once per request, on that request's slices.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");
const commit = @import("gpu_qsa_requests_parity.zig");

const requests_mod = qsa.many_requests;
const Request = requests_mod.Request;

const HQ: usize = 16;
const HKV: usize = 2;
const HD: usize = 256;
const OUT: usize = HQ * HD;
const KB: usize = 512;
const NS: usize = 65;
const SCALE: f32 = 1.0 / 16.0;
const EMPTY: i32 = std.math.maxInt(i32);
const NAN_BF16: u16 = 0x7FC0;

const Shape = struct {
    label: []const u8,
    n_requests: usize,
    places: usize,
    /// Pooled blocks of a request: from 512 to `nb_max`.
    nb_max: u32 = 600,
    max_rows: u32 = 8,
    epilogue: qsa.OutEpilogueKind = .bf16,

    fn gateStride(self: Shape) usize {
        return if (self.epilogue == .bf16) OUT else qsa.qsa_unified.STANDALONE_Q_STRIDE;
    }

    fn gateMode(self: Shape) qsa.GateMode {
        return if (self.epilogue == .bf16) .pre_sigmoid_bf16 else .raw_exact_exp;
    }

    fn arenaBytes(self: Shape) usize {
        const pool = self.places * HKV * (self.nb_max + 8) * 4 * HD * 2;
        const rows = self.n_requests * self.max_rows;
        const parts = (rows + 8) * HQ * NS * (HD + 2) * 4;
        return 2 * pool + parts + rows * 128 * 1024 + 64 * 1024 * 1024;
    }
};

fn view(base: qs.Tensor, first: usize, shape: []const i32) !qs.Tensor {
    const bytes = first * base.dtype.byteSize();
    const host: [*]u8 = @ptrCast(base.hostPtr().?);
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset() + bytes, host + bytes, shape, base.dtype);
    v.owner = base.owner;
    return v;
}

/// Repeats a random piece whose length is no multiple of a row, a head or a place, so that no two of them are equal.
fn fillPool(gpa: std.mem.Allocator, rand: std.Random, out: []u16) !void {
    const piece = try gpa.alloc(u16, 65_521);
    defer gpa.free(piece);
    commit.randomBf16(rand, piece);
    var at: usize = 0;
    while (at < out.len) : (at += piece.len) {
        const n = @min(piece.len, out.len - at);
        @memcpy(out[at..][0..n], piece[0..n]);
    }
}

/// 512 blocks in rising order: the `visible` new ones and a random choice of the `nb` old ones, `EMPTY` at the end.
fn chooseBlocks(rand: std.Random, out: []i32, nb: u32, visible: u32) void {
    var need: u32 = @min(nb, @as(u32, KB) - visible);
    var n: usize = 0;
    for (0..nb) |block| {
        if (rand.uintLessThan(u32, nb - @as(u32, @intCast(block))) >= need) continue;
        out[n] = @intCast(block);
        n += 1;
        need -= 1;
    }
    for (0..visible) |i| {
        out[n] = @intCast(nb + i);
        n += 1;
    }
    @memset(out[n..], EMPTY);
}

/// Copies rows `row0..row0 + rows` of a `[1, heads, m_tot, 256]` step tensor into a tensor of their own.
fn stepRows(arena: *qs.Arena, step: qs.Tensor, r: Request) !qs.Tensor {
    const heads: usize = @intCast(step.shape[1]);
    const m_tot: usize = @intCast(step.shape[2]);
    const own = try arena.allocTensor(&.{ 1, step.shape[1], @intCast(r.rows), HD }, .bfloat16);
    for (0..heads) |h| {
        @memcpy(own.hostSlice(u16).?[h * r.rows * HD ..][0 .. r.rows * HD], step.hostSlice(u16).?[(h * m_tot + r.row0) * HD ..][0 .. r.rows * HD]);
    }
    return own;
}

const AttentionCase = struct {
    shape: Shape,
    spec: requests_mod.AttentionRequestsSpec,
    gate_in: qs.Tensor,
    out: qs.Tensor,
    want: qs.Tensor,

    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: Shape, seed: u64) !AttentionCase {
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
        const masks = try gpa.alloc(u32, s.n_requests * s.max_rows);
        defer gpa.free(masks);
        var m_tot: u32 = 0;
        for (requests, extra_blocks, 0..) |*r, *extra, i| {
            const rows = if (i == 0) s.max_rows else rand.intRangeAtMost(u32, 1, s.max_rows);
            const nb = if (i + 1 == s.n_requests) s.nb_max else rand.intRangeAtMost(u32, KB, s.nb_max);
            const tail: u32 = @intCast((i + 3) % 4);
            // Even requests draft a chain, odd ones a tree.
            var max_depth: u32 = 0;
            const own = masks[m_tot..][0..rows];
            for (own, 0..) |*mask, row| {
                const above: u32 = if (row == 0) 0 else if (i % 2 == 0) own[row - 1] else own[rand.uintLessThan(usize, row)];
                mask.* = above | (@as(u32, 1) << @intCast(row));
                max_depth = @max(max_depth, @popCount(mask.*));
            }
            extra.* = (tail + max_depth) / 4;
            r.* = .{ .place = order[i], .row0 = m_tot, .rows = rows, .pos = nb * 4 + tail };
            m_tot += rows;
        }

        const n: i32 = @intCast(s.n_requests);
        const m: i32 = @intCast(m_tot);
        const kv_cap: usize = (s.nb_max + 4) * 4;
        const pool_shape = [_]i32{ @intCast(s.places), HKV, @intCast(kv_cap), HD };
        const case: AttentionCase = .{
            .shape = s,
            .spec = .{
                .requests = requests,
                .extra_blocks = extra_blocks,
                .table = try arena.allocTensor(&.{ n, requests_mod.REQUEST_WORDS }, .uint32),
                .extra_table = try arena.allocTensor(&.{n}, .uint32),
                .q = try arena.allocTensor(&.{ 1, HQ, m, HD }, .bfloat16),
                .k_new = try arena.allocTensor(&.{ 1, HKV, m, HD }, .bfloat16),
                .v_new = try arena.allocTensor(&.{ 1, HKV, m, HD }, .bfloat16),
                .k_pool = try arena.allocTensor(&pool_shape, .bfloat16),
                .v_pool = try arena.allocTensor(&pool_shape, .bfloat16),
                .ids = try arena.allocTensor(&.{ m, KB }, .int32),
                .ancestors = try arena.allocTensor(&.{m}, .uint32),
                .pacc = try arena.allocTensor(&.{ m, HQ, NS, HD }, .float32),
                .pml = try arena.allocTensor(&.{ m, HQ, NS, 2 }, .float32),
                .scale = SCALE,
            },
            .gate_in = try arena.allocTensor(&.{ m, @intCast(s.gateStride()) }, .bfloat16),
            .out = try arena.allocTensor(&.{ m, OUT }, .bfloat16),
            .want = try arena.allocTensor(&.{ m, OUT }, .bfloat16),
        };
        const spec = case.spec;
        for ([_]qs.Tensor{ spec.q, spec.k_new, spec.v_new, case.gate_in }) |t| commit.randomBf16(rand, t.hostSlice(u16).?);
        for ([_]qs.Tensor{ spec.k_pool, spec.v_pool }) |t| try fillPool(gpa, rand, t.hostSlice(u16).?);
        @memcpy(spec.ancestors.hostSlice(u32).?, masks[0..m_tot]);
        for (requests) |r| {
            for (r.row0..r.row0 + r.rows) |row| {
                const visible = (r.pos % 4 + @popCount(masks[row])) / 4;
                chooseBlocks(rand, spec.ids.hostSlice(i32).?[row * KB ..][0..KB], r.pos / 4, visible);
            }
        }
        // A NaN query and a NaN key belong to one request each.
        if (s.n_requests > 2) {
            spec.q.hostSlice(u16).?[(@as(usize, m_tot) + requests[1].row0) * HD + 9] = NAN_BF16;
            const block: usize = @intCast(spec.ids.hostSlice(i32).?[requests[2].row0 * KB + 7]);
            spec.k_pool.hostSlice(u16).?[(@as(usize, requests[2].place) * HKV * kv_cap + block * 4 + 1) * HD + 3] = NAN_BF16;
        }

        const pacc = try arena.allocTensor(&.{ 8, HQ, NS, HD }, .float32);
        const pml = try arena.allocTensor(&.{ 8, HQ, NS, 2 }, .float32);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (requests, extra_blocks) |r, extra| {
            const rows: i32 = @intCast(r.rows);
            const place = @as(usize, r.place) * HKV * kv_cap * HD;
            const own_shape = [_]i32{ 1, HKV, @intCast(kv_cap), HD };
            const own_pacc = try view(pacc, 0, &.{ rows, HQ, NS, HD });
            const own_pml = try view(pml, 0, &.{ rows, HQ, NS, 2 });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, .{
                .q = try stepRows(arena, spec.q, r),
                .k = try view(spec.k_pool, place, &own_shape),
                .v = try view(spec.v_pool, place, &own_shape),
                .nk = try stepRows(arena, spec.k_new, r),
                .nv = try stepRows(arena, spec.v_new, r),
                .blocks = try view(spec.ids, r.row0 * KB, &.{ 1, rows, KB }),
                .ancb = try view(spec.ancestors, r.row0, &.{rows}),
                .pacc = own_pacc,
                .pml = own_pml,
                .scale = SCALE,
                .plan = try qsa.QsaDecodeTreeSplitPlan.init(r.pos, r.rows, r.rows, r.pos / 4 + extra, true, KB, 4),
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, case.mergeSpec(
                own_pacc,
                own_pml,
                try view(case.gate_in, r.row0 * s.gateStride(), &.{ rows, @intCast(s.gateStride()) }),
                try view(case.want, r.row0 * OUT, &.{ rows, OUT }),
                false,
            ));
        }
        enc.end();
        _ = try cb.commitAndWait();
        return case;
    }

    fn deinit(self: *AttentionCase, gpa: std.mem.Allocator) void {
        gpa.free(self.spec.requests);
        gpa.free(self.spec.extra_blocks);
    }

    fn mergeSpec(self: AttentionCase, pacc: qs.Tensor, pml: qs.Tensor, gate_in: qs.Tensor, out: qs.Tensor, many_requests: bool) qsa.DecodeMergeGateSpec {
        const rotates = self.shape.epilogue == .fwht256_rot;
        return .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_in,
            .out = if (rotates) null else out,
            .x_rot = if (rotates) out else null,
            .epilogue = self.shape.epilogue,
            .gate_mode = self.shape.gateMode(),
            .many_requests = many_requests,
        };
    }

    /// Differing output values with `parts`.
    fn run(self: AttentionCase, ctx: *qs.Context, parts: qs.Pipeline) !usize {
        const merge = try qsa.prewarmDecodeMergeGate(ctx.dev, &ctx.pipelines, self.shape.epilogue, @intCast(self.shape.gateStride()), self.shape.gateMode(), NS);
        @memset(self.out.hostSlice(u16).?, 0x1234);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try requests_mod.encodeAttentionRequestsWithPso(&enc, parts, self.spec);
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeDecodeMergeGateWithPso(&enc, merge, self.mergeSpec(self.spec.pacc, self.spec.pml, self.gate_in, self.out, true));
        enc.end();
        _ = try cb.commitAndWait();
        var diff: usize = 0;
        for (self.want.hostSlice(u16).?, self.out.hostSlice(u16).?) |a, b| diff += @intFromBool(a != b);
        return diff;
    }

    fn nanRows(self: AttentionCase, r: Request) usize {
        var n: usize = 0;
        for (r.row0..r.row0 + r.rows) |row| {
            for (self.want.hostSlice(u16).?[row * OUT ..][0..OUT]) |v| {
                if (v & 0x7FFF > 0x7F80) {
                    n += 1;
                    break;
                }
            }
        }
        return n;
    }
};

test "gpu-qsa-requests-attention-parity: attention of many requests equals single requests" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const parts = try requests_mod.prewarmAttentionRequests(ctx.dev, &ctx.pipelines);

    for ([_]Shape{
        .{ .label = "1 request, 1 place", .n_requests = 1, .places = 1 },
        .{ .label = "2 requests", .n_requests = 2, .places = 5, .epilogue = .fwht256_rot },
        .{ .label = "17 requests, plain decode", .n_requests = 17, .places = 20, .max_rows = 1, .epilogue = .fwht256_rot },
        .{ .label = "17 requests, up to 8 rows, 64K tokens", .n_requests = 17, .places = 17, .nb_max = 16_384 },
        .{ .label = "64 requests, up to 4 rows", .n_requests = 64, .places = 80, .max_rows = 4, .epilogue = .fwht256_rot },
        .{ .label = "256 requests, up to 2 rows", .n_requests = 256, .places = 256, .max_rows = 2 },
        .{ .label = "2 requests at 1M tokens", .n_requests = 2, .places = 2, .nb_max = 262_136 },
    }, 0..) |s, i| {
        var arena = try ctx.createArena(s.arenaBytes());
        defer arena.deinit();
        var case = try AttentionCase.init(gpa, &ctx, &arena, s, 0xA77 + i);
        defer case.deinit(gpa);
        const diff = try case.run(&ctx, parts);
        errdefer std.debug.print("{s}: {d} differing values\n", .{ s.label, diff });
        try std.testing.expectEqual(@as(usize, 0), diff);
        if (s.n_requests > 2) {
            // The NaN values reach their own request and no other.
            for (case.spec.requests, 0..) |r, line| try std.testing.expectEqual(line == 1 or line == 2, case.nanRows(r) > 0);
        }
    }
}

test "gpu-qsa-requests-attention-parity: broken attention kernels are caught" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const s: Shape = .{ .label = "mutants", .n_requests = 12, .places = 15 };
    var arena = try ctx.createArena(s.arenaBytes());
    defer arena.deinit();
    var case = try AttentionCase.init(gpa, &ctx, &arena, s, 0xBAD);
    defer case.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), try case.run(&ctx, try requests_mod.prewarmAttentionRequests(ctx.dev, &ctx.pipelines)));

    const bundle = requests_mod.ATTENTION_REQUESTS_BUNDLE;
    const Mutant = struct { name: []const u8, needle: []const u8, replacement: []const u8 };
    for ([_]Mutant{
        .{ .name = "keys of the wrong place", .needle = "k_base += (long)req.place", .replacement = "k_base += (long)line" },
        .{ .name = "values of the wrong place", .needle = "v_base += (long)req.place", .replacement = "v_base += (long)line" },
        .{ .name = "step rows of the first request", .needle = "nk_row0 = (long)req.row0;", .replacement = "" },
        .{ .name = "first row given to the request before", .needle = "row >= r.row0 + r.rows", .replacement = "row > r.row0 + r.rows" },
        .{ .name = "new blocks hidden", .needle = " + (int)b.qs__op_extra_blocks[line];", .replacement = ";" },
        .{ .name = "tail ignored", .needle = "p0 = (int)req.pos;", .replacement = "p0 = (int)(req.pos & ~3u);" },
        .{ .name = "only the first step row", .needle = "nk_len = (int)req.rows;", .replacement = "nk_len = 1;" },
    }) |m| {
        const pso = try harness.compileMutatedMslWithCache(
            gpa,
            ctx.dev,
            &ctx.pipelines,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &.none,
            .{ .name = m.name, .site_class = .bounds, .needle = m.needle, .replacement = m.replacement },
        );
        errdefer std.debug.print("not caught: {s}\n", .{m.name});
        try std.testing.expect(try case.run(&ctx, pso) > 0);
    }
}
