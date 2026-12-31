// SPDX-License-Identifier: Apache-2.0
//! Attention of many requests in one launch per stage, against single requests on the served kernels, bit for bit.
//!
//! The reference runs `encodeDecodePartsTree` and `encodeDecodeMergeGate` once per request, on that request's slices.
//! A request with one row must also equal the plain decode step of one request, which appends first and then reads the
//! pool through `encodeDecodePartsFc`.
//!
//! The speed gate runs against v1's launches for many requests: `QSA_KERNEL` 40 as the plugin served it
//! (`TNX_QSA_TREE_MULTIQ=2`: the rows of a request share the tokens they read) and its merge, `QSA_KERNEL` 10. The new
//! merge also multiplies by the gate, which v1 did in another launch that is not timed. Cases with `solo` time one
//! launch per request on the served kernels in place of the new launches.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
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
const ONE_BF16: u16 = 0x3F80;

const Shape = struct {
    label: []const u8,
    n_requests: usize,
    places: usize,
    /// Pooled blocks of a request: from 512 to `nb_max`.
    nb_max: u32 = 600,
    max_rows: u32 = 8,
    epilogue: qsa.OutEpilogueKind = .bf16,
    /// For the speed gate: every request has `max_rows` rows and `nb_max` blocks, no value is NaN, and the gate is 1.
    even: bool = false,

    fn gateStride(self: Shape) usize {
        return if (self.epilogue == .bf16) OUT else qsa.qsa_unified.STANDALONE_Q_STRIDE;
    }

    fn gateMode(self: Shape) qsa.GateMode {
        return if (self.epilogue == .bf16) .pre_sigmoid_bf16 else .raw_exact_exp;
    }

    fn arenaBytes(self: Shape) usize {
        const pool = self.places * HKV * (self.nb_max + 8) * 4 * HD * 2;
        const rows = self.n_requests * self.max_rows;
        const parts = rows * HQ * NS * (HD + 2) * 4;
        // The single requests have parts of their own.
        return 2 * pool + 2 * parts + rows * 128 * 1024 + 64 * 1024 * 1024;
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

/// One request on the served kernels.
const Solo = struct {
    parts: qsa.decode.DecodePartsTreeSpec,
    merge: qsa.DecodeMergeGateSpec,
};

fn encodeSolos(ctx: *qs.Context, enc: *qs.Encoder, solos: []const Solo) !void {
    for (solos) |s| _ = try qsa.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, enc, s.parts);
    enc.memoryBarrierBuffers();
    for (solos) |s| _ = try qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, enc, s.merge);
}

const AttentionCase = struct {
    solos: []const Solo,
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
            const rows = if (i == 0 or s.even) s.max_rows else rand.intRangeAtMost(u32, 1, s.max_rows);
            const nb = if (i + 1 == s.n_requests or s.even) s.nb_max else rand.intRangeAtMost(u32, KB, s.nb_max);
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
        const solos = try gpa.alloc(Solo, s.n_requests);
        errdefer gpa.free(solos);
        const case: AttentionCase = .{
            .solos = solos,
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
        if (s.even) @memset(case.gate_in.hostSlice(u16).?, ONE_BF16);
        if (s.n_requests > 2 and !s.even) {
            spec.q.hostSlice(u16).?[(@as(usize, m_tot) + requests[1].row0) * HD + 9] = NAN_BF16;
            const block: usize = @intCast(spec.ids.hostSlice(i32).?[requests[2].row0 * KB + 7]);
            spec.k_pool.hostSlice(u16).?[(@as(usize, requests[2].place) * HKV * kv_cap + block * 4 + 1) * HD + 3] = NAN_BF16;
        }

        for (requests, extra_blocks, solos) |r, extra, *solo| {
            const rows: i32 = @intCast(r.rows);
            const place = @as(usize, r.place) * HKV * kv_cap * HD;
            const own_shape = [_]i32{ 1, HKV, @intCast(kv_cap), HD };
            const pacc = try arena.allocTensor(&.{ rows, HQ, NS, HD }, .float32);
            const pml = try arena.allocTensor(&.{ rows, HQ, NS, 2 }, .float32);
            solo.* = .{
                .parts = .{
                    .q = try stepRows(arena, spec.q, r),
                    .k = try view(spec.k_pool, place, &own_shape),
                    .v = try view(spec.v_pool, place, &own_shape),
                    .nk = try stepRows(arena, spec.k_new, r),
                    .nv = try stepRows(arena, spec.v_new, r),
                    .blocks = try view(spec.ids, r.row0 * KB, &.{ 1, rows, KB }),
                    .ancb = try view(spec.ancestors, r.row0, &.{rows}),
                    .pacc = pacc,
                    .pml = pml,
                    .scale = SCALE,
                    .plan = try qsa.QsaDecodeTreeSplitPlan.init(r.pos, r.rows, r.rows, r.pos / 4 + extra, true, KB, 4),
                },
                .merge = case.mergeSpec(
                    pacc,
                    pml,
                    try view(case.gate_in, r.row0 * s.gateStride(), &.{ rows, @intCast(s.gateStride()) }),
                    try view(case.want, r.row0 * OUT, &.{ rows, OUT }),
                    false,
                ),
            };
        }
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try encodeSolos(ctx, &enc, solos);
        enc.end();
        _ = try cb.commitAndWait();
        return case;
    }

    fn deinit(self: *AttentionCase, gpa: std.mem.Allocator) void {
        gpa.free(self.solos);
        gpa.free(self.spec.requests);
        gpa.free(self.spec.extra_blocks);
    }

    fn prewarmMerge(self: AttentionCase, ctx: *qs.Context) !qs.Pipeline {
        return qsa.prewarmDecodeMergeGate(ctx.dev, &ctx.pipelines, self.shape.epilogue, @intCast(self.shape.gateStride()), self.shape.gateMode(), NS);
    }

    fn encode(self: AttentionCase, enc: *qs.Encoder, parts: qs.Pipeline, merge: qs.Pipeline) !void {
        try requests_mod.encodeAttentionRequestsWithPso(enc, parts, self.spec);
        enc.memoryBarrierBuffers();
        _ = try qsa.encodeDecodeMergeGateWithPso(enc, merge, self.mergeSpec(self.spec.pacc, self.spec.pml, self.gate_in, self.out, true));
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
        const merge = try self.prewarmMerge(ctx);
        @memset(self.out.hostSlice(u16).?, 0x1234);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try self.encode(&enc, parts, merge);
        enc.end();
        _ = try cb.commitAndWait();
        var diff: usize = 0;
        for (self.want.hostSlice(u16).?, self.out.hostSlice(u16).?) |a, b| diff += @intFromBool(a != b);
        return diff;
    }

    const PlainSteps = struct { n: usize = 0, with_64_splits: usize = 0, diff: usize = 0 };

    /// Runs every request with one row as a model serves a plain decode step of one request: its K and V go into the
    /// pool first, then `encodeDecodePartsFc` reads the pool alone, with 64 or 65 splits. Returns the output values that
    /// differ from the tree form. Without `append` the pool misses the new row.
    fn plainSteps(self: AttentionCase, ctx: *qs.Context, append: bool) !PlainSteps {
        var got: PlainSteps = .{};
        @memset(self.out.hostSlice(u16).?, 0x1234);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (self.spec.requests, self.solos) |r, solo| {
            if (r.rows != 1) continue;
            const t = solo.parts;
            if (append) {
                const kv_cap: usize = @intCast(t.k.shape[2]);
                for ([_][2]qs.Tensor{ .{ t.nk, t.k }, .{ t.nv, t.v } }) |pair| {
                    for (0..HKV) |h| @memcpy(pair[1].hostSlice(u16).?[(h * kv_cap + r.pos) * HD ..][0..HD], pair[0].hostSlice(u16).?[h * HD ..][0..HD]);
                }
            }
            const plan = try qsa.QsaDecodeSplitPlan.init(r.pos + 1, KB, 4);
            got.n += 1;
            got.with_64_splits += @intFromBool(plan.n_splits == 64);
            const splits: i32 = @intCast(plan.n_splits);
            const pacc = try view(t.pacc, 0, &.{ HQ, splits, HD });
            const pml = try view(t.pml, 0, &.{ HQ, splits, 2 });
            _ = try qsa.prewarmDecodePartsFc(ctx.dev, &ctx.pipelines, .{
                .ratio = plan.ratio,
                .kb = plan.kb,
                .bl_s2 = @intCast(t.blocks.strides[2]),
                .q_s1 = @intCast(t.q.strides[1]),
                .q_s3 = @intCast(t.q.strides[3]),
                .k_s2 = @intCast(t.k.strides[2]),
                .k_s3 = @intCast(t.k.strides[3]),
                .v_s2 = @intCast(t.v.strides[2]),
                .v_s3 = @intCast(t.v.strides[3]),
            });
            _ = try qsa.encodeDecodePartsFc(ctx.dev, &ctx.pipelines, &enc, .{
                .q = t.q,
                .k = t.k,
                .v = t.v,
                .blocks = t.blocks,
                .pacc = pacc,
                .pml = pml,
                .scale = SCALE,
                .plan = plan,
            });
            enc.memoryBarrierBuffers();
            const out = try view(self.out, r.row0 * OUT, &.{ 1, OUT });
            _ = try qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, self.mergeSpec(pacc, pml, solo.merge.gate_in, out, false));
        }
        enc.end();
        _ = try cb.commitAndWait();
        for (self.spec.requests) |r| {
            if (r.rows != 1) continue;
            const at = r.row0 * OUT;
            for (self.want.hostSlice(u16).?[at..][0..OUT], self.out.hostSlice(u16).?[at..][0..OUT]) |a, b| got.diff += @intFromBool(a != b);
        }
        return got;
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
        .{ .label = "17 requests, plain decode, 64K tokens", .n_requests = 17, .places = 17, .max_rows = 1, .nb_max = 16_384 },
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
        if (s.max_rows == 1) try std.testing.expect((try case.plainSteps(&ctx, false)).diff > 0);
        const plain = try case.plainSteps(&ctx, true);
        errdefer std.debug.print("{s}: {d} plain steps, {d} with 64 splits, {d} differing values\n", .{ s.label, plain.n, plain.with_64_splits, plain.diff });
        try std.testing.expectEqual(@as(usize, 0), plain.diff);
        if (s.max_rows == 1) {
            try std.testing.expectEqual(s.n_requests, plain.n);
            try std.testing.expect(plain.with_64_splits > 0 and plain.with_64_splits < plain.n);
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

const v1_qsa_src = @embedFile("ref/v1/attention/qsa.metal");

/// v1's attention of the same step. Its pool holds K and V in one tensor, and its output is ordered by head.
const V1Step = struct {
    parts_ins: [10]qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
    /// The rows of a request share the tokens that they read.
    shares: bool,
    n_splits: u32,
    n_requests: u32,
    m_tot: u32,

    /// The choices of `qsaGatherSdpaTreePooledWithOpts`.
    fn init(arena: *qs.Arena, c: AttentionCase) !V1Step {
        const spec = c.spec;
        const n: u32 = @intCast(spec.requests.len);
        const m_tot: u32 = @intCast(spec.q.shape[2]);
        const places = spec.k_pool.shape[0];
        const kv_cap = spec.k_pool.shape[2];
        const shares = c.shape.max_rows > 1;
        std.debug.assert(c.shape.max_rows <= 5);
        const ch: u32 = if (!shares) 32 else if (n >= 4) 256 else 64;
        const n_splits = try std.math.divCeil(u32, KB * 4 + 4 + 16, ch);

        const kv = try arena.allocTensor(&.{ places, 2, HKV, kv_cap, HD }, .bfloat16);
        const per_place = HKV * @as(usize, @intCast(kv_cap)) * HD;
        for (0..@intCast(places)) |place| {
            for ([_]qs.Tensor{ spec.k_pool, spec.v_pool }, 0..) |src, i| {
                @memcpy(kv.hostSlice(u16).?[(place * 2 + i) * per_place ..][0..per_place], src.hostSlice(u16).?[place * per_place ..][0..per_place]);
            }
        }
        const place_list = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const pos = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const meta = try arena.allocTensor(&.{@intCast(16 + n * 8)}, .int32);
        const words = meta.hostSlice(i32).?;
        const head = [16]i32{ 4, @bitCast(SCALE), @intCast(m_tot), KB, @intCast(n), places, HKV, kv_cap, 0, 0, HQ, @intCast(n_splits), 0, 0, 0, 0 };
        @memcpy(words[0..16], &head);
        for (spec.requests, spec.extra_blocks, 0..) |r, extra, i| {
            place_list.hostSlice(i32).?[i] = @intCast(r.place);
            pos.hostSlice(i32).?[i] = @intCast(r.pos);
            const line = [8]i32{ @intCast(r.row0), @intCast(r.rows), KB, @intCast(r.pos / 4 + extra), 1, 0, 0, 0 };
            @memcpy(words[16 + i * 8 ..][0..8], &line);
        }
        const dep_in = try arena.allocTensor(&.{1}, .int32);
        dep_in.hostSlice(i32).?[0] = 0;
        return .{
            .parts_ins = .{ spec.q, spec.k_new, spec.v_new, spec.ids, spec.ancestors, kv, place_list, pos, meta, dep_in },
            .pacc = try arena.allocTensor(&.{ HQ, @intCast(m_tot), @intCast(n_splits), HD }, .float32),
            .pml = try arena.allocTensor(&.{ HQ, @intCast(m_tot), @intCast(n_splits), 2 }, .float32),
            .out = try arena.allocTensor(&.{ 1, HQ, @intCast(m_tot), HD }, .bfloat16),
            .shares = shares,
            .n_splits = n_splits,
            .n_requests = n,
            .m_tot = m_tot,
        };
    }

    /// Fails when v1 skipped work. It sums in another order, so the last bits may differ.
    fn expectSameWork(self: V1Step, c: AttentionCase) !void {
        var largest: f32 = 0.0;
        for (0..self.m_tot) |row| {
            for (0..HQ) |h| {
                const want = c.want.hostSlice(u16).?[(row * HQ + h) * HD ..][0..HD];
                const got = self.out.hostSlice(u16).?[(h * self.m_tot + row) * HD ..][0..HD];
                for (want, got) |a, b| {
                    const w = harness.bf16BitsToF32(a);
                    largest = @max(largest, @abs(w));
                    try std.testing.expectApproxEqAbs(w, harness.bf16BitsToF32(b), 2e-4 + @abs(w) / 64.0);
                }
            }
        }
        try std.testing.expect(largest > 0.02);
    }
};

const V1Launches = struct {
    parts: commit.V1Kernel,
    merge: commit.V1Kernel,

    /// The kernels' names hold `tag`, so two tags are two programs of one kernel.
    fn init(gpa: std.mem.Allocator, ctx: *qs.Context, step: V1Step, tag: []const u8) !V1Launches {
        const Binding = @import("quickmlx").custom_kernel.TemplateBinding;
        // MLX compiled v1's kernels with its default, fast math.
        var parts_name: [64]u8 = undefined;
        const bindings = [_]Binding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GQA", .value = .{ .int = 8 } },
            .{ .name = "CH", .value = .{ .int = 32 } },
        };
        var parts = try commit.V1Kernel.initOuts(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&parts_name, "tnx_qsa_tree_dec_pooled_{s}", .{tag}),
            .input_names = &.{ "qb", "nkb", "nvb", "blkb", "ancb", "kv_pool", "slot_rows", "hist_lens", "metab", "dep_in" },
            .output_names = &.{ "pacc", "pml" },
            .source = if (step.shares) "#define QSA_KERNEL 40\n#define K40_MULTIQ 1\n" ++ v1_qsa_src else "#define QSA_KERNEL 40\n#define K40_MULTIQ 0\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &step.parts_ins, &.{ step.pacc, step.pml }, if (step.shares) bindings[0..2] else &bindings);
        errdefer parts.gen.deinit(gpa);
        var merge_name: [64]u8 = undefined;
        return .{ .parts = parts, .merge = try commit.V1Kernel.init(gpa, ctx, .{
            .name = try std.fmt.bufPrint(&merge_name, "tnx_qsa_small_s_merge_{s}", .{tag}),
            .input_names = &.{ "pacc", "pml" },
            .output_names = &.{"out"},
            .source = "#define QSA_KERNEL 10\n" ++ v1_qsa_src,
            .header = "#define QSA_HEADER_STD\n" ++ v1_qsa_src,
            .atomic_outputs = false,
            .math_mode = .fast,
        }, &.{ step.pacc, step.pml }, step.out, bindings[0..1]) };
    }

    fn deinit(self: *V1Launches, gpa: std.mem.Allocator) void {
        self.parts.gen.deinit(gpa);
        self.merge.gen.deinit(gpa);
    }

    fn encode(self: *const V1Launches, ctx: *qs.Context, enc: *qs.Encoder, step: *const V1Step) !void {
        const outs = [_]qs.Tensor{ step.pacc, step.pml };
        try self.parts.encodeOuts(ctx, enc, &step.parts_ins, &outs, .{ step.n_splits * 256, HKV, if (step.shares) step.n_requests else step.m_tot }, 256);
        enc.memoryBarrierBuffers();
        try self.merge.encode(ctx, enc, &outs, step.out, .{ HD, step.m_tot, HQ }, HD);
    }
};

const Race = struct {
    label: []const u8,
    shape: Shape,
    /// Time one launch per request in place of the new launches.
    solo: bool = false,
};

fn even(comptime n: usize, comptime rows: u32) Shape {
    return .{ .label = "race", .n_requests = n, .places = n, .nb_max = 4096, .max_rows = rows, .even = true };
}

const RACES = [_]Race{
    .{ .label = "n1_r1", .shape = even(1, 1) },
    .{ .label = "n4_r1", .shape = even(4, 1) },
    .{ .label = "n16_r1", .shape = even(16, 1) },
    .{ .label = "n64_r1", .shape = even(64, 1) },
    .{ .label = "n1_r4", .shape = even(1, 4) },
    .{ .label = "n4_r4", .shape = even(4, 4) },
    .{ .label = "n16_r4", .shape = even(16, 4) },
    .{ .label = "n64_r4", .shape = even(64, 4) },
    .{ .label = "n4_r1_solo", .shape = even(4, 1), .solo = true },
    .{ .label = "n16_r1_solo", .shape = even(16, 1), .solo = true },
    .{ .label = "n4_r4_solo", .shape = even(4, 4), .solo = true },
    .{ .label = "n16_r4_solo", .shape = even(16, 4), .solo = true },
};
const RACE_SEED = 0x5EED;

fn raceArena(ctx: *qs.Context, s: Shape) !qs.Arena {
    return ctx.createArena(2 * s.arenaBytes());
}

test "gpu-qsa-requests-attention-parity: v1 does the same work in the speed gate" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    for (RACES) |race| {
        if (race.solo) continue;
        var arena = try raceArena(&ctx, race.shape);
        defer arena.deinit();
        var case = try AttentionCase.init(gpa, &ctx, &arena, race.shape, RACE_SEED);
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
    case: AttentionCase,
    solo: bool,
    v1_step: V1Step,
    v1_a: ?V1Launches = null,
    v1_b: ?V1Launches = null,
    parts: ?qs.Pipeline = null,
    merge: ?qs.Pipeline = null,

    fn makeOldA(a: *@This()) anyerror!void {
        a.v1_a = try V1Launches.init(std.testing.allocator, a.ctx, a.v1_step, "a");
    }

    fn makeOldB(a: *@This()) anyerror!void {
        a.v1_b = try V1Launches.init(std.testing.allocator, a.ctx, a.v1_step, "b");
    }

    fn makeNew(a: *@This()) anyerror!void {
        a.parts = try requests_mod.prewarmAttentionRequests(a.ctx.dev, &a.ctx.pipelines);
        a.merge = try a.case.prewarmMerge(a.ctx);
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
            if (a.solo) try encodeSolos(a.ctx, &enc, a.case.solos) else try a.case.encode(&enc, a.parts.?, a.merge.?);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-qsa-requests-attention-paired: attention of many requests against v1" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    const race = try harness.pairedCase(Race, &RACES);
    var arena = try raceArena(&ctx, race.shape);
    defer arena.deinit();
    var case = try AttentionCase.init(gpa, &ctx, &arena, race.shape, RACE_SEED);
    defer case.deinit(gpa);
    var arm: SpeedArm = .{ .ctx = &ctx, .case = case, .solo = race.solo, .v1_step = try V1Step.init(&arena, case) };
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
    try gate.finish(1, "qsa_requests_attention");
    try harness.doneSpeedGate();
    speed_done = true;
}
