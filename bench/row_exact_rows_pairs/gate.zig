// SPDX-License-Identifier: Apache-2.0
//! `RowExactAffineQmvCore` with 1 to 16 rows, base checkout against this checkout, on the shapes that
//! oQ4e serves. The weights of one submit are larger than the 96 MiB system cache of an M5 Ultra, so a
//! second weight pass reads memory again, as it does in a served check step.
//!   - `rows-sources`: writes the Metal source of every kernel of the base, from both checkouts, to
//!     `ROWS_SOURCES/{old,new}`, so that the box script can compare the compiled code.
//!   - `rows-bits`:   every shape and row count, first and last layer, 0 differing bytes. For 1 to 4 rows
//!     also the same threadgroups, threads and pipeline limit.
//!   - `rows-paired`: times the case in `ROWS_CASE` ("<shape> m<rows>") with the standard paired gate.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const old_bf16 = @import("old_bf16");
const new_bf16 = @import("new_bf16");

const MAX_ROWS: i32 = 16;
const MAX_LAYERS = 256;
const MAX_PARTS = 4;

const Shape = enum { gdn_in, attn_in, out_proj, lm_head, router };

const Spec = struct { bits: i32, k: i32, n: []const i32, layers: usize };

fn specOf(shape: Shape) Spec {
    return switch (shape) {
        .gdn_in => .{ .bits = 8, .k = 2048, .n = &.{ 8192, 4096, 32, 32 }, .layers = 16 }, // 430 MB
        .attn_in => .{ .bits = 8, .k = 2048, .n = &.{ 8192, 512, 512, 640 }, .layers = 16 }, // 343 MB
        .out_proj => .{ .bits = 8, .k = 4096, .n = &.{2048}, .layers = 32 }, // 285 MB
        .lm_head => .{ .bits = 6, .k = 2048, .n = &.{248320}, .layers = 1 }, // 413 MB
        .router => .{ .bits = 16, .k = 2048, .n = &.{256}, .layers = 256 }, // 268 MB
    };
}

fn splitmix64(seed: u64, idx: u64) u64 {
    var z: u64 = seed +% (idx +% 1) *% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*e, i| e.* = @truncate(splitmix64(seed, i));
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*e, i| {
        const u: f32 = @floatFromInt(splitmix64(seed, i) & 0xFFFF);
        e.* = qs.f32ToBf16(((u / 32768.0) - 1.0) * scale);
    }
}

fn firstRows(t: qs.Tensor, rows: i32) qs.Tensor {
    var v = t;
    v.shape[0] = rows;
    return v;
}

fn bytes(t: qs.Tensor) []u8 {
    const ptr: [*]u8 = @ptrCast(t.hostPtr().?);
    return ptr[0..t.nbytes()];
}

/// The router uses only `w`.
const Part = struct { w: qs.Tensor, s: qs.Tensor, b: qs.Tensor };
const Launch = struct { grid: [3]u32, tg: [3]u32, max_tg_threads: u32 };

const Bench = struct {
    ctx: qs.Context,
    pc_old: qs.PipelineCache,
    pc_again: qs.PipelineCache,
    pc_new: qs.PipelineCache,
    arena: qs.Arena,
    shape: Shape,
    rows: i32,
    x: qs.Tensor,
    y: [MAX_PARTS]qs.Tensor,
    layers: [MAX_LAYERS][MAX_PARTS]Part,

    fn init(p: *Bench, shape: Shape) !void {
        const a = std.testing.allocator;
        p.ctx = try qs.Context.init(a);
        errdefer p.ctx.deinit();
        if (p.ctx.dev.vt.kind != .metal) return error.NeedsMetal;
        p.pc_old = .init(a);
        errdefer p.pc_old.deinit();
        p.pc_again = .init(a);
        errdefer p.pc_again.deinit();
        p.pc_new = .init(a);
        errdefer p.pc_new.deinit();
        p.arena = try p.ctx.createArena(640 * 1024 * 1024);
        errdefer p.arena.deinit();
        p.shape = shape;
        p.rows = 1;

        const spec = specOf(shape);
        p.x = try p.arena.allocTensor(&.{ MAX_ROWS, spec.k }, .bfloat16);
        fillBf16(p.x.hostSlice(u16).?, 0x8_0001, 1.0);
        for (spec.n, 0..) |n, i| {
            p.y[i] = try p.arena.allocTensor(&.{ MAX_ROWS, n }, if (shape == .lm_head) .float32 else .bfloat16);
        }
        for (0..spec.layers) |li| {
            for (spec.n, 0..) |n, i| {
                if (shape == .router) {
                    p.layers[li][i].w = try p.arena.allocTensor(&.{ n, spec.k }, .bfloat16);
                    fillBf16(p.layers[li][i].w.hostSlice(u16).?, 0x8_1000 + @as(u64, li), 0.25);
                    continue;
                }
                const part: Part = .{
                    .w = try p.arena.allocTensor(&.{ n, @divExact(spec.k * spec.bits, 32) }, .uint32),
                    .s = try p.arena.allocTensor(&.{ n, @divExact(spec.k, 64) }, .bfloat16),
                    .b = try p.arena.allocTensor(&.{ n, @divExact(spec.k, 64) }, .bfloat16),
                };
                const seed = 0x8_1000 + @as(u64, li * MAX_PARTS + i) * 8;
                fillU32(part.w.hostSlice(u32).?, seed);
                fillBf16(part.s.hostSlice(u16).?, seed + 1, 0.002);
                fillBf16(part.b.hostSlice(u16).?, seed + 2, 0.25);
                p.layers[li][i] = part;
            }
        }
    }

    fn deinit(p: *Bench) void {
        p.arena.deinit();
        p.pc_new.deinit();
        p.pc_again.deinit();
        p.pc_old.deinit();
        p.ctx.deinit();
    }

    /// The served single Q8 calls bind pipelines that were prepared at load.
    fn prepare(p: *Bench, comptime bf16: type, cache: *qs.PipelineCache) !void {
        if (p.shape != .out_proj) return;
        const spec = specOf(.out_proj);
        _ = try bf16.prewarmQ8G64Fc(p.ctx.dev, cache, @intCast(p.rows), @intCast(spec.n[0]), @intCast(spec.k));
    }

    fn launchOf(r: anytype) Launch {
        return .{ .grid = r.grid, .tg = r.tg, .max_tg_threads = r.max_tg_threads };
    }

    fn encodeLayer(p: *Bench, comptime bf16: type, cache: *qs.PipelineCache, enc: *qs.Encoder, li: usize) !Launch {
        const rq = bf16.row_exact_qmv;
        const x = firstRows(p.x, p.rows);
        const l = &p.layers[li];
        return switch (p.shape) {
            .gdn_in, .attn_in => launchOf(try rq.encodeGroup4Q8G64(p.ctx.dev, cache, enc, .{
                .x_in = x,
                .m0 = .{ .w_q = l[0].w, .scales = l[0].s, .biases = l[0].b },
                .m1 = .{ .w_q = l[1].w, .scales = l[1].s, .biases = l[1].b },
                .m2 = .{ .w_q = l[2].w, .scales = l[2].s, .biases = l[2].b },
                .m3 = .{ .w_q = l[3].w, .scales = l[3].s, .biases = l[3].b },
                .y0 = firstRows(p.y[0], p.rows),
                .y1 = firstRows(p.y[1], p.rows),
                .y2 = firstRows(p.y[2], p.rows),
                .y3 = firstRows(p.y[3], p.rows),
            })),
            .out_proj => launchOf(try rq.encodeQ8G64Fc(p.ctx.dev, cache, enc, .{
                .x_in = x,
                .w_q = l[0].w,
                .scales = l[0].s,
                .biases = l[0].b,
                .y_out = firstRows(p.y[0], p.rows),
            })),
            .lm_head => launchOf(try rq.encodeQ6G64(p.ctx.dev, cache, enc, .{
                .x_in = x,
                .w_q = l[0].w,
                .scales = l[0].s,
                .biases = l[0].b,
                .y_out = firstRows(p.y[0], p.rows),
            })),
            .router => launchOf(try bf16.encodeRowExactBf16Gemv(p.ctx.dev, cache, enc, .{
                .x_in = x,
                .w_nk = l[0].w,
                .y_out = firstRows(p.y[0], p.rows),
            })),
        };
    }

    /// Returns the launch of the last layer; every layer of a shape has the same one.
    fn submitLayers(p: *Bench, comptime bf16: type, cache: *qs.PipelineCache, first: usize, end: usize, batch: usize) !Launch {
        var cmd = try p.ctx.beginCommandBuffer(false);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        var launch: Launch = undefined;
        for (0..batch) |_| {
            for (first..end) |li| {
                launch = try p.encodeLayer(bf16, cache, &enc, li);
                enc.memoryBarrierBuffers();
            }
        }
        enc.end();
        _ = try cmd.commitAndWait();
        return launch;
    }

    fn submitOld(p: *Bench, batch: usize) anyerror!void {
        _ = try p.submitLayers(old_bf16, &p.pc_old, 0, specOf(p.shape).layers, batch);
    }

    fn submitOldAgain(p: *Bench, batch: usize) anyerror!void {
        _ = try p.submitLayers(old_bf16, &p.pc_again, 0, specOf(p.shape).layers, batch);
    }

    fn submitNew(p: *Bench, batch: usize) anyerror!void {
        _ = try p.submitLayers(new_bf16, &p.pc_new, 0, specOf(p.shape).layers, batch);
    }

    fn differing(p: *Bench, want: []const []const u8) usize {
        var n: usize = 0;
        for (want, 0..) |w, i| {
            for (bytes(p.y[i]), w) |g, e| n += @intFromBool(g != e);
        }
        return n;
    }

    fn fillOutputs(p: *Bench, value: u8) void {
        for (specOf(p.shape).n, 0..) |_, i| @memset(bytes(p.y[i]), value);
    }
};

fn writeSources(dir: []const u8, side: []const u8, bundles: []const qs.KernelBundle) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    for (bundles) |bundle| {
        var buf: [1024]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "{s}/{s}/{s}.metal", .{ dir, side, bundle.fn_name_z });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bundle.msl_source.? });
    }
}

test "rows-sources: write the Metal sources of both checkouts" {
    const dir = std.mem.span(std.c.getenv("ROWS_SOURCES") orelse return error.NoFolderGiven);
    try writeSources(dir, "old", old_bf16.row_exact_qmv.allServedBundles());
    try writeSources(dir, "old", old_bf16.row_exact_bf16_gemv.allServedBundles());
    try writeSources(dir, "new", new_bf16.row_exact_qmv.allServedBundles());
    try writeSources(dir, "new", new_bf16.row_exact_bf16_gemv.allServedBundles());
}

test "rows-bits: the new kernels write the bytes of the base for 1 to 16 rows" {
    const a = std.testing.allocator;
    var checked: usize = 0;
    var bad: usize = 0;
    var cases: usize = 0;
    var same_launches: usize = 0;
    for (std.enums.values(Shape)) |shape| {
        const p = try a.create(Bench);
        defer a.destroy(p);
        try p.init(shape);
        defer p.deinit();
        const spec = specOf(shape);

        var rows: i32 = 1;
        while (rows <= MAX_ROWS) : (rows += 1) {
            p.rows = rows;
            try p.prepare(old_bf16, &p.pc_old);
            try p.prepare(new_bf16, &p.pc_new);
            cases += 1;
            for ([_]usize{ 0, spec.layers - 1 }) |li| {
                // Both arms start from the same bytes, so a write past the last row shows as well.
                p.fillOutputs(0xA5);
                const old_launch = try p.submitLayers(old_bf16, &p.pc_old, li, li + 1, 1);
                var want_buf: [MAX_PARTS][]u8 = undefined;
                var made: usize = 0;
                defer for (want_buf[0..made]) |w| a.free(w);
                for (spec.n, 0..) |_, i| {
                    want_buf[i] = try a.dupe(u8, bytes(p.y[i]));
                    made += 1;
                    checked += want_buf[i].len;
                }
                p.fillOutputs(0xA5);
                const new_launch = try p.submitLayers(new_bf16, &p.pc_new, li, li + 1, 1);
                if (rows <= 4) {
                    try std.testing.expectEqual(old_launch, new_launch);
                    same_launches += 1;
                }
                const wrong = p.differing(want_buf[0..made]);
                if (wrong > 0) std.debug.print("[ROWS-BITS] {t} m{d} layer {d}: {d} bytes differ\n", .{ shape, rows, li, wrong });
                bad += wrong;

                if (rows == MAX_ROWS or rows == 7) {
                    // A change in the last row must reach the output, or the comparison proves nothing.
                    const x = p.x.hostSlice(u16).?;
                    const at: usize = @intCast((rows - 1) * spec.k);
                    const keep = x[at];
                    x[at] = qs.f32ToBf16(64.0);
                    defer x[at] = keep;
                    _ = try p.submitLayers(new_bf16, &p.pc_new, li, li + 1, 1);
                    if (p.differing(want_buf[0..made]) == wrong) return error.ChangedInputNotSeen;
                }
            }
        }
    }
    std.debug.print("[ROWS-BITS] {d} launches of 1 to 4 rows are the same\n", .{same_launches});
    std.debug.print("[ROWS-BITS] {d} cases, {d} bytes checked, {d} differ\n", .{ cases, checked, bad });
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "rows-paired: time ROWS_CASE" {
    const wanted = std.mem.span(std.c.getenv("ROWS_CASE") orelse return error.NoCaseGiven);
    const split = std.mem.lastIndexOf(u8, wanted, " m") orelse return error.UnknownCase;
    const shape = std.meta.stringToEnum(Shape, wanted[0..split]) orelse return error.UnknownCase;
    const rows = try std.fmt.parseInt(i32, wanted[split + 2 ..], 10);
    if (rows < 1 or rows > MAX_ROWS) return error.UnknownCase;

    const a = std.testing.allocator;
    const p = try a.create(Bench);
    defer a.destroy(p);
    try p.init(shape);
    defer p.deinit();
    p.rows = rows;
    try p.prepare(old_bf16, &p.pc_old);
    try p.prepare(old_bf16, &p.pc_again);
    try p.prepare(new_bf16, &p.pc_new);
    try p.submitOld(1);
    try p.submitOldAgain(1);
    try p.submitNew(1);
    if (!mb.init()) return error.MicrobenchUnavailable;

    const cfg: mb.GateConfig = .{
        .rounds = 7,
        .min_cb_ns = if (std.c.getenv("ROWS_SHORT") != null) 500_000.0 else 8_000_000.0,
        .max_batch = 256,
        .max_noise_retries = 0,
    };
    var parity: [MAX_PARTS]mb.ParityBuffer = undefined;
    const parts = specOf(shape).n.len;
    for (parity[0..parts], p.y[0..parts]) |*b, y| b.* = .{ .name = "y", .bytes = bytes(firstRows(y, rows)) };

    var gate: mb.PairedGate = .{};
    _ = try gate.time(a, .control, "main against main", p, Bench.submitOld, Bench.submitOldAgain, &.{}, cfg);
    _ = try gate.time(a, .pair, wanted, p, Bench.submitOld, Bench.submitNew, parity[0..parts], cfg);
    try gate.finish(1, "row exact rows pairs");
    try mb.done();
}
