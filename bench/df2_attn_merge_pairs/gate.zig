// SPDX-License-Identifier: Apache-2.0
//! The DFlash2 attention merge, base checkout against this checkout.
//!   - `df2-merge-bits`: every split count from 1 to 45 with 1 to 8 rows, on split values that hold
//!     empty splits, signed zeros, NaN and infinities. 0 differing bytes.
//!   - `df2-merge-paired`: times the case in `DF2_MERGE_CASE` ("q<rows>_s<splits>") as the drafter
//!     launches it: attention part, barrier, merge, barrier, over layers with their own buffers. Both
//!     arms run the same attention part.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const old_df2 = @import("old_dflash2");
const new_df2 = @import("new_dflash2");

const HEADS = 16;
const KV_HEADS = 2;
const D = 128;
const CAP = 2048;
const MAX_Q = 8;
const MAX_SPLITS = 45;
const LAYERS = 10;

fn copyOf(comptime b: qs.KernelBundle, comptime tag: []const u8) qs.KernelBundle {
    return .{ .fn_name_z = b.fn_name_z, .msl_source = mb.copyMsl(b.msl_source.?, tag), .math_mode = b.math_mode };
}

const Arm = enum { old, copy, new };
const Psos = struct { part: qs.Pipeline, merge: qs.Pipeline };

const Layer = struct {
    q: qs.Tensor,
    kb: qs.Tensor,
    vb: qs.Tensor,
    k_ring: qs.Tensor,
    v_ring: qs.Tensor,
    part: qs.Tensor,
    ml: qs.Tensor,
    out: qs.Tensor,
};

fn fillBf16(r: std.Random, t: qs.Tensor) void {
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2 - 1) * 0.25);
}

fn bytes(t: qs.Tensor) []u8 {
    const ptr: [*]u8 = @ptrCast(t.hostPtr().?);
    return ptr[0..t.nbytes()];
}

const Bench = struct {
    ctx: qs.Context,
    arena: qs.Arena,
    caches: [3]qs.PipelineCache,
    psos: [3]Psos,
    layers: [LAYERS]Layer,
    meta: qs.Tensor,
    q_len: u32,
    splits: u32,

    fn init(b: *Bench, q_len: u32, ctx_len: u32) !void {
        const gpa = std.testing.allocator;
        b.ctx = try qs.Context.init(gpa);
        errdefer b.ctx.deinit();
        if (b.ctx.dev.vt.kind != .metal) return error.NeedsMetal;
        for (&b.caches) |*c| c.* = .init(gpa);
        errdefer for (&b.caches) |*c| c.deinit();
        b.arena = try b.ctx.createArena(128 * 1024 * 1024);
        errdefer b.arena.deinit();

        var prng = std.Random.DefaultPrng.init(0xDF2_0001);
        const r = prng.random();
        const a = &b.arena;
        const q: i32 = @intCast(q_len);
        const plan = try old_df2.planAttnSplits(ctx_len + q_len, 0);
        b.q_len = q_len;
        b.splits = plan.splits;
        b.meta = try a.allocTensor(&.{5}, .int32);
        @memcpy(b.meta.hostSlice(i32).?, &[5]i32{ 777, @intCast(ctx_len), CAP, @intCast(plan.kps), CAP });
        for (&b.layers) |*l| {
            l.* = .{
                .q = try a.allocTensor(&.{ HEADS, q, D }, .bfloat16),
                .kb = try a.allocTensor(&.{ KV_HEADS, q, D }, .bfloat16),
                .vb = try a.allocTensor(&.{ KV_HEADS, q, D }, .bfloat16),
                .k_ring = try a.allocTensor(&.{ KV_HEADS, CAP, D }, .bfloat16),
                .v_ring = try a.allocTensor(&.{ KV_HEADS, CAP, D }, .bfloat16),
                .part = try a.allocTensor(&.{ @intCast(plan.splits), q * HEADS, D }, .float32),
                .ml = try a.allocTensor(&.{ @intCast(plan.splits), q * HEADS, 2 }, .float32),
                .out = try a.allocTensor(&.{ q * HEADS, D }, .bfloat16),
            };
            for ([_]qs.Tensor{ l.q, l.kb, l.vb, l.k_ring, l.v_ring }) |t| fillBf16(r, t);
        }
    }

    fn deinit(b: *Bench) void {
        b.arena.deinit();
        for (&b.caches) |*c| c.deinit();
        b.ctx.deinit();
    }

    fn make(comptime arm: Arm) fn (*Bench) anyerror!void {
        const df2 = if (arm == .new) new_df2 else old_df2;
        const part = comptime if (arm == .old) df2.attn_part_bundle else copyOf(df2.attn_part_bundle, @tagName(arm));
        const merge = comptime if (arm == .copy) copyOf(df2.attn_merge_bundle, "copy") else df2.attn_merge_bundle;
        return struct {
            fn f(b: *Bench) anyerror!void {
                const i = @backingInt(arm);
                b.psos[i] = .{
                    .part = try b.caches[i].getOrCompileBundle(b.ctx.dev, part),
                    .merge = try b.caches[i].getOrCompileBundle(b.ctx.dev, merge),
                };
            }
        }.f;
    }

    fn encodeMerge(comptime arm: Arm, enc: *qs.Encoder, pso: qs.Pipeline, splits: u32, rows: u32, part: qs.Tensor, ml: qs.Tensor, out: qs.Tensor) !void {
        const df2 = if (arm == .new) new_df2 else old_df2;
        try df2.encodeAttnMergeWithPso(enc, pso, .{ .splits = splits, .rows = rows }, part, ml, out);
    }

    fn submit(comptime arm: Arm) fn (*Bench, usize) anyerror!void {
        const df2 = if (arm == .new) new_df2 else old_df2;
        return struct {
            fn f(b: *Bench, batch: usize) anyerror!void {
                const pso = b.psos[@backingInt(arm)];
                var cb = try b.ctx.beginCommandBuffer(true);
                var enc = try cb.beginComputeConcurrent();
                for (0..batch) |_| for (&b.layers) |*l| {
                    try df2.encodeAttnPartWithPso(&enc, pso.part, .{ .q_len = b.q_len, .cap = CAP, .splits = b.splits, .is_causal = true }, l.q, l.kb, l.vb, l.k_ring, l.v_ring, b.meta, l.part, l.ml);
                    enc.memoryBarrierBuffers();
                    try encodeMerge(arm, &enc, pso.merge, b.splits, b.q_len * HEADS, l.part, l.ml, l.out);
                    enc.memoryBarrierBuffers();
                };
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
    }
};

test "df2-merge-bits: the new merge writes the bytes of the base for 1 to 45 splits and 1 to 8 rows" {
    const a = std.testing.allocator;
    var b: Bench = undefined;
    try b.init(1, 1);
    defer b.deinit();
    try Bench.make(.old)(&b);
    try Bench.make(.new)(&b);

    const part = try b.arena.allocTensor(&.{ MAX_SPLITS, MAX_Q * HEADS, D }, .float32);
    const ml = try b.arena.allocTensor(&.{ MAX_SPLITS, MAX_Q * HEADS, 2 }, .float32);
    const out = try b.arena.allocTensor(&.{ MAX_Q * HEADS, D }, .bfloat16);
    var prng = std.Random.DefaultPrng.init(0xDF2_0002);
    const r = prng.random();
    const odd = [_]f32{ 0, -0.0, -1, 1e-40, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };

    var cases: usize = 0;
    var checked: usize = 0;
    var differ: usize = 0;
    var useful: usize = 0;
    for ([_]bool{ false, true }) |with_odd| {
        for (1..MAX_SPLITS + 1) |splits| for (1..MAX_Q + 1) |q| {
            const rows = q * HEADS;
            for (part.hostSlice(f32).?) |*v| v.* = (r.float(f32) - 0.5) * 4;
            for (0..splits * rows) |i| {
                const m = &ml.hostSlice(f32).?[i * 2];
                const s = &ml.hostSlice(f32).?[i * 2 + 1];
                m.* = r.float(f32) * 24 - 12;
                s.* = if (r.uintLessThan(u32, 4) == 0) 0 else r.float(f32) * 40;
                // One row in two keeps plain values, or nearly every row of many splits would be NaN.
                if (with_odd and i % rows % 2 == 1 and r.uintLessThan(u32, 16) == 0) {
                    (if (r.boolean()) m else s).* = odd[r.uintLessThan(usize, odd.len)];
                    if (r.boolean()) part.hostSlice(f32).?[i * D + 5] = std.math.nan(f32);
                }
            }
            var want: [MAX_Q * HEADS * D * 2]u8 = undefined;
            inline for (.{ Arm.old, Arm.new }) |arm| {
                @memset(bytes(out), 0xA5);
                var cb = try b.ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try Bench.encodeMerge(arm, &enc, b.psos[@backingInt(arm)].merge, @intCast(splits), @intCast(rows), part, ml, out);
                enc.end();
                _ = try cb.commitAndWait();
                if (arm == .old) @memcpy(&want, bytes(out));
            }
            for (want, bytes(out)) |w, g| differ += @intFromBool(w != g);
            for (out.hostSlice(u16).?[0 .. rows * D]) |v| useful += @intFromBool(v & 0x7F80 != 0x7F80 and v & 0x7FFF != 0);
            checked += rows * D * 2;
            cases += 1;

            // A change in the last split's last row must reach the output, or the comparison proves nothing.
            const last = splits * rows - 1;
            ml.hostSlice(f32).?[last * 2] = 20;
            ml.hostSlice(f32).?[last * 2 + 1] = 1;
            part.hostSlice(f32).?[last * D + D - 1] = 1000;
            var cb = try b.ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try Bench.encodeMerge(.new, &enc, b.psos[@backingInt(Arm.new)].merge, @intCast(splits), @intCast(rows), part, ml, out);
            enc.end();
            _ = try cb.commitAndWait();
            if (!with_odd and std.mem.eql(u8, &want, bytes(out))) return error.ChangedInputNotSeen;
        };
    }
    std.debug.print("[DF2-MERGE-BITS] {d} cases, {d} bytes checked, {d} values finite and not zero, {d} bytes differ\n", .{ cases, checked, useful, differ });
    try std.testing.expectEqual(0, differ);
    try std.testing.expect(useful > checked / 4);

    // Deterministic dead-split stale-data check (not left to chance): 43 splits, dead at 0, 2 (group) and 41 (tail).
    {
        const fixed_splits: usize = 43;
        const fixed_rows: usize = MAX_Q * HEADS;
        const dead_specs = [_]struct { sp: usize, s: f32, m_inf: f32, part_val: f32 }{
            .{ .sp = 0, .s = 0.0, .m_inf = std.math.inf(f32), .part_val = std.math.nan(f32) },
            .{ .sp = 2, .s = -1.0, .m_inf = -std.math.inf(f32), .part_val = std.math.inf(f32) },
            .{ .sp = 41, .s = 0.0, .m_inf = std.math.inf(f32), .part_val = -std.math.inf(f32) },
        };
        var fixed_differ: usize = 0;
        var fixed_useful: [2]usize = .{ 0, 0 };
        for ([_]bool{ false, true }, 0..) |odd_rows_nan_m, si| {
            const p_slice = part.hostSlice(f32).?;
            const ml_slice = ml.hostSlice(f32).?;
            for (0..fixed_splits * fixed_rows) |i| {
                ml_slice[i * 2] = r.float(f32) * 8 - 4;
                ml_slice[i * 2 + 1] = 1.0 + r.float(f32) * 10.0;
                for (0..D) |c| p_slice[i * D + c] = 0.5 + r.float(f32);
            }
            for (dead_specs) |ds| {
                for (0..fixed_rows) |row| {
                    const idx = ds.sp * fixed_rows + row;
                    ml_slice[idx * 2] = if (odd_rows_nan_m and (row & 1) == 1) std.math.nan(f32) else ds.m_inf;
                    ml_slice[idx * 2 + 1] = ds.s;
                    @memset(p_slice[idx * D .. (idx + 1) * D], ds.part_val);
                }
            }
            var want: [MAX_Q * HEADS * D * 2]u8 = undefined;
            inline for (.{ Arm.old, Arm.new }) |arm| {
                @memset(bytes(out), 0xA5);
                var cb = try b.ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try Bench.encodeMerge(arm, &enc, b.psos[@backingInt(arm)].merge, fixed_splits, fixed_rows, part, ml, out);
                enc.end();
                _ = try cb.commitAndWait();
                if (arm == .old) @memcpy(&want, bytes(out));
            }
            for (want, bytes(out)) |w, g| fixed_differ += @intFromBool(w != g);
            for (out.hostSlice(u16).?[0 .. fixed_rows * D]) |v| {
                fixed_useful[si] += @intFromBool(v & 0x7F80 != 0x7F80 and v & 0x7FFF != 0);
            }
        }
        std.debug.print(
            "[DF2-MERGE-DEAD-SPLITS] splits=43 dead=0,2,41 finite_useful={d}/{d} mixed_nan_useful={d}/{d} differ={d}\n",
            .{ fixed_useful[0], fixed_rows * D, fixed_useful[1], fixed_rows * D, fixed_differ },
        );
        try std.testing.expectEqual(@as(usize, 0), fixed_differ);
        try std.testing.expectEqual(fixed_rows * D, fixed_useful[0]);
        try std.testing.expectEqual((fixed_rows / 2) * D, fixed_useful[1]);
    }

    // The timed chain, too: attention part and merge of every arm on both timed shapes.
    for ([_][2]u32{ .{ CAP, 43 }, .{ 4 * 32 - MAX_Q, 4 } }) |shape| {
        var chain: Bench = undefined;
        try chain.init(MAX_Q, shape[0]);
        defer chain.deinit();
        try std.testing.expectEqual(shape[1], chain.splits);
        try Bench.make(.old)(&chain);
        try Bench.make(.copy)(&chain);
        try Bench.make(.new)(&chain);
        try Bench.submit(.old)(&chain, 1);
        const base = try a.dupe(u8, bytes(chain.layers[LAYERS - 1].out));
        defer a.free(base);
        inline for (.{ Arm.copy, Arm.new }) |arm| {
            @memset(bytes(chain.layers[LAYERS - 1].out), 0xA5);
            try Bench.submit(arm)(&chain, 1);
            try std.testing.expectEqualSlices(u8, base, bytes(chain.layers[LAYERS - 1].out));
        }
    }
}

test "df2-merge-paired: time DF2_MERGE_CASE" {
    const wanted = std.mem.span(std.c.getenv("DF2_MERGE_CASE") orelse return error.NoCaseGiven);
    const at = std.mem.indexOf(u8, wanted, "_s") orelse return error.UnknownCase;
    if (wanted[0] != 'q') return error.UnknownCase;
    const q_len = try std.fmt.parseInt(u32, wanted[1..at], 10);
    const splits = try std.fmt.parseInt(u32, wanted[at + 2 ..], 10);
    if (q_len < 1 or q_len > MAX_Q) return error.UnknownCase;
    // Up to 32 keys per split with a short context; a full window has 43 splits of 48.
    const ctx_len = if (splits == 43) CAP else splits * 32 - q_len;

    if (!mb.init()) return error.MicrobenchUnavailable;
    var b: Bench = undefined;
    try b.init(q_len, ctx_len);
    defer b.deinit();
    if (b.splits != splits) return error.UnknownCase;

    const cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = if (std.c.getenv("DF2_MERGE_SHORT") != null) 500_000.0 else 1_500_000.0,
        .max_batch = 256,
        .max_noise_retries = 0,
    };
    var control_buf: [64]u8 = undefined;
    const control = try std.fmt.bufPrint(&control_buf, "old vs copy ({s})", .{wanted});
    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "old", .make = Bench.make(.old) },
        .{ .name = "copy", .make = Bench.make(.copy) },
        .{ .name = "new", .make = Bench.make(.new) },
    });
    const out = [_]mb.ParityBuffer{.{ .name = "out", .bytes = bytes(b.layers[LAYERS - 1].out) }};
    _ = try gate.time(std.testing.allocator, .control, control, &b, Bench.submit(.old), Bench.submit(.copy), &out, cfg);
    _ = try gate.time(std.testing.allocator, .pair, wanted, &b, Bench.submit(.old), Bench.submit(.new), &out, cfg);
    try gate.finish(1, "dflash2 attention part and merge");
    try mb.done();
}
