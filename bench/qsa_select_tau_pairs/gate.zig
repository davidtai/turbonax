// SPDX-License-Identifier: Apache-2.0
//! Early-refutation paired gate for in-place single-pass slab-tau `QsaSelectPackedCore` (`f16_t512_k512_d11`)
//! against `turbonax_main` (3-pass `d11`), timing served `#417` core-floor tiled `ScoreI8 + SelectPacked`.
//!   - `qsa-select-tau-bits`: 0-ULP byte check across every timed `(nb, M, dist)` row, live pipeline
//!     occupancy check (`maxTotalThreadsPerThreadgroup`), survival-rate audit on `nb = 262,144`, and
//!     live input-mutation proof.
//!   - `qsa-select-tau-paired`: runs the suite named by `QSA_TAU_SUITE` with matched `old vs copy` control.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const old_qsa = @import("old_qsa");
const new_qsa = @import("new_qsa");

const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const TOPK: u32 = 512;
const RATIO: u32 = 4;
const MAX_M: u32 = 2048;
const MAX_NB: u32 = 262_144;
const SERVED_1M_SCORE_ELEMS: u64 = 128 * MAX_NB; // #417 M5 Ultra 1M context buffer (64 MiB F16)

const Dist = enum(usize) {
    real = 0, // synthetic sinks (0..63) + quiet middle + recency tail (last 1024 blocks)
    rand = 1, // uniform random
    rise = 2, // monotonically rising scores (100% survival on every slab)
    s1025 = 3, // 1,025 high-entropy survivors per 8,192-block slab (forces Merge B on every slab)
};

const CaseRow = struct {
    label: []const u8,
    m: u32,
    dist: Dist,
};

const SuiteSpec = struct {
    name: []const u8,
    nb: u32,
    ctl_m: u32,
    ctl_dist: Dist,
    rows: []const CaseRow,
};

const SUITES = [_]SuiteSpec{
    .{
        .name = "nb8193_m128",
        .nb = 8_193,
        .ctl_m = 128,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb8193_m128_real", .m = 128, .dist = .real },
            .{ .label = "nb8193_m128_rise", .m = 128, .dist = .rise },
            .{ .label = "nb8193_m128_s1025", .m = 128, .dist = .s1025 },
        },
    },
    .{
        .name = "nb16384_m16",
        .nb = 16_384,
        .ctl_m = 16,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb16384_m16_real", .m = 16, .dist = .real },
            .{ .label = "nb16384_m16_rise", .m = 16, .dist = .rise },
            .{ .label = "nb16384_m16_s1025", .m = 16, .dist = .s1025 },
        },
    },
    .{
        .name = "nb16384_m1024",
        .nb = 16_384,
        .ctl_m = 1024,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb16384_m1024_real", .m = 1024, .dist = .real },
            .{ .label = "nb16384_m1024_rand", .m = 1024, .dist = .rand },
            .{ .label = "nb16384_m1024_rise", .m = 1024, .dist = .rise },
            .{ .label = "nb16384_m1024_s1025", .m = 1024, .dist = .s1025 },
        },
    },
    .{
        .name = "nb32768_m512",
        .nb = 32_768,
        .ctl_m = 512,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb32768_m512_real", .m = 512, .dist = .real },
            .{ .label = "nb32768_m512_rise", .m = 512, .dist = .rise },
            .{ .label = "nb32768_m512_s1025", .m = 512, .dist = .s1025 },
        },
    },
    .{
        .name = "nb65536_m256",
        .nb = 65_536,
        .ctl_m = 256,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb65536_m256_real", .m = 256, .dist = .real },
            .{ .label = "nb65536_m256_rise", .m = 256, .dist = .rise },
            .{ .label = "nb65536_m256_s1025", .m = 256, .dist = .s1025 },
        },
    },
    .{
        .name = "nb131072_m256",
        .nb = 131_072,
        .ctl_m = 256,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb131072_m256_real", .m = 256, .dist = .real },
            .{ .label = "nb131072_m256_rand", .m = 256, .dist = .rand },
            .{ .label = "nb131072_m256_rise", .m = 256, .dist = .rise },
            .{ .label = "nb131072_m256_s1025", .m = 256, .dist = .s1025 },
            .{ .label = "nb131072_m128_real", .m = 128, .dist = .real },
        },
    },
    .{
        .name = "nb262144_m16",
        .nb = 262_144,
        .ctl_m = 16,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb262144_m16_real", .m = 16, .dist = .real },
            .{ .label = "nb262144_m16_rise", .m = 16, .dist = .rise },
        },
    },
    .{
        .name = "nb262144_m128",
        .nb = 262_144,
        .ctl_m = 128,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb262144_m128_real", .m = 128, .dist = .real },
            .{ .label = "nb262144_m128_rand", .m = 128, .dist = .rand },
            .{ .label = "nb262144_m128_rise", .m = 128, .dist = .rise },
            .{ .label = "nb262144_m128_s1025", .m = 128, .dist = .s1025 },
            .{ .label = "nb262144_m64_real", .m = 64, .dist = .real },
        },
    },
    .{
        .name = "nb262144_m1024",
        .nb = 262_144,
        .ctl_m = 1024,
        .ctl_dist = .real,
        .rows = &.{
            .{ .label = "nb262144_m1024_real", .m = 1024, .dist = .real },
            .{ .label = "nb262144_m2048_real", .m = 2048, .dist = .real },
            .{ .label = "nb262144_m1024_rise", .m = 1024, .dist = .rise },
        },
    },
};

fn copyOf(comptime b: qs.KernelBundle, comptime tag: []const u8) qs.KernelBundle {
    return .{ .fn_name_z = b.fn_name_z, .msl_source = mb.copyMsl(b.msl_source.?, tag), .math_mode = b.math_mode };
}

fn served1mCoreFloorTileRows(m: u32, nb: u32) u32 {
    if (m <= 1 or nb == 0) return @max(m, 1);
    if (@as(u64, m) * @as(u64, nb) <= SERVED_1M_SCORE_ELEMS) return m;
    const raw: u64 = SERVED_1M_SCORE_ELEMS / @as(u64, nb);
    const aligned: u64 = (raw / 64) * 64;
    return @intCast(@max(aligned, @min(@as(u64, m), 64)));
}

fn viewSlice(base: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    const adv = try base.advanceBytes(byte_delta);
    var t = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), shape, dtype);
    t.owner = base.owner;
    return t;
}

fn bytesOf(t: qs.Tensor, nbytes: usize) []u8 {
    const ptr: [*]u8 = @ptrCast(t.hostPtr().?);
    return ptr[0..nbytes];
}

const Arm = enum { old, copy, new };
const Psos = struct {
    score: qs.Pipeline = undefined,
    select: qs.Pipeline = undefined,
};

fn encodeScoreI8Pso(
    comptime qsa: type,
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    pool_q: qs.Tensor,
    pool_s: qs.Tensor,
    out: qs.Tensor,
    q_row_off: u32,
    causal_off: i32,
) !void {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(qsa.score_select.ScoreI8Arg) = .init(.{
        .q_q = q_q.facts(),
        .q_s = q_s.facts(),
        .pool_q = pool_q.facts(),
        .pool_s = pool_s.facts(),
        .out = out.facts(),
    });
    const v = try qs.op_contract.validate(&qsa.score_select.SCORE_I8_CONTRACT, .metal, &facts, .{
        .q_row_off = q_row_off,
        .nsh_override = 0,
        .causal_off = causal_off,
        .causal_ratio = RATIO,
    });
    const root = qsa.graphs.graph_qsa_score_i8_nax_nsg4_f16.single;
    const p: qsa.graphs.ScoreI8Params = .{
        .q_tot_rows = v.dims.q_tot_rows,
        .q_row_off = q_row_off,
        .nb = v.dims.nb,
        .rows = v.dims.rows,
        .nsh = v.dims.nsh,
        .causal_off = causal_off,
        .causal_ratio = RATIO,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q_q, comptime qsa.prep.bufSlot(root, "q_q"));
    try enc.setTensorReadOnly(q_s, comptime qsa.prep.bufSlot(root, "q_s"));
    try enc.setTensorReadOnly(pool_q, comptime qsa.prep.bufSlot(root, "pool_q"));
    try enc.setTensorReadOnly(pool_s, comptime qsa.prep.bufSlot(root, "pool_s"));
    try enc.setTensor(out, comptime qsa.prep.bufSlot(root, "out"));
    try enc.setValue(qsa.graphs.ScoreI8Params, &p, comptime qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(
        v.ticket(),
        .{ v.dims.nsh, v.dims.ngrp, 1 },
        .{ 128, 1, 1 },
    );
}

fn encodeSelectPackedPso(
    comptime qsa: type,
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    scores: qs.Tensor,
    ids: qs.Tensor,
    q_offset: i32,
) !void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const policy = qsa.SelectPackedPolicy.f16_t512_k512_d11;
    const facts: qs.op_contract.Facts(qsa.score_select.SelectPackedArg) = .init(.{
        .scores = scores.facts(),
        .ids = ids.facts(),
    });
    const v = try qs.op_contract.validate(&qsa.score_select.SELECT_PACKED_CONTRACT, .metal, &facts, .{
        .policy = policy,
        .ratio = RATIO,
        .q_offset = q_offset,
    });
    const root = qsa.graphs.graph_qsa_select_packed_f16_t512_k512_d11.single;
    const p: qsa.graphs.SelectPackedParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = q_offset,
        .ratio = RATIO,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(scores, comptime qsa.prep.bufSlot(root, "scores"));
    try enc.setTensor(ids, comptime qsa.prep.bufSlot(root, "ids"));
    try enc.setValue(qsa.graphs.SelectPackedParams, &p, comptime qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ policy.tgs(), 1, 1 });
}

const InputSet = struct {
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    pool_q: qs.Tensor,
    pool_s: qs.Tensor,
};

const Bench = struct {
    ctx: qs.Context,
    arena: qs.Arena,
    caches: [3]qs.PipelineCache,
    psos: [3]Psos,
    inputs: [4]InputSet,
    scores_buf: qs.Tensor,
    ids_out: qs.Tensor,
    cur_m: u32,
    cur_nb: u32,
    cur_kv_pos: u32,
    cur_dist: Dist,

    fn fillInputs(b: *Bench, nb_max: u32) void {
        var prng = std.Random.DefaultPrng.init(0x515A_7A01);
        const r = prng.random();

        // 0: real (sinks 0..63 + quiet middle + recency tail last 1024 blocks)
        {
            const inp = b.inputs[@backingInt(Dist.real)];
            for (inp.q_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
            for (inp.q_s.hostSlice(f32).?) |*v| v.* = 0.005 + r.float(f32) * 0.01;
            for (inp.pool_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
            const ps = inp.pool_s.hostSlice(f32).?;
            for (ps, 0..) |*v, idx| {
                const base_s: f32 = if (idx < 64) 0.040 else if (idx + 1024 >= nb_max) 0.032 else 0.006;
                v.* = base_s + r.float(f32) * 0.004;
            }
        }
        // 1: rand (uniform random)
        {
            const inp = b.inputs[@backingInt(Dist.rand)];
            for (inp.q_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
            for (inp.q_s.hostSlice(f32).?) |*v| v.* = 0.004 + r.float(f32) * 0.016;
            for (inp.pool_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
            for (inp.pool_s.hostSlice(f32).?) |*v| v.* = 0.004 + r.float(f32) * 0.016;
        }
        // 2: rise (monotonically rising FP16 scores -> ~100% survival on every slab)
        {
            const inp = b.inputs[@backingInt(Dist.rise)];
            @memset(inp.q_q.hostSlice(i8).?, 64);
            @memset(inp.q_s.hostSlice(f32).?, 0.002);
            @memset(inp.pool_q.hostSlice(i8).?, 64);
            const ps = inp.pool_s.hostSlice(f32).?;
            for (ps, 0..) |*v, idx| {
                const frac: f32 = @as(f32, @floatFromInt(idx)) / @as(f32, @floatFromInt(@max(nb_max, 1)));
                v.* = 0.0002 + 0.015 * frac;
            }
        }
        // 3: s1025 (1,025 high-entropy survivors per 8,192-block slab -> Merge B on every slab)
        {
            const inp = b.inputs[@backingInt(Dist.s1025)];
            @memset(inp.q_q.hostSlice(i8).?, 64);
            @memset(inp.q_s.hostSlice(f32).?, 0.002);
            for (inp.pool_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, 32, 96);
            const ps = inp.pool_s.hostSlice(f32).?;
            for (ps, 0..) |*v, idx| {
                const slab: u32 = @intCast(idx / 8192);
                const loc: u32 = @intCast(idx % 8192);
                if (loc < 1025) {
                    v.* = 0.0004 * @as(f32, @floatFromInt(slab + 1)) + r.float(f32) * 0.0001;
                } else {
                    v.* = 0.00005;
                }
            }
        }
    }

    fn init(b: *Bench, nb_max: u32) !void {
        const gpa = std.testing.allocator;
        b.ctx = try qs.Context.init(gpa);
        errdefer b.ctx.deinit();
        if (b.ctx.dev.vt.kind != .metal or !b.ctx.dev.info.supportsNax()) return error.NeedsMetalNax;
        for (&b.caches) |*c| c.* = .init(gpa);
        errdefer for (&b.caches) |*c| c.deinit();
        b.arena = try b.ctx.createArena(256 * 1024 * 1024);
        errdefer b.arena.deinit();

        const a = &b.arena;
        for (&b.inputs) |*inp| {
            inp.* = .{
                .q_q = try a.allocTensor(&.{ 1, IDX_HEADS, MAX_M, IDX_DIM }, .int8),
                .q_s = try a.allocTensor(&.{IDX_HEADS * MAX_M}, .float32),
                .pool_q = try a.allocTensor(&.{ 1, @intCast(nb_max), IDX_DIM }, .int8),
                .pool_s = try a.allocTensor(&.{@intCast(nb_max)}, .float32),
            };
        }
        b.scores_buf = try a.allocTensor(&.{ 1, 128, MAX_NB }, .float16);
        b.ids_out = try a.allocTensor(&.{ 1, MAX_M, TOPK }, .int32);
        b.cur_m = MAX_M;
        b.cur_nb = nb_max;
        b.cur_kv_pos = nb_max * RATIO - MAX_M;
        b.cur_dist = .real;
        b.fillInputs(nb_max);
    }

    fn deinit(b: *Bench) void {
        b.arena.deinit();
        for (&b.caches) |*c| c.deinit();
        b.ctx.deinit();
    }

    fn setCase(b: *Bench, m: u32, nb: u32, dist: Dist) void {
        b.cur_m = m;
        b.cur_nb = nb;
        b.cur_kv_pos = nb * RATIO - m;
        b.cur_dist = dist;
    }

    fn make(comptime arm: Arm) fn (*Bench) anyerror!void {
        const score_b = comptime switch (arm) {
            .old => old_qsa.score_select.SCORE_I8_BUNDLE,
            .copy => copyOf(old_qsa.score_select.SCORE_I8_BUNDLE, "copy"),
            .new => copyOf(new_qsa.score_select.SCORE_I8_BUNDLE, "new"),
        };
        const sel_b = comptime switch (arm) {
            .old => old_qsa.SelectPackedPolicy.f16_t512_k512_d11.bundle(),
            .copy => copyOf(old_qsa.SelectPackedPolicy.f16_t512_k512_d11.bundle(), "copy"),
            .new => copyOf(new_qsa.SelectPackedPolicy.f16_t512_k512_d11.bundle(), "new"),
        };
        return struct {
            fn f(b: *Bench) !void {
                const i = @backingInt(arm);
                b.psos[i].score = try b.caches[i].getOrCompileBundle(b.ctx.dev, score_b);
                b.psos[i].select = try b.caches[i].getOrCompileBundle(b.ctx.dev, sel_b);
            }
        }.f;
    }

    fn encodeOne(comptime arm: Arm, b: *Bench, enc: *qs.Encoder) !void {
        const qsa = if (arm == .new) new_qsa else old_qsa;
        const pso = b.psos[@backingInt(arm)];
        const inp = b.inputs[@backingInt(b.cur_dist)];
        const m = b.cur_m;
        const nb = b.cur_nb;
        const pool_q_v = try viewSlice(inp.pool_q, 0, &.{ 1, @intCast(nb), IDX_DIM }, .int8);
        const pool_s_v = try viewSlice(inp.pool_s, 0, &.{@intCast(nb)}, .float32);
        const tile_rows = served1mCoreFloorTileRows(m, nb);

        var r0: u32 = 0;
        while (r0 < m) {
            const sub_m: u32 = @min(tile_rows, m - r0);
            const sc_v = try viewSlice(b.scores_buf, 0, &.{ 1, @intCast(sub_m), @intCast(nb) }, .float16);
            const ids_v = try viewSlice(b.ids_out, @as(usize, r0) * TOPK * @sizeOf(i32), &.{ 1, @intCast(sub_m), TOPK }, .int32);
            const c_off: i32 = @as(i32, @intCast(b.cur_kv_pos)) + @as(i32, @intCast(r0));
            try encodeScoreI8Pso(qsa, b.ctx.dev, pso.score, enc, inp.q_q, inp.q_s, pool_q_v, pool_s_v, sc_v, r0, c_off);
            enc.memoryBarrierBuffers();
            try encodeSelectPackedPso(qsa, b.ctx.dev, pso.select, enc, sc_v, ids_v, c_off);
            enc.memoryBarrierBuffers();
            r0 += sub_m;
        }
    }

    fn submit(comptime arm: Arm) fn (*Bench, usize) anyerror!void {
        return struct {
            fn f(b: *Bench, reps: usize) !void {
                var cb = try b.ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..reps) |_| try encodeOne(arm, b, &enc);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
    }
};

fn cpuOrdF16(bits: u16) u16 {
    if ((bits & 0x7fff) > 0x7c00) return 0xffff;
    if ((bits & 0x7fff) == 0) return 0x8000;
    return if ((bits & 0x8000) != 0) ~bits else (bits | 0x8000);
}

fn measureSlabSurvivalPct(row_f16: []const u16, vb: usize) f64 {
    if (vb <= 8192) return 0.0;
    var counts: [65536]u32 = @splat(0);
    for (row_f16[0..8192]) |h| counts[cpuOrdF16(h)] += 1;
    var rem: u32 = TOPK;
    var tau: u16 = 0;
    var o: usize = 65536;
    while (o > 0) {
        o -= 1;
        if (counts[o] >= rem) {
            tau = @intCast(o);
            break;
        }
        rem -= counts[o];
    }
    var surv: usize = 0;
    var base: usize = 8192;
    while (base < vb) : (base += 8192) {
        const end = @min(base + 8192, vb);
        for (row_f16[base..end]) |h| {
            const u = cpuOrdF16(h);
            if (u > tau) {
                surv += 1;
                counts[u] += 1;
            }
        }
        // Refresh exact running 512th-best tau after slab
        rem = TOPK;
        o = 65536;
        while (o > 0) {
            o -= 1;
            if (counts[o] >= rem) {
                tau = @intCast(o);
                break;
            }
            rem -= counts[o];
        }
    }
    return 100.0 * @as(f64, @floatFromInt(surv)) / @as(f64, @floatFromInt(vb - 8192));
}

test "qsa-select-tau-bits: 0-ULP byte check across all timed shapes & distributions + occupancy & survival audit" {
    const a = std.testing.allocator;
    var b: Bench = undefined;
    try b.init(MAX_NB);
    defer b.deinit();
    try Bench.make(.old)(&b);
    try Bench.make(.copy)(&b);
    try Bench.make(.new)(&b);

    const old_pso = b.psos[@backingInt(Arm.old)].select;
    const new_pso = b.psos[@backingInt(Arm.new)].select;
    std.debug.print(
        "[QSA-TAU-OCC] old_d11=(max_tg={d}, smem={?d}) new_slab_tau=(max_tg={d}, smem={?d})\n",
        .{ old_pso.max_tg_threads, old_pso.static_tg_memory_bytes, new_pso.max_tg_threads, new_pso.static_tg_memory_bytes },
    );
    try std.testing.expect(new_pso.max_tg_threads >= 512);

    var cases: usize = 0;
    var checked_bytes: usize = 0;
    var valid_ids: usize = 0;
    var differ: usize = 0;

    for (SUITES) |suite| {
        for (suite.rows) |row| {
            b.setCase(row.m, suite.nb, row.dist);
            const nbytes = @as(usize, row.m) * TOPK * @sizeOf(i32);
            @memset(bytesOf(b.ids_out, nbytes), 0xA5);
            try Bench.submit(.old)(&b, 1);
            const want = try a.dupe(u8, bytesOf(b.ids_out, nbytes));
            defer a.free(want);

            inline for ([_]Arm{ .copy, .new }) |arm| {
                @memset(bytesOf(b.ids_out, nbytes), 0x5A);
                try Bench.submit(arm)(&b, 1);
                const got = bytesOf(b.ids_out, nbytes);
                for (want, got) |w, g| differ += @intFromBool(w != g);
            }
            const out_i32 = b.ids_out.hostSlice(i32).?[0 .. @as(usize, row.m) * TOPK];
            for (out_i32) |id| {
                valid_ids += @intFromBool(id >= 0 and id < @as(i32, @intCast(suite.nb)));
            }
            if (suite.nb == MAX_NB and row.m == 128) {
                const row0 = b.scores_buf.hostSlice(u16).?[0..MAX_NB];
                const pct = measureSlabSurvivalPct(row0, MAX_NB - 32);
                std.debug.print("[QSA-TAU-SURV] nb={d} dist={s} slab_survival={d:.2}%\n", .{ suite.nb, @tagName(row.dist), pct });
            }
            checked_bytes += nbytes;
            cases += 1;
        }
    }

    // Live input-mutation check: boost block 262,140 on nb=262,144 m=128 real so output must change.
    {
        b.setCase(128, MAX_NB, .real);
        const nbytes = 128 * TOPK * @sizeOf(i32);
        try Bench.submit(.new)(&b, 1);
        const before = try a.dupe(u8, bytesOf(b.ids_out, nbytes));
        defer a.free(before);

        const inp = b.inputs[@backingInt(Dist.real)];
        const ps = inp.pool_s.hostSlice(f32).?;
        const saved = ps[262_100];
        ps[262_100] = 500.0;
        defer ps[262_100] = saved;

        try Bench.submit(.new)(&b, 1);
        if (std.mem.eql(u8, before, bytesOf(b.ids_out, nbytes))) return error.ChangedInputNotSeen;
    }

    std.debug.print(
        "[QSA-TAU-BITS] {d} cases, {d} bytes checked, {d} valid ids, {d} bytes differ\n",
        .{ cases, checked_bytes, valid_ids, differ },
    );
    try std.testing.expectEqual(@as(usize, 0), differ);
    try std.testing.expectEqual(checked_bytes / @sizeOf(i32), valid_ids);
}

test "qsa-select-tau-paired: time QSA_TAU_SUITE" {
    const suite_name = std.mem.span(std.c.getenv("QSA_TAU_SUITE") orelse return error.NoSuiteGiven);
    var found: ?SuiteSpec = null;
    for (SUITES) |s| {
        if (std.mem.eql(u8, s.name, suite_name)) {
            found = s;
            break;
        }
    }
    const suite = found orelse return error.UnknownSuite;

    if (!mb.init()) return error.MicrobenchUnavailable;
    var b: Bench = undefined;
    try b.init(suite.nb);
    defer b.deinit();

    const cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = if (std.c.getenv("QSA_TAU_SHORT") != null) 250_000.0 else 1_000_000.0,
        .max_batch = 64,
        .max_noise_retries = 0,
    };

    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "old", .make = Bench.make(.old) },
        .{ .name = "copy", .make = Bench.make(.copy) },
        .{ .name = "new", .make = Bench.make(.new) },
    });

    var ctl_buf: [64]u8 = undefined;
    const ctl_label = try std.fmt.bufPrint(&ctl_buf, "old vs copy ({s})", .{suite.name});
    b.setCase(suite.ctl_m, suite.nb, suite.ctl_dist);
    const ctl_out = [_]mb.ParityBuffer{.{ .name = "ids", .bytes = bytesOf(b.ids_out, @as(usize, suite.ctl_m) * TOPK * @sizeOf(i32)) }};
    _ = try gate.time(std.testing.allocator, .control, ctl_label, &b, Bench.submit(.old), Bench.submit(.copy), &ctl_out, cfg);

    for (suite.rows) |row| {
        b.setCase(row.m, suite.nb, row.dist);
        const out_p = [_]mb.ParityBuffer{.{ .name = "ids", .bytes = bytesOf(b.ids_out, @as(usize, row.m) * TOPK * @sizeOf(i32)) }};
        _ = try gate.time(std.testing.allocator, .pair, row.label, &b, Bench.submit(.old), Bench.submit(.new), &out_p, cfg);
    }

    try gate.finish(@intCast(suite.rows.len), "qsa prefill score+select slab-tau vs 3-pass d11");
    try mb.done();
}
