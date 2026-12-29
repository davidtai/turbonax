// SPDX-License-Identifier: Apache-2.0
//! `DenseInt8FoldCore` with F32 output (DeepSeek's LM head and draft head, K 5120 and 7168) against v1's
//! `gemm.metal` MODE 2: 0 ULP, a host fold, GPU mutants, and the paired speed gate.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const mb = @import("microbench_core");
const dense = @import("turbonax_dense_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const fold = dense.dense_fold;
const tune = dense.rf_rules.tune;
const v1_gemm_src = @embedFile("ref/v1/kernels/gemm.metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

const Inputs = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,

    fn alloc(arena: *qs.Arena, m: u32, n: u32, k: u32) !Inputs {
        return .{
            .x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8),
            .w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8),
            .xs = try arena.allocTensor(&.{ @intCast(k / 256), @intCast(m) }, .float32),
            .ws = try arena.allocTensor(&.{ @intCast(k / 256), @intCast(n) }, .float32),
        };
    }

    fn fill(self: Inputs, kind: Fill, seed: u64) void {
        if (kind == .all_neg128) {
            @memset(self.x.hostSlice(i8).?, -128);
            @memset(self.w.hostSlice(i8).?, -128);
        } else {
            fillI8(self.x, seed);
            fillI8(self.w, seed + 1);
        }
        fillScales(self.xs, seed + 2, kind == .edge_scales);
        fillScales(self.ws, seed + 3, kind == .edge_scales);
    }

    fn array(self: Inputs) [4]qs.Tensor {
        return .{ self.x, self.w, self.xs, self.ws };
    }

    fn spec(self: Inputs, y: qs.Tensor, schedule: fold.DenseFoldSchedule) fold.DenseFoldSpec {
        return .{ .x = self.x, .w = self.w, .xs = self.xs, .ws = self.ws, .y = y, .schedule = schedule };
    }
};

const Fill = enum { random, all_neg128, edge_scales };

fn fillI8(t: qs.Tensor, seed: u64) void {
    for (t.hostSlice(i8).?, 0..) |*slot, i| slot.* = @bitCast(@as(u8, @truncate(harness.splitmix64(seed +% i) >> 56)));
}

fn fillScales(t: qs.Tensor, seed: u64, edge: bool) void {
    const specials = [_]f32{ -0.0, 1e-30, 1e8, -0.25, std.math.inf(f32) };
    for (t.hostSlice(f32).?, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% i);
        slot.* = if (edge and r >> 60 == 0)
            specials[@intCast((r >> 32) % specials.len)]
        else
            0.002 + @as(f32, @floatFromInt(r & 0xFFFF)) / 65535.0 * 0.02;
    }
}

const V1Fold = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,
    grid: [3]u32,
    tg: [3]u32,

    fn compile(allocator: std.mem.Allocator, ctx: *qs.Context, cfg: tune.Config, m: u32, n: u32, k: u32, tag: []const u8, ins: []const qs.Tensor, outs: []const qs.Tensor) !V1Fold {
        const src = try std.fmt.allocPrint(
            allocator,
            "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define FB 256\n#define WROW 0\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D 0\n#define SPLIT 1\n#define MODE2_PIPE 0\n#define NO_DEAD_TG 0\n{s}",
            .{ cfg.bm, cfg.bn, cfg.nsg, cfg.swz, v1_gemm_src },
        );
        defer allocator.free(src);
        var name_buf: [96]u8 = undefined;
        const desc: qmlx.custom_kernel.KernelDesc = .{
            .name = try std.fmt.bufPrint(&name_buf, "v1_fold_f32_{d}x{d}_{s}", .{ cfg.bm, cfg.bn, tag }),
            .input_names = &.{ "x", "w", "xs", "ws" },
            .output_names = &.{"y"},
            .source = src,
            .header = v1_mpp_header,
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(n) } },
            .{ .name = "K", .value = .{ .int = @intCast(k) } },
            .{ .name = "T", .value = .{ .dtype = .float32 } },
        };
        var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
        errdefer gen.deinit(allocator);
        const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
        const tgs = if (cfg.bm == 128)
            fold.foldGridTgs(128, 64, 3, false, m, n)
        else
            fold.foldGridTgs(64, 128, 0, false, m, n);
        return .{ .gen = gen, .pso = pso, .grid = .{ tgs * fold.TG_THREADS, 1, 1 }, .tg = .{ fold.TG_THREADS, 1, 1 } };
    }

    fn deinit(self: *V1Fold, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }

    fn encode(self: *const V1Fold, ctx: *qs.Context, enc: *qs.Encoder, ins: []const qs.Tensor, outs: []const qs.Tensor) !void {
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, self.pso, self.gen.shape_infos, ins, outs, self.grid, self.tg, null);
    }
};

/// The config v1 takes on this machine, checked against the tiles the four graphs have.
fn v1Config(ctx: *qs.Context, m: u32, n: u32, k: u32) !tune.Config {
    const cfg = tune.pick(&tune.block_rows, tune.machineKey(ctx.dev.info.archName()), .int8, @intCast(m), @intCast(n), @intCast(k));
    try std.testing.expect(cfg.mode == 2 and cfg.nsg == 8 and !cfg.two and cfg.split == 1);
    return cfg;
}

fn graphName(bm: c_int, k: u32) []const u8 {
    if (bm == 128) return if (k == 5120) "dense_i8_fold_128x64_sg8_s3_k5120_f32" else "dense_i8_fold_128x64_sg8_s3_k7168_f32";
    return if (k == 5120) "dense_i8_fold_64x128_sg8_s0_k5120_f32" else "dense_i8_fold_64x128_sg8_s0_k7168_f32";
}

fn expectHostFold(in: Inputs, y: qs.Tensor, m: u32, n: u32, k: u32) !void {
    const x = in.x.hostSlice(i8).?;
    const w = in.w.hostSlice(i8).?;
    const xs = in.xs.hostSlice(f32).?;
    const ws = in.ws.hostSlice(f32).?;
    const got = y.hostSlice(f32).?;
    for (0..m) |mi| for (0..n) |ni| {
        var acc: f32 = 0;
        for (0..k / 256) |g| {
            var sum: i32 = 0;
            for (x[mi * k + g * 256 ..][0..256], w[ni * k + g * 256 ..][0..256]) |a, b| sum += @as(i32, a) * b;
            acc = @mulAdd(f32, @floatFromInt(sum), xs[g * m + mi] * ws[g * n + ni], acc);
        }
        try std.testing.expectEqual(@as(u32, @bitCast(acc)), @as(u32, @bitCast(got[mi * n + ni])));
    };
}

const Case = struct {
    m: u32,
    n: u32,
    k: u32,
    fill: Fill = .random,
    /// Null: the tile v1 picks for the shape, which `.auto` must pick too.
    bm: ?c_int = null,
    host: bool = false,
};

fn runParityCase(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, c: Case, seed: u64) !void {
    try arena.reset();
    const in = try Inputs.alloc(arena, c.m, c.n, c.k);
    in.fill(c.fill, seed);
    const shape = [_]i32{ @intCast(c.m), @intCast(c.n) };
    const y1 = try harness.allocGuardedTensor(arena, &shape, .float32, false);
    const y2 = try harness.allocGuardedTensor(arena, &shape, .float32, true);

    var cfg = try v1Config(ctx, c.m, c.n, c.k);
    var schedule: fold.DenseFoldSchedule = .auto;
    if (c.bm) |bm| {
        cfg.bm = bm;
        cfg.bn = if (bm == 128) 64 else 128;
        cfg.swz = if (bm == 128) 3 else 0;
        schedule = if (bm == 128) .m2_128x64_sg8_s3 else .m2_64x128_sg8_s0;
    }
    const ins = in.array();
    const outs = [_]qs.Tensor{y1.view};
    var v1 = try V1Fold.compile(allocator, ctx, cfg, c.m, c.n, c.k, "parity", &ins, &outs);
    defer v1.deinit(allocator);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try v1.encode(ctx, &enc, &ins, &outs);
    const res = try fold.encodeDenseFold(ctx.dev, &ctx.pipelines, &enc, in.spec(y2.view, schedule));
    enc.end();
    _ = try cb.commitAndWait();

    var label_buf: [96]u8 = undefined;
    const label = try std.fmt.bufPrint(&label_buf, "fold_f32 {d}x{d}x{d} {t} bm{d}", .{ c.m, c.n, c.k, c.fill, cfg.bm });
    try std.testing.expectEqualStrings(graphName(cfg.bm, c.k), res.graph_name);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y1, y2, label));
    if (c.host) try expectHostFold(in, y2.view, c.m, c.n, c.k);
}

const MutCtx = struct { in: Inputs, y: qs.Tensor, m: u32, n: u32, k: u32 };

fn dispatchMutant(ctx: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
    const root = dense.graphs.graph_dense_i8_fold_64x128_sg8_s0_k5120_f32.single;
    const facts: qs.op_contract.Facts(fold.DenseFoldArg) = .init(.{
        .x = u.in.x.facts(),
        .w = u.in.w.facts(),
        .xs = u.in.xs.facts(),
        .ws = u.in.ws.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&fold.DENSE_FOLD_CONTRACT, .metal, &facts, {});
    const p: dense.graphs.DenseFoldParams = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = u.k };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.in.x, comptime dense.common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(u.in.w, comptime dense.common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(u.in.xs, comptime dense.common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(u.in.ws, comptime dense.common.bufSlot(root, "ws"));
    try enc.setTensor(u.y, comptime dense.common.bufSlot(root, "y"));
    try enc.setValue(dense.graphs.DenseFoldParams, &p, comptime dense.common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ fold.foldGridTgs(64, 128, 0, false, u.m, u.n), 1, 1 }, .{ fold.TG_THREADS, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn runMutants(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const m: u32 = 73;
    const n: u32 = 200;
    const k: u32 = 5120;
    try arena.reset();
    const in = try Inputs.alloc(arena, m, n, k);
    in.fill(.random, 0x7100);
    const y1 = try harness.allocGuardedTensor(arena, &.{ m, n }, .float32, false);
    const y2 = try harness.allocGuardedTensor(arena, &.{ m, n }, .float32, true);
    const ins = in.array();
    const outs = [_]qs.Tensor{y1.view};
    var v1 = try V1Fold.compile(allocator, ctx, try v1Config(ctx, m, n, k), m, n, k, "mutants", &ins, &outs);
    defer v1.deinit(allocator);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try v1.encode(ctx, &enc, &ins, &outs);
    enc.end();
    _ = try cb.commitAndWait();

    const killed = [_]harness.OutputKillReq{.{ .output_idx = 0, .min_kills = 1 }};
    const muts = [_]harness.MutantExpectation{
        .{ .patch = .{
            .name = "fold_f32_xs_first_chunk_only",
            .site_class = .indexing,
            .needle = "b.qs__op_xs[size_t(g0 + bi) * size_t(m_rows) + size_t(m < m_rows",
            .replacement = "b.qs__op_xs[size_t(bi) * size_t(m_rows) + size_t(m < m_rows",
        }, .killed_outputs = &killed },
        .{ .patch = .{
            .name = "fold_f32_ws_first_chunk_only",
            .site_class = .sign_or_scale,
            .needle = "b.qs__op_ws[size_t(g0 + bi) * size_t(n_cols) + size_t(n < n_cols",
            .replacement = "b.qs__op_ws[size_t(bi) * size_t(n_cols) + size_t(n < n_cols",
        }, .killed_outputs = &killed },
        .{ .patch = .{
            .name = "fold_f32_last_chunk_dropped",
            .site_class = .reduction,
            .needle = "for (int g0 = 0; g0 < Loader::kNb; g0 += Loader::kSgB) {",
            .replacement = "for (int g0 = 0; g0 + Loader::kSgB <= Loader::kNb; g0 += Loader::kSgB) {",
        }, .killed_outputs = &killed },
    };
    try harness.runGpuMutantSuite(
        MutCtx,
        allocator,
        ctx,
        "DenseInt8FoldCore_F32",
        fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_fn,
        fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_msl,
        fusion_gen.dense_i8_fold_64x128_sg8_s0_k5120_f32_metal_math_mode,
        &.{.{ .name = "fold_f32.y", .v1 = y1, .v2 = y2 }},
        &muts,
        .{ .in = in, .y = y2.view, .m = m, .n = n, .k = k },
        dispatchMutant,
    );
}

test "gpu-dense-fold-f32-parity: DeepSeek heads 0 ULP against v1, host fold and mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(896 * 1024 * 1024);
    defer arena.deinit();

    var seed: u64 = 0x5100;
    for (dense.graphs.FOLD_F32_K) |k| {
        const cases = [_]Case{
            // Both tiles: full and edge tiles, one row and one column.
            .{ .m = 73, .n = 200, .k = k, .bm = 64, .host = true },
            .{ .m = 141, .n = 200, .k = k, .bm = 128, .host = true },
            .{ .m = 1, .n = 1, .k = k, .bm = 64 },
            .{ .m = 1, .n = 1, .k = k, .bm = 128 },
            .{ .m = 128, .n = 256, .k = k, .bm = 64, .fill = .all_neg128 },
            .{ .m = 256, .n = 128, .k = k, .bm = 128, .fill = .all_neg128 },
            .{ .m = 73, .n = 200, .k = k, .bm = 64, .fill = .edge_scales },
            .{ .m = 141, .n = 200, .k = k, .bm = 128, .fill = .edge_scales },
            // Both sides of v1's tile change.
            .{ .m = 8191, .n = 200, .k = k },
            .{ .m = 8192, .n = 200, .k = k },
            // The draft head and a request's extra ids.
            .{ .m = 17, .n = 65_536, .k = k },
            .{ .m = 40, .n = 1_000, .k = k },
        };
        for (cases) |c| {
            try runParityCase(allocator, &ctx, &arena, c, seed);
            seed += 16;
        }
    }
    try runParityCase(allocator, &ctx, &arena, .{ .m = 17, .n = 129_280, .k = 5120 }, seed);
    try runMutants(allocator, &ctx, &arena);
}

const SpeedArm = struct {
    ctx: *qs.Context,
    v1_cfg: tune.Config,
    m: u32,
    n: u32,
    k: u32,
    v1_a: ?V1Fold = null,
    v1_b: ?V1Fold = null,
    ins: [4]qs.Tensor,
    spec: fold.DenseFoldSpec,

    /// The kernel's name holds the tag, so "a" and "b" are two programs of one kernel.
    fn compileV1(a: *@This(), tag: []const u8) !V1Fold {
        return V1Fold.compile(std.testing.allocator, a.ctx, a.v1_cfg, a.m, a.n, a.k, tag, &a.ins, &.{a.spec.y});
    }

    fn makeOldA(a: *@This()) anyerror!void {
        a.v1_a = try a.compileV1("a");
    }

    fn makeOldB(a: *@This()) anyerror!void {
        a.v1_b = try a.compileV1("b");
    }

    /// Encoding compiles the pipeline. Nothing runs: the command buffer is dropped.
    fn makeNew(a: *@This()) anyerror!void {
        var cb = try a.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        _ = try fold.encodeDenseFold(a.ctx.dev, &a.ctx.pipelines, &enc, a.spec);
    }

    fn runV1(a: *@This(), v1: *const V1Fold, batch: usize) !void {
        const outs = [_]qs.Tensor{a.spec.y};
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            try v1.encode(a.ctx, &enc, &a.ins, &outs);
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
            _ = try fold.encodeDenseFold(a.ctx.dev, &a.ctx.pipelines, &enc, a.spec);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-dense-fold-f32-paired: DeepSeek heads against v1, weights from DRAM" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1536 * 1024 * 1024);
    defer arena.deinit();

    // Every weight matrix is larger than the SLC, so each launch reads it from DRAM.
    const Shape = struct { label: []const u8, m: u32, n: u32, k: u32 };
    const cases = [_]Shape{
        .{ .label = "lm_head_17x129280x5120_64x128", .m = 17, .n = 129_280, .k = 5120 },
        .{ .label = "lm_head_64x129280x5120_64x128", .m = 64, .n = 129_280, .k = 5120 },
        .{ .label = "draft_head_32x65536x5120_64x128", .m = 32, .n = 65_536, .k = 5120 },
        .{ .label = "draft_head_32x65536x7168_64x128", .m = 32, .n = 65_536, .k = 7168 },
        .{ .label = "wide_8192x32768x5120_128x64", .m = 8192, .n = 32_768, .k = 5120 },
        .{ .label = "wide_8192x24576x7168_128x64", .m = 8192, .n = 24_576, .k = 7168 },
    };
    const c = try harness.pairedCase(Shape, &cases);
    const in = try Inputs.alloc(&arena, c.m, c.n, c.k);
    in.fill(.random, 0x9100);
    const y = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .float32);
    var arm: SpeedArm = .{
        .ctx = &ctx,
        .v1_cfg = try v1Config(&ctx, c.m, c.n, c.k),
        .m = c.m,
        .n = c.n,
        .k = c.k,
        .ins = in.array(),
        .spec = in.spec(y, .auto),
    };
    defer if (arm.v1_a) |*v| v.deinit(allocator);
    defer if (arm.v1_b) |*v| v.deinit(allocator);

    // No retries: the paired gate counts a noisy row too, and averages over its processes.
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 2_000_000.0, .max_noise_retries = 0 };
    const pbufs = [_]mb.ParityBuffer{harness.parityBuffer("fold_f32.y", y)};
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "v1", .make = SpeedArm.makeOldA },
        .{ .name = "copy", .make = SpeedArm.makeOldB },
        .{ .name = "v2", .make = SpeedArm.makeNew },
    });
    _ = try gate.time(allocator, .control, c.label, &arm, SpeedArm.runOldA, SpeedArm.runOldB, &pbufs, cfg);
    _ = try gate.time(allocator, .pair, c.label, &arm, SpeedArm.runOldA, SpeedArm.runNew, &pbufs, cfg);
    try gate.finish(1, "dense_fold_f32");
    try harness.doneSpeedGate();
    speed_done = true;
}
