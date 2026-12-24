// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Paired A/B/B/A Gate for `turbonax_dense_int8` (PR #2).
//!
//! Covers all 17 recorded served Qwen4 dense B256F INT8xINT8 GEMM rows:
//!   - 16 rows of `turbonax_gemm_fold_m2_*` (`DenseInt8FoldCore`, verbatim `src/kernels/gemm.metal`)
//!   - 1 row `L188` `tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4` (`DenseInt8NarrowCore`, verbatim
//!     `src/w8a8/hint8_decode_narrow.metal`)
//! Plus served-domain edge shapes (tail N=1664 on BN=128, MIN_M=1, M=17, MAX_M=32, xs_blk_major=true, max served K=4096),
//! independent CPU `w8a8_block_f64` oracle (0-ULP on both cores), 1 compiled GPU mutant per core
//! via `gpu_gate_harness.runGpuMutantSuite`, and >=60 ms warmup paired A/B/B/A speed gate.

const std = @import("std");
const qs = @import("quicksilver");
const dense = @import("turbonax_dense_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const table = @import("generated_served_dispatch_table.zig");
const harness = @import("gpu_gate_harness.zig");
const bf64 = @import("v1_w8a8_block_f64");

const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_narrow_src = @embedFile("v1_hint8_decode_narrow_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const ABBA_CALLS_PER_ARM = harness.ABBA_CALLS_PER_ARM;
const WARMUP_MIN_NS: i128 = 60 * std.time.ns_per_ms;

fn monotonicNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicScales(dst: []f32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        slot.* = 0.002 + (u / 65535.0) * 0.018;
    }
}

fn foldScheduleForSpec(s: table.DenseFoldSpec) !dense.DenseFoldSchedule {
    if (s.bm == 128 and s.bn == 64 and s.swz == 3 and !s.order2d) return .m2_128x64_sg8_s3;
    if (s.bm == 64 and s.bn == 128 and s.swz == 3 and s.order2d) return .m2_64x128_sg8_s3_2d;
    if (s.bm == 64 and s.bn == 128 and s.swz == 4 and s.order2d) return .m2_64x128_sg8_s4_2d;
    if (s.bm == 64 and s.bn == 128 and s.swz == 0 and !s.order2d) return .m2_64x128_sg8_s0;
    return error.UnsupportedDenseFoldSchedule;
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Fold(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    base_name: []const u8,
    expected_pipeline: ?[]const u8,
    v1_defines: []const u8,
    n_dim: u32,
    k_dim: u32,
    math_mode: qs.MathMode,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_defines, v1_gemm_src });
    defer allocator.free(src_full);
    const in_names = [_][]const u8{ "x", "w", "xs", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = math_mode,
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n_dim) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    if (expected_pipeline) |exp| try std.testing.expectEqualStrings(exp, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Narrow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    base_name: []const u8,
    expected_pipeline: ?[]const u8,
    v1_defines: []const u8,
    math_mode: qs.MathMode,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ v1_defines, v1_narrow_src });
    defer allocator.free(src_full);
    const in_names = [_][]const u8{ "xq", "wq", "xs", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = math_mode,
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    if (expected_pipeline) |exp| try std.testing.expectEqualStrings(exp, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

pub fn runDenseInt8HostContractTests() !void {
    const df = dense.dense_fold;
    const dn = dense.dense_narrow;
    var fold_rows: usize = 0;
    var narrow_rows: usize = 0;

    for (table.ROWS) |row| {
        if (row.family == .dense_i8_fold) {
            const s = row.dense_i8_fold orelse return error.MissingDenseFoldSpec;
            try std.testing.expect(row.v2_graph != null);
            try std.testing.expectEqualStrings("src/kernels/gemm.metal", s.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            _ = try foldScheduleForSpec(s);
            fold_rows += 1;
            for (row.shapes) |sh| {
                const nb = sh.k_dim / df.FB_BLOCK;
                const facts: qs.op_contract.Facts(df.DenseFoldArg) = .init(.{
                    .x = dense.common.makeFakeFacts(&.{ sh.m_dim, sh.k_dim }, .int8, 1),
                    .w = dense.common.makeFakeFacts(&.{ sh.n_dim, sh.k_dim }, .int8, 2),
                    .xs = dense.common.makeFakeFacts(&.{ nb, sh.m_dim }, .float32, 3),
                    .ws = dense.common.makeFakeFacts(&.{ nb, sh.n_dim }, .float32, 4),
                    .y = dense.common.makeFakeFacts(&.{ sh.m_dim, sh.n_dim }, .bfloat16, 5),
                });
                const v = try qs.op_contract.validate(&df.DENSE_FOLD_CONTRACT, .metal, &facts, {});
                try std.testing.expectEqual(sh.m_dim, v.dims.m_rows);
                try std.testing.expectEqual(sh.n_dim, v.dims.n_cols);
                try std.testing.expectEqual(sh.k_dim, v.dims.k_dim);
            }
        } else if (row.family == .dense_i8_narrow) {
            const s = row.dense_i8_narrow orelse return error.MissingDenseNarrowSpec;
            try std.testing.expect(row.v2_graph != null);
            try std.testing.expectEqualStrings("src/w8a8/hint8_decode_narrow.metal", s.v1_source);
            try std.testing.expectEqual(table.MathMode.mlx_safe, row.math_mode);
            narrow_rows += 1;
            for (row.shapes) |sh| {
                const nb = sh.k_dim / dn.FB_BLOCK;
                const facts: qs.op_contract.Facts(dn.DenseNarrowArg) = .init(.{
                    .xq = dense.common.makeFakeFacts(&.{ sh.m_dim, sh.k_dim }, .int8, 1),
                    .wq = dense.common.makeFakeFacts(&.{ sh.n_dim, sh.k_dim }, .int8, 2),
                    .xs = dense.common.makeFakeFacts(&.{ sh.m_dim, nb }, .float32, 3),
                    .ws = dense.common.makeFakeFacts(&.{ nb, sh.n_dim }, .float32, 4),
                    .y = dense.common.makeFakeFacts(&.{ sh.m_dim, sh.n_dim }, .bfloat16, 5),
                });
                const v = try qs.op_contract.validate(&dn.DENSE_NARROW_CONTRACT, .metal, &facts, s.xs_blk_major);
                try std.testing.expectEqual(sh.m_dim, v.dims.m_rows);
                try std.testing.expectEqual(sh.n_dim, v.dims.n_cols);
                try std.testing.expectEqual(sh.k_dim, v.dims.k_dim);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 16), fold_rows);
    try std.testing.expectEqual(@as(usize, 1), narrow_rows);

    // Single-owner boundary refusals (one-past-max) directly from contract pub consts.
    const f0 = df.SUPPORTED_SHAPES[0];
    const bad_fold: qs.op_contract.Facts(df.DenseFoldArg) = .init(.{
        .x = dense.common.makeFakeFacts(&.{ df.MAX_M + 1, f0.k }, .int8, 1),
        .w = dense.common.makeFakeFacts(&.{ f0.n, f0.k }, .int8, 2),
        .xs = dense.common.makeFakeFacts(&.{ f0.k / df.FB_BLOCK, df.MAX_M + 1 }, .float32, 3),
        .ws = dense.common.makeFakeFacts(&.{ f0.k / df.FB_BLOCK, f0.n }, .float32, 4),
        .y = dense.common.makeFakeFacts(&.{ df.MAX_M + 1, f0.n }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&df.DENSE_FOLD_CONTRACT, .metal, &bad_fold, {}));

    const n0 = dn.SUPPORTED_SHAPES[0];
    const bad_narrow: qs.op_contract.Facts(dn.DenseNarrowArg) = .init(.{
        .xq = dense.common.makeFakeFacts(&.{ dn.MAX_M + 1, n0.k }, .int8, 1),
        .wq = dense.common.makeFakeFacts(&.{ n0.n, n0.k }, .int8, 2),
        .xs = dense.common.makeFakeFacts(&.{ dn.MAX_M + 1, n0.k / dn.FB_BLOCK }, .float32, 3),
        .ws = dense.common.makeFakeFacts(&.{ n0.k / dn.FB_BLOCK, n0.n }, .float32, 4),
        .y = dense.common.makeFakeFacts(&.{ dn.MAX_M + 1, n0.n }, .bfloat16, 5),
    });
    try std.testing.expectError(error.InvalidShape, qs.op_contract.validate(&dn.DENSE_NARROW_CONTRACT, .metal, &bad_narrow, false));
}

fn timeFoldOnceUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    sched: dense.DenseFoldSchedule,
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    grid_th: [3]u32,
    tg_th: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try dense.encodeDenseFold(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y,
            .schedule = sched,
        });
    } else {
        const ins = [_]qs.Tensor{ x, w, xs, ws };
        const outs = [_]qs.Tensor{y};
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid_th, tg_th, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn timeNarrowOnceUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    xs_blk_major: bool,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    grid_th: [3]u32,
    tg_th: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try dense.encodeDenseNarrow(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq,
            .wq = wq,
            .xs = xs,
            .ws = ws,
            .y = y,
            .xs_blk_major = xs_blk_major,
        });
    } else {
        const ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const outs = [_]qs.Tensor{y};
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid_th, tg_th, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

const FoldMutCtx = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
};

fn dispatchFoldMut(ctx: *qs.Context, pso: qs.Pipeline, u: FoldMutCtx) !void {
    const df = dense.dense_fold;
    const root = dense.graphs.graph_dense_i8_fold_128x64_sg8_s3_k2048_bf16.single;
    const facts: qs.op_contract.Facts(df.DenseFoldArg) = .init(.{
        .x = u.x.facts(),
        .w = u.w.facts(),
        .xs = u.xs.facts(),
        .ws = u.ws.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&df.DENSE_FOLD_CONTRACT, .metal, &facts, {});
    const p: dense.graphs.DenseFoldParams = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = u.k };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.x, comptime dense.common.bufSlot(root, "x"));
    try enc.setTensorReadOnly(u.w, comptime dense.common.bufSlot(root, "w"));
    try enc.setTensorReadOnly(u.xs, comptime dense.common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(u.ws, comptime dense.common.bufSlot(root, "ws"));
    try enc.setTensor(u.y, comptime dense.common.bufSlot(root, "y"));
    try enc.setValue(dense.graphs.DenseFoldParams, &p, comptime dense.common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ dense.foldGridTgs(128, 64, 3, false, u.m, u.n), 1, 1 }, .{ df.TG_THREADS, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const NarrowMutCtx = struct {
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
};

fn dispatchNarrowMut(ctx: *qs.Context, pso: qs.Pipeline, u: NarrowMutCtx) !void {
    const dn = dense.dense_narrow;
    const root = dense.graphs.graph_dense_i8_narrow_16x64_sg4_bf16.single;
    const facts: qs.op_contract.Facts(dn.DenseNarrowArg) = .init(.{
        .xq = u.xq.facts(),
        .wq = u.wq.facts(),
        .xs = u.xs.facts(),
        .ws = u.ws.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&dn.DENSE_NARROW_CONTRACT, .metal, &facts, false);
    const p: dense.graphs.DenseNarrowParams = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = u.k };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.xq, comptime dense.common.bufSlot(root, "xq"));
    try enc.setTensorReadOnly(u.wq, comptime dense.common.bufSlot(root, "wq"));
    try enc.setTensorReadOnly(u.xs, comptime dense.common.bufSlot(root, "xs"));
    try enc.setTensorReadOnly(u.ws, comptime dense.common.bufSlot(root, "ws"));
    try enc.setTensor(u.y, comptime dense.common.bufSlot(root, "y"));
    try enc.setValue(dense.graphs.DenseNarrowParams, &p, comptime dense.common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ dense.narrowGridTgs(u.m, u.n), 1, 1 }, .{ dn.TG_THREADS, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyFoldShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    base_name: []const u8,
    expected_pipeline: ?[]const u8,
    v1_defines: []const u8,
    sched: dense.DenseFoldSchedule,
    expected_v2_graph: ?[]const u8,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    grid_th: [3]u32,
    tg_th: [3]u32,
    math_mode: qs.MathMode,
    seed: u64,
    comptime run_timing: bool,
    out_v1_us: ?*f64,
    out_v2_us: ?*f64,
) !void {
    try arena.reset();
    const nb: u32 = k_dim / dense.dense_fold.FB_BLOCK;
    const x = try arena.allocTensor(&.{ @intCast(m_dim), @intCast(k_dim) }, .int8);
    const w = try arena.allocTensor(&.{ @intCast(n_dim), @intCast(k_dim) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(nb), @intCast(m_dim) }, .float32);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n_dim) }, .float32);
    const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_dim), @intCast(n_dim) }, .bfloat16, false);
    const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_dim), @intCast(n_dim) }, .bfloat16, true);

    fillDeterministicI8(x.hostSlice(i8).?, seed + 1);
    fillDeterministicI8(w.hostSlice(i8).?, seed + 2);
    fillDeterministicScales(xs.hostSlice(f32).?, seed + 3);
    fillDeterministicScales(ws.hostSlice(f32).?, seed + 4);

    const ins = [_]qs.Tensor{ x, w, xs, ws };
    const outs = [_]qs.Tensor{y1.view};
    var v1 = try compileV1Fold(allocator, ctx, base_name, expected_pipeline, v1_defines, n_dim, k_dim, math_mode, &ins, &outs);
    defer v1.deinit(allocator);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid_th, tg_th, null);
        const res = try dense.encodeDenseFold(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y2.view,
            .schedule = sched,
        });
        if (expected_v2_graph) |eg| try std.testing.expectEqualStrings(eg, res.graph_name);
        try std.testing.expectEqual([3]u32{ grid_th[0] / tg_th[0], 1, 1 }, res.grid);
        try std.testing.expectEqual(tg_th, res.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y1, y2, "dense_fold.y"));

    if (run_timing) {
        const t0 = monotonicNs();
        while (monotonicNs() - t0 < WARMUP_MIN_NS) {
            _ = try timeFoldOnceUs(ctx, false, &v1, sched, x, w, xs, ws, y1.view, grid_th, tg_th);
            _ = try timeFoldOnceUs(ctx, true, &v1, sched, x, w, xs, ws, y2.view, grid_th, tg_th);
        }
        var s_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var s_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var si: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                s_v1[si] = try timeFoldOnceUs(ctx, false, &v1, sched, x, w, xs, ws, y1.view, grid_th, tg_th);
                s_v2[si] = try timeFoldOnceUs(ctx, true, &v1, sched, x, w, xs, ws, y2.view, grid_th, tg_th);
                s_v2[si + 1] = try timeFoldOnceUs(ctx, true, &v1, sched, x, w, xs, ws, y2.view, grid_th, tg_th);
                s_v1[si + 1] = try timeFoldOnceUs(ctx, false, &v1, sched, x, w, xs, ws, y1.view, grid_th, tg_th);
                si += 2;
            }
        }
        out_v1_us.?.* = harness.medianUs(&s_v1);
        out_v2_us.?.* = harness.medianUs(&s_v2);
    }
}

fn verifyNarrowShape(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    base_name: []const u8,
    expected_pipeline: ?[]const u8,
    v1_defines: []const u8,
    xs_blk_major: bool,
    expected_v2_graph: ?[]const u8,
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
    grid_th: [3]u32,
    tg_th: [3]u32,
    math_mode: qs.MathMode,
    seed: u64,
    comptime run_timing: bool,
    out_v1_us: ?*f64,
    out_v2_us: ?*f64,
) !void {
    try arena.reset();
    const nb: u32 = k_dim / dense.dense_narrow.FB_BLOCK;
    const xq = try arena.allocTensor(&.{ @intCast(m_dim), @intCast(k_dim) }, .int8);
    const wq = try arena.allocTensor(&.{ @intCast(n_dim), @intCast(k_dim) }, .int8);
    const xs = if (xs_blk_major)
        try arena.allocTensor(&.{ @intCast(nb), @intCast(m_dim) }, .float32)
    else
        try arena.allocTensor(&.{ @intCast(m_dim), @intCast(nb) }, .float32);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n_dim) }, .float32);
    const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_dim), @intCast(n_dim) }, .bfloat16, false);
    const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_dim), @intCast(n_dim) }, .bfloat16, true);

    fillDeterministicI8(xq.hostSlice(i8).?, seed + 1);
    fillDeterministicI8(wq.hostSlice(i8).?, seed + 2);
    fillDeterministicScales(xs.hostSlice(f32).?, seed + 3);
    fillDeterministicScales(ws.hostSlice(f32).?, seed + 4);

    const ins = [_]qs.Tensor{ xq, wq, xs, ws };
    const outs = [_]qs.Tensor{y1.view};
    var v1 = try compileV1Narrow(allocator, ctx, base_name, expected_pipeline, v1_defines, math_mode, &ins, &outs);
    defer v1.deinit(allocator);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, grid_th, tg_th, null);
        const res = try dense.encodeDenseNarrow(ctx.dev, &ctx.pipelines, &enc, .{
            .xq = xq,
            .wq = wq,
            .xs = xs,
            .ws = ws,
            .y = y2.view,
            .xs_blk_major = xs_blk_major,
        });
        if (expected_v2_graph) |eg| try std.testing.expectEqualStrings(eg, res.graph_name);
        try std.testing.expectEqual([3]u32{ grid_th[0] / tg_th[0], 1, 1 }, res.grid);
        try std.testing.expectEqual(tg_th, res.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y1, y2, "dense_narrow.y"));

    if (run_timing) {
        const t0 = monotonicNs();
        while (monotonicNs() - t0 < WARMUP_MIN_NS) {
            _ = try timeNarrowOnceUs(ctx, false, &v1, xs_blk_major, xq, wq, xs, ws, y1.view, grid_th, tg_th);
            _ = try timeNarrowOnceUs(ctx, true, &v1, xs_blk_major, xq, wq, xs, ws, y2.view, grid_th, tg_th);
        }
        var s_v1: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var s_v2: [ABBA_CALLS_PER_ARM]f64 = undefined;
        var si: usize = 0;
        for (0..ABBA_ROUNDS) |_| {
            for (0..ABBA_ITERS_PER_ROUND) |_| {
                s_v1[si] = try timeNarrowOnceUs(ctx, false, &v1, xs_blk_major, xq, wq, xs, ws, y1.view, grid_th, tg_th);
                s_v2[si] = try timeNarrowOnceUs(ctx, true, &v1, xs_blk_major, xq, wq, xs, ws, y2.view, grid_th, tg_th);
                s_v2[si + 1] = try timeNarrowOnceUs(ctx, true, &v1, xs_blk_major, xq, wq, xs, ws, y2.view, grid_th, tg_th);
                s_v1[si + 1] = try timeNarrowOnceUs(ctx, false, &v1, xs_blk_major, xq, wq, xs, ws, y1.view, grid_th, tg_th);
                si += 2;
            }
        }
        out_v1_us.?.* = harness.medianUs(&s_v1);
        out_v2_us.?.* = harness.medianUs(&s_v2);
    }
}

fn runOracleAndMutants(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const fmt: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };

    // 1. DenseInt8FoldCore: 0-ULP vs w8a8_block_f64.fold(slices=1) + 1 GPU mutant via runGpuMutantSuite (served shape).
    {
        try arena.reset();
        const sh = dense.dense_fold.SUPPORTED_SHAPES[0]; // (1664, 2048) — also exercises BN=128 tail!
        const m: u32 = 3;
        const n: u32 = sh.n;
        const k: u32 = sh.k;
        const nb: u32 = k / dense.dense_fold.FB_BLOCK;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
        const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(nb), @intCast(m) }, .float32);
        const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
        const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);
        fillDeterministicI8(x.hostSlice(i8).?, 4201);
        fillDeterministicI8(w.hostSlice(i8).?, 4202);
        fillDeterministicScales(xs.hostSlice(f32).?, 4203);
        fillDeterministicScales(ws.hostSlice(f32).?, 4204);

        const defs = "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM 128\n#define BN 64\n#define NSG 8\n#define BK 64\n#define SWZ 3\n#define ORDER2D 0\n#define SPLIT 1\n#define FB 256\n#define WROW 0\n#define MODE2_PIPE 0\n#define NO_DEAD_TG 0\n";
        const ins = [_]qs.Tensor{ x, w, xs, ws };
        const outs = [_]qs.Tensor{y1.view};
        var v1 = try compileV1Fold(allocator, ctx, "turbonax_gemm_fold_m2_128x64_sg8_s3_k1_b256", null, defs, n, k, try harness.servedMathModeForBaseName("turbonax_gemm_fold_m2_128x64_sg8_s3_k1_b256"), &ins, &outs);
        defer v1.deinit(allocator);
        const tgs = dense.foldGridTgs(128, 64, 3, false, m, n);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, .{ tgs * 256, 1, 1 }, .{ 256, 1, 1 }, null);
            _ = try dense.encodeDenseFold(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x,
                .w = w,
                .xs = xs,
                .ws = ws,
                .y = y2.view,
                .schedule = .m2_128x64_sg8_s3,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y1, y2, "fold.oracle.y"));

        const xq_ref: bf64.Quant = .{ .rows = m, .k = k, .nb = nb, .b = 256, .q = x.hostSlice(i8).?, .s = xs.hostSlice(f32).? };
        const wq_ref: bf64.Quant = .{ .rows = n, .k = k, .nb = nb, .b = 256, .q = w.hostSlice(i8).?, .s = ws.hostSlice(f32).? };
        const got = y2.view.hostSlice(u16).?;
        for (0..m) |mi| {
            for (0..n) |ni| {
                const want_f32 = bf64.roundOut(.bf16, bf64.fold(fmt, &xq_ref, mi, &wq_ref, ni, .none, 1).y);
                try std.testing.expectEqual(harness.f32ToBf16Bits(want_f32), got[mi * n + ni]);
            }
        }

        const out_pairs = [_]harness.OutputPair{.{ .name = "dense_fold.y", .v1 = y1, .v2 = y2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "dense_fold_scale_2x",
                .site_class = .sign_or_scale,
                .needle = "// DenseInt8FoldCore B256F scale fold\n                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);",
                .replacement = "// DenseInt8FoldCore B256F scale fold\n                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_] * 2.0f, acc[i_]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            FoldMutCtx,
            allocator,
            ctx,
            "DenseInt8FoldCore",
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_msl,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y2.view, .m = m, .n = n, .k = k },
            dispatchFoldMut,
        );
        std.debug.print("  [DENSE-ORACLE+MUTANT] DenseInt8FoldCore M={d} N={d} K={d} w8a8_block_f64=0-ULP mutant=KILLED PASS\n", .{ m, n, k });
    }

    // 2. DenseInt8NarrowCore: 0-ULP vs w8a8_block_f64.fold(slices=4) + 1 GPU mutant via runGpuMutantSuite (served shape).
    {
        try arena.reset();
        const sh = dense.dense_narrow.SUPPORTED_SHAPES[0]; // (9856, 2048)
        const m: u32 = 1;
        const n: u32 = sh.n;
        const k: u32 = sh.k;
        const nb: u32 = k / dense.dense_narrow.FB_BLOCK;
        const xq = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(m), @intCast(nb) }, .float32);
        const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
        const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);
        fillDeterministicI8(xq.hostSlice(i8).?, 5201);
        fillDeterministicI8(wq.hostSlice(i8).?, 5202);
        fillDeterministicScales(xs.hostSlice(f32).?, 5203);
        fillDeterministicScales(ws.hostSlice(f32).?, 5204);

        const defs = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n";
        const ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const outs = [_]qs.Tensor{y1.view};
        var v1 = try compileV1Narrow(allocator, ctx, "tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4", null, defs, try harness.servedMathModeForBaseName("tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4"), &ins, &outs);
        defer v1.deinit(allocator);
        const tgs = dense.narrowGridTgs(m, n);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, .{ tgs * 128, 1, 1 }, .{ 128, 1, 1 }, null);
            _ = try dense.encodeDenseNarrow(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .wq = wq,
                .xs = xs,
                .ws = ws,
                .y = y2.view,
                .xs_blk_major = false,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y1, y2, "narrow.oracle.y"));

        const xs_bm = try allocator.alloc(f32, nb * m);
        defer allocator.free(xs_bm);
        const xs_rm = xs.hostSlice(f32).?;
        for (0..m) |mi| {
            for (0..nb) |g| xs_bm[g * m + mi] = xs_rm[mi * nb + g];
        }
        const xq_ref: bf64.Quant = .{ .rows = m, .k = k, .nb = nb, .b = 256, .q = xq.hostSlice(i8).?, .s = xs_bm };
        const wq_ref: bf64.Quant = .{ .rows = n, .k = k, .nb = nb, .b = 256, .q = wq.hostSlice(i8).?, .s = ws.hostSlice(f32).? };
        const got = y2.view.hostSlice(u16).?;
        for (0..m) |mi| {
            for (0..n) |ni| {
                const want_f32 = bf64.roundOut(.bf16, bf64.fold(fmt, &xq_ref, mi, &wq_ref, ni, .none, 4).y);
                try std.testing.expectEqual(harness.f32ToBf16Bits(want_f32), got[mi * n + ni]);
            }
        }

        const out_pairs = [_]harness.OutputPair{.{ .name = "dense_narrow.y", .v1 = y1, .v2 = y2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "dense_narrow_scale_2x",
                .site_class = .sign_or_scale,
                .needle = "// DenseInt8NarrowCore B256F scale fold\n                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);",
                .replacement = "// DenseInt8NarrowCore B256F scale fold\n                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv * 2.0f, acc[idx_]);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            NarrowMutCtx,
            allocator,
            ctx,
            "DenseInt8NarrowCore",
            fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_fn,
            fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_msl,
            fusion_gen.dense_i8_narrow_16x64_sg4_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y2.view, .m = m, .n = n, .k = k },
            dispatchNarrowMut,
        );
        std.debug.print("  [DENSE-ORACLE+MUTANT] DenseInt8NarrowCore M={d} N={d} K={d} w8a8_block_f64=0-ULP mutant=KILLED PASS\n", .{ m, n, k });
    }
}

fn runEdgeCases(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const df = dense.dense_fold;
    const dn = dense.dense_narrow;
    const fold_s3_defs = "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM 128\n#define BN 64\n#define NSG 8\n#define BK 64\n#define SWZ 3\n#define ORDER2D 0\n#define SPLIT 1\n#define FB 256\n#define WROW 0\n#define MODE2_PIPE 0\n#define NO_DEAD_TG 0\n";
    const fold_2d_defs = "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM 64\n#define BN 128\n#define NSG 8\n#define BK 64\n#define SWZ 3\n#define ORDER2D 1\n#define SPLIT 1\n#define FB 256\n#define WROW 0\n#define MODE2_PIPE 0\n#define NO_DEAD_TG 0\n";

    // Edge 1: Fold MIN_M=1 and partial-tile M=131 across served (N, K) shapes (incl. tail N=1664 on BN=128 and max K=4096).
    const sh_tail_n = df.SUPPORTED_SHAPES[0]; // (1664, 2048)
    const sh_min_k = df.SUPPORTED_SHAPES[1]; // (2048, 512)
    const sh_max_k = df.SUPPORTED_SHAPES[3]; // (2048, 4096)
    const edge_folds = [_]struct { m: u32, n: u32, k: u32, defs: []const u8, sched: dense.DenseFoldSchedule, bm: u32, bn: u32, swz: u5, o2d: bool }{
        .{ .m = df.MIN_M, .n = sh_min_k.n, .k = sh_min_k.k, .defs = fold_s3_defs, .sched = .m2_128x64_sg8_s3, .bm = 128, .bn = 64, .swz = 3, .o2d = false },
        .{ .m = df.MIN_M, .n = sh_tail_n.n, .k = sh_tail_n.k, .defs = fold_2d_defs, .sched = .m2_64x128_sg8_s3_2d, .bm = 64, .bn = 128, .swz = 3, .o2d = true },
        .{ .m = 131, .n = sh_max_k.n, .k = sh_max_k.k, .defs = fold_2d_defs, .sched = .m2_64x128_sg8_s3_2d, .bm = 64, .bn = 128, .swz = 3, .o2d = true },
    };
    inline for (edge_folds, 0..) |ec, idx| {
        const tgs = dense.foldGridTgs(ec.bm, ec.bn, ec.swz, ec.o2d, ec.m, ec.n);
        try verifyFoldShape(
            allocator,
            ctx,
            arena,
            "turbonax_gemm_fold_edge",
            null,
            ec.defs,
            ec.sched,
            null,
            ec.m,
            ec.n,
            ec.k,
            .{ tgs * 256, 1, 1 },
            .{ 256, 1, 1 },
            try harness.servedMathModeForBaseName("turbonax_gemm_fold_m2_128x64_sg8_s3_k1_b256"),
            8000 + idx * 17,
            false,
            null,
            null,
        );
    }

    // Edge 2: Narrow MIN_M=1, cross-tile tail M=17, MAX_M=32, plus zero-copy xs_blk_major=true vs v1 XS_BLK_MAJOR=1 (served shapes).
    const narrow_rm_defs = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n";
    const narrow_bm_defs = "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define XS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n";
    const nsh = dn.SUPPORTED_SHAPES[0]; // (9856, 2048)
    const edge_narrows = [_]struct { m: u32, n: u32, k: u32, xsbm: bool, defs: []const u8, gname: []const u8 }{
        .{ .m = dn.MIN_M, .n = nsh.n, .k = nsh.k, .xsbm = false, .defs = narrow_rm_defs, .gname = "dense_i8_narrow_16x64_sg4_bf16" },
        .{ .m = 17, .n = nsh.n, .k = nsh.k, .xsbm = false, .defs = narrow_rm_defs, .gname = "dense_i8_narrow_16x64_sg4_bf16" },
        .{ .m = dn.MAX_M, .n = nsh.n, .k = nsh.k, .xsbm = false, .defs = narrow_rm_defs, .gname = "dense_i8_narrow_16x64_sg4_bf16" },
        .{ .m = 19, .n = nsh.n, .k = nsh.k, .xsbm = true, .defs = narrow_bm_defs, .gname = "dense_i8_narrow_16x64_sg4_xsbm_bf16" },
    };
    for (edge_narrows, 0..) |ec, idx| {
        const tgs = dense.narrowGridTgs(ec.m, ec.n);
        try verifyNarrowShape(
            allocator,
            ctx,
            arena,
            if (ec.xsbm) "tnx_gemm_i8_narrow_b256f_xsmaj_bn64_sg4" else "tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4",
            null,
            ec.defs,
            ec.xsbm,
            ec.gname,
            ec.m,
            ec.n,
            ec.k,
            .{ tgs * 128, 1, 1 },
            .{ 128, 1, 1 },
            try harness.servedMathModeForBaseName("tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4"),
            9000 + idx * 19,
            false,
            null,
            null,
        );
    }
    std.debug.print("  [DENSE-EDGE] fold(MIN_M=1/tail-N=1664/K=4096) + narrow(MIN_M=1/M=17/MAX_M=32/xs_blk_major=true) 0-ULP PASS\n", .{});
}

pub fn runDenseInt8PerRowVerification(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    // Sized for largest recorded served shape (L228 M=17724, N=12288, K=2048 -> ~934 MiB total).
    var arena = try ctx.createArena(1280 * 1024 * 1024);
    defer arena.deinit();

    var speed_gate: harness.SpeedGateTracker = .{};
    var rows_tested: usize = 0;

    std.debug.print("\n=== TurboNAX PR #2 Dense INT8 Served-Dispatch Verification (17 rows; {s}) ===\n", .{
        if (run_timing) "0-ULP + >=60ms warmup A/B/B/A" else "0-ULP Parity + Edge + Oracle + Mutants",
    });

    for (table.ROWS) |row| {
        if (row.family != .dense_i8_fold and row.family != .dense_i8_narrow) continue;
        const v2_id = row.v2_graph orelse return error.MissingV2Graph;
        rows_tested += 1;

        var row_w_v1: f64 = 0.0;
        var row_w_v2: f64 = 0.0;
        var row_w_sum: f64 = 0.0;

        for (row.shapes) |sh| {
            var v1_us: f64 = 0.0;
            var v2_us: f64 = 0.0;
            const seed = @as(u64, row.record_line) * 1009 + @as(u64, sh.m_dim) * 17 + sh.n_dim;
            if (row.family == .dense_i8_fold) {
                const s = row.dense_i8_fold orelse return error.MissingDenseFoldSpec;
                const sched = try foldScheduleForSpec(s);
                try verifyFoldShape(
                    allocator,
                    &ctx,
                    &arena,
                    row.base_name,
                    row.pipeline,
                    s.v1_defines,
                    sched,
                    v2_id,
                    sh.m_dim,
                    sh.n_dim,
                    sh.k_dim,
                    sh.grid,
                    sh.tg,
                    toQsMathMode(row.math_mode),
                    seed,
                    run_timing,
                    if (run_timing) &v1_us else null,
                    if (run_timing) &v2_us else null,
                );
            } else {
                const s = row.dense_i8_narrow orelse return error.MissingDenseNarrowSpec;
                try verifyNarrowShape(
                    allocator,
                    &ctx,
                    &arena,
                    row.base_name,
                    row.pipeline,
                    s.v1_defines,
                    s.xs_blk_major,
                    v2_id,
                    sh.m_dim,
                    sh.n_dim,
                    sh.k_dim,
                    sh.grid,
                    sh.tg,
                    toQsMathMode(row.math_mode),
                    seed,
                    run_timing,
                    if (run_timing) &v1_us else null,
                    if (run_timing) &v2_us else null,
                );
            }
            if (run_timing) {
                const wt: f64 = @floatFromInt(sh.count);
                row_w_v1 += v1_us * wt;
                row_w_v2 += v2_us * wt;
                row_w_sum += wt;
            } else {
                std.debug.print("  [DENSE-0ULP] L{d:<3} {s:<44} M={d:<5} N={d:<5} K={d:<4} cnt={d:<3} PASS\n", .{
                    row.record_line, row.base_name, sh.m_dim, sh.n_dim, sh.k_dim, sh.count,
                });
            }
        }
        if (run_timing) {
            _ = speed_gate.recordRow(row.record_line, row.base_name, v2_id, row_w_v1 / row_w_sum, row_w_v2 / row_w_sum, row_w_sum);
        }
    }
    try std.testing.expectEqual(@as(usize, 17), rows_tested);
    try runEdgeCases(allocator, &ctx, &arena);
    try runOracleAndMutants(allocator, &ctx, &arena);
    if (run_timing) {
        try speed_gate.finish(17, "dense_int8");
    }
}
