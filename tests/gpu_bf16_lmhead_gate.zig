// SPDX-License-Identifier: Apache-2.0
//! Focused GPU Verification & A/B/B/A Gate for PR #3 (`nax_bf16` dense NT) + PR #14 (`lm_head` GEMV).
//!
//! Uses shared `tests/gpu_gate_harness.zig` (`GuardedTensor`, `verifyAllOutputsExact`,
//! `runGpuMutantSuite`, `SpeedGateTracker`) and single-owner domain bounds from
//! `nax_int8.dispatch` and `nax_bf16.dispatch`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const nax_bf16 = @import("turbonax_nax_bf16");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const table = @import("generated_served_dispatch_table.zig");

const v1_hint8_gemv_src = @embedFile("v1_hint8_gemv_metal");
const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

const WARMUP_MIN_MS: f64 = 60.0;

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    return error.UnsupportedDType;
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn bf16Ulp(x: f64) f64 {
    const ax = @abs(x);
    const min_sub = std.math.ldexp(@as(f64, 1.0), -133);
    if (ax <= std.math.ldexp(@as(f64, 1.0), -126)) return min_sub;
    const exp: i32 = @intFromFloat(@floor(@log2(ax)));
    return @max(min_sub, std.math.ldexp(@as(f64, 1.0), exp - 7));
}

fn fillDeterministicI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillDeterministicPosF32(dst: []f32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 65535.0;
        slot.* = 0.002 + u * 0.018;
    }
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1GemvRow(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: table.DispatchRow,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_v1: qs.Tensor,
) !V1Compiled {
    const g = row.gemv orelse return error.MissingGemvSpec;
    const xt_dt = try parseDType(g.xt);
    const ty_dt = try parseDType(g.ty);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ g.v1_defines, v1_hint8_gemv_src });
    defer allocator.free(src_full);
    const in_names = [_][]const u8{ "x_rot", "wq", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = "",
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "BM", .value = .{ .int = @intCast(g.bm) } },
        .{ .name = "B_BLK", .value = .{ .int = @intCast(g.b_blk) } },
        .{ .name = "XT", .value = .{ .dtype = xt_dt } },
        .{ .name = "TY", .value = .{ .dtype = ty_dt } },
    };
    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs = [_]qs.Tensor{y_v1};
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn compileV1Bf16Gemm(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bm: u32,
    bn: u32,
    nsg: u32,
    swz: u32,
    n_dim: u32,
    k_dim: u32,
    x: qs.Tensor,
    w: qs.Tensor,
    y_v1: qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define TX bfloat\n#define TACC float\n#define INT8 0\n#define MODE 0\n" ++
            "#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define SWZ {d}\n" ++
            "#define ORDER2D 0\n#define NO_DEAD_TG 1\n#define SPLIT 1\n",
        .{ bm, bn, nsg, swz },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_gemm_src });
    defer allocator.free(src_full);
    const name = try std.fmt.allocPrint(allocator, "v1_gemm_bf16_m0_{d}x{d}_sg{d}_s{d}", .{ bm, bn, nsg, swz });
    defer allocator.free(name);
    const in_names = [_][]const u8{ "x", "w" };
    const out_names = [_][]const u8{"y"};
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n_dim) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    const ins = [_]qs.Tensor{ x, w };
    const outs = [_]qs.Tensor{y_v1};
    var gen = try qs.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn runGemvArmUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_out: qs.Tensor,
    v1_grid: [3]u32,
    v1_tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x_rot, .w_q = wq, .w_s = ws, .y_out = y_out });
    } else {
        const ins = [_]qs.Tensor{ x_rot, wq, ws };
        const outs = [_]qs.Tensor{y_out};
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, v1_grid, v1_tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn runBf16ArmUs(
    ctx: *qs.Context,
    comptime is_v2: bool,
    v1: *const V1Compiled,
    x: qs.Tensor,
    w: qs.Tensor,
    y_out: qs.Tensor,
    v1_grid: [3]u32,
    v1_tg: [3]u32,
) !f64 {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    if (is_v2) {
        _ = try nax_bf16.encodeBf16Dense(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_in = w, .y_out = y_out });
    } else {
        const ins = [_]qs.Tensor{ x, w };
        const outs = [_]qs.Tensor{y_out};
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, v1_grid, v1_tg, null);
    }
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

const GemvMutCtx = struct {
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y_v2: qs.Tensor,
    params: nax_int8.graphs.GemvParams,
    grid: [3]u32,
    tg: [3]u32,
};

fn dispatchGemvMut(ctx: *qs.Context, pso: qs.Pipeline, u: GemvMutCtx) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(u.x_rot, 0);
    try enc.setTensorReadOnly(u.wq, 1);
    try enc.setTensorReadOnly(u.ws, 2);
    try enc.setTensor(u.y_v2, 3);
    try enc.setValue(nax_int8.graphs.GemvParams, &u.params, 4);
    try enc.dispatchThreadgroups(u.grid, u.tg);
    enc.end();
    _ = try cb.commitAndWait();
}

const Bf16MutCtx = struct {
    x: qs.Tensor,
    w: qs.Tensor,
    y_v2: qs.Tensor,
    params: nax_bf16.graphs.Bf16GemmParams,
    grid: [3]u32,
    tg: [3]u32,
};

fn dispatchBf16Mut(ctx: *qs.Context, pso: qs.Pipeline, u: Bf16MutCtx) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(u.x, 0);
    try enc.setTensorReadOnly(u.w, 1);
    try enc.setTensor(u.y_v2, 2);
    try enc.setValue(nax_bf16.graphs.Bf16GemmParams, &u.params, 3);
    try enc.dispatchThreadgroups(u.grid, u.tg);
    enc.end();
    _ = try cb.commitAndWait();
}

fn runGate(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // 1 GiB arena accommodates N=248320, K=2048 int8 weights (508 MB) + scales + dual f32 outputs.
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();

    var lm_tracker: harness.SpeedGateTracker = .{};
    var bf16_tracker: harness.SpeedGateTracker = .{};

    // ── Part A (#14): All 13 Large-N LM-head rows (N=248320, K=2048) ────────
    var lm_rows_checked: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .hint8_gemv) continue;
        const g = row.gemv orelse return error.MissingGemvSpec;
        if (row.shapes.len == 0 or row.shapes[0].n_dim < nax_int8.dispatch.LARGE_N_FAST1_THRESHOLD) continue;
        const v2_id = row.v2_graph orelse return error.UncoveredLmHeadRow;
        const ty_dt = try parseDType(g.ty);

        for (row.shapes) |sh| {
            try arena.reset();
            const m_i: i32 = @intCast(g.bm);
            const n_i: i32 = @intCast(sh.n_dim);
            const k_i: i32 = @intCast(sh.k_dim);
            const nb_i: i32 = @intCast(sh.k_dim / g.b_blk);

            const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
            const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
            const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
            const y1 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, ty_dt, false);
            const y2 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, ty_dt, true);

            harness.fillDeterministicBf16(x_rot.hostSlice(u16).?, @as(u64, row.record_line) * 1009 + g.bm, 0.75);
            fillDeterministicI8(wq.hostSlice(i8).?, @as(u64, row.record_line) * 2017 + sh.n_dim);
            fillDeterministicPosF32(ws.hostSlice(f32).?, @as(u64, row.record_line) * 4099 + sh.k_dim);

            var v1 = try compileV1GemvRow(allocator, &ctx, row, x_rot, wq, ws, y1.view);
            defer v1.deinit(allocator);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const ins = [_]qs.Tensor{ x_rot, wq, ws };
                const outs = [_]qs.Tensor{y1.view};
                try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, sh.grid, sh.tg, null);
                const res = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_rot,
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = y2.view,
                });
                try std.testing.expectEqualStrings(v2_id, res.graph_name);
                try std.testing.expectEqual([3]u32{ sh.grid[0] / sh.tg[0], 1, 1 }, res.grid);
                try std.testing.expectEqual([3]u32{ 32, g.gemv_nsg, 1 }, res.tg);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const pairs = [_]harness.OutputPair{.{ .name = "y", .v1 = y1, .v2 = y2 }};
            try harness.verifyAllOutputsExact(&pairs, v2_id);

            // Independent CPU f64 oracle on real served N=248320, K=2048 outputs (first 64 + last 64 cols)
            // for both `fast1` f32 (`BM=4`) and `nsg4` f32 (`BM=7`).
            if (ty_dt == .float32 and (g.bm == 4 or g.bm == 7)) {
                const x_s = x_rot.hostSlice(u16).?;
                const wq_s = wq.hostSlice(i8).?;
                const ws_s = ws.hostSlice(f32).?;
                const y2_s = y2.view.hostSlice(f32).?;
                const nb = sh.k_dim / g.b_blk;
                const f32_u = std.math.ldexp(@as(f64, 1.0), -24);
                const sample_ranges = [_][2]usize{ .{ 0, 64 }, .{ sh.n_dim - 64, sh.n_dim } };
                for (sample_ranges) |rng| {
                    for (0..g.bm) |mi| {
                        for (rng[0]..rng[1]) |ni| {
                            var acc: f64 = 0.0;
                            var abs_acc: f64 = 0.0;
                            for (0..nb) |bi| {
                                var bsum: f64 = 0.0;
                                var babs: f64 = 0.0;
                                for (0..256) |kk| {
                                    const xv: f64 = @floatCast(harness.bf16BitsToF32(x_s[mi * sh.k_dim + bi * 256 + kk]));
                                    const wv: f64 = @floatFromInt(wq_s[ni * sh.k_dim + bi * 256 + kk]);
                                    bsum += xv * wv;
                                    babs += @abs(xv * wv);
                                }
                                const s: f64 = @floatCast(ws_s[bi * sh.n_dim + ni]);
                                acc += bsum * s;
                                abs_acc += babs * @abs(s);
                            }
                            const got: f64 = @floatCast(y2_s[mi * sh.n_dim + ni]);
                            const bound = (@as(f64, @floatFromInt(256 + nb + 4))) * f32_u * @max(abs_acc, 1.0);
                            try std.testing.expect(@abs(got - acc) <= bound);
                        }
                    }
                }
                if (g.bm == 4) {
                    const muts = [_]harness.MutantExpectation{.{
                        .patch = .{
                            .name = "fast1_scale_half",
                            .site_class = .sign_or_scale,
                            .needle = "return metal::fma(d, ws, acc);",
                            .replacement = "return metal::fma(d, ws * 0.5f, acc);",
                        },
                        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = g.bm * sh.n_dim / 2 }},
                        .min_total_kills = g.bm * sh.n_dim / 2,
                    }};
                    try harness.runGpuMutantSuite(
                        GemvMutCtx,
                        allocator,
                        &ctx,
                        "nax_int8_fast1_f32",
                        fusion_gen.nax_int8_gemv_i8_b256f_fast1_m4_f32_metal_fn,
                        fusion_gen.nax_int8_gemv_i8_b256f_fast1_m4_f32_metal_msl,
                        fusion_gen.nax_int8_gemv_i8_b256f_fast1_m4_f32_metal_math_mode,
                        &pairs,
                        &muts,
                        .{
                            .x_rot = x_rot,
                            .wq = wq,
                            .ws = ws,
                            .y_v2 = y2.view,
                            .params = .{ .m_dim = g.bm, .n_dim = sh.n_dim, .k_dim = sh.k_dim },
                            .grid = .{ sh.grid[0] / sh.tg[0], 1, 1 },
                            .tg = .{ 32, g.gemv_nsg, 1 },
                        },
                        dispatchGemvMut,
                    );
                    std.debug.print("  [LMHEAD ORACLE+MUTANT] served N={d} K={d} fast1 BM=4 f32 PASS\n", .{ sh.n_dim, sh.k_dim });
                } else {
                    std.debug.print("  [LMHEAD ORACLE] served N={d} K={d} nsg4 BM=7 f32 PASS\n", .{ sh.n_dim, sh.k_dim });
                }
            }

            if (run_timing) {
                var warm_ms: f64 = 0.0;
                while (warm_ms < WARMUP_MIN_MS) {
                    warm_ms += (try runGemvArmUs(&ctx, false, &v1, x_rot, wq, ws, y1.view, sh.grid, sh.tg)) / 1000.0;
                    warm_ms += (try runGemvArmUs(&ctx, true, &v1, x_rot, wq, ws, y2.view, sh.grid, sh.tg)) / 1000.0;
                }
                var sv1: [harness.ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var sv2: [harness.ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
                var si: usize = 0;
                for (0..harness.ABBA_ROUNDS) |_| {
                    for (0..harness.ABBA_ITERS_PER_ROUND) |_| {
                        sv1[si] = try runGemvArmUs(&ctx, false, &v1, x_rot, wq, ws, y1.view, sh.grid, sh.tg);
                        sv2[si] = try runGemvArmUs(&ctx, true, &v1, x_rot, wq, ws, y2.view, sh.grid, sh.tg);
                        sv2[si + 1] = try runGemvArmUs(&ctx, true, &v1, x_rot, wq, ws, y2.view, sh.grid, sh.tg);
                        sv1[si + 1] = try runGemvArmUs(&ctx, false, &v1, x_rot, wq, ws, y1.view, sh.grid, sh.tg);
                        si += 2;
                    }
                }
                _ = lm_tracker.recordRow(row.record_line, row.base_name, v2_id, harness.medianUs(&sv1), harness.medianUs(&sv2), @floatFromInt(sh.count));
            } else {
                std.debug.print("  [LMHEAD 0-ULP] L{d:<3} {s:<24} BM={d:<2} TY={s:<7} N={d} K={d} -> {s} PASS\n", .{
                    row.record_line, row.base_name, g.bm, g.ty, sh.n_dim, sh.k_dim, v2_id,
                });
            }
            lm_rows_checked += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 13), lm_rows_checked);

    // ── Part B (#3): BF16 Dense NT driven strictly from single-owner `nax_bf16.dispatch.SERVED_SHAPES` ─
    const MCase = struct { m: u32, time: bool };
    const m_cases = [_]MCase{
        .{ .m = nax_bf16.dispatch.MIN_M, .time = true },
        .{ .m = 2, .time = false },
        .{ .m = 4, .time = true },
        .{ .m = 8, .time = false },
        .{ .m = 12, .time = false },
        .{ .m = nax_bf16.dispatch.NARROW_MAX_M, .time = true },
        .{ .m = 32, .time = false },
        .{ .m = 64, .time = false },
        .{ .m = 128, .time = false },
        .{ .m = 1279, .time = true },
        .{ .m = 17724, .time = true },
    };

    var bf16_timed_count: usize = 0;
    var case_idx: usize = 0;
    for (nax_bf16.dispatch.SERVED_SHAPES) |sh| {
        for (m_cases) |mc| {
            case_idx += 1;
            const cs = .{ .label = sh.name, .m = mc.m, .n = sh.n, .k = sh.k, .time = mc.time };
            const ci = case_idx;
        try arena.reset();
        const m_i: i32 = @intCast(cs.m);
        const n_i: i32 = @intCast(cs.n);
        const k_i: i32 = @intCast(cs.k);
        const x = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
        const w = try arena.allocTensor(&.{ n_i, k_i }, .bfloat16);
        const y1 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, true);

        harness.fillDeterministicBf16(x.hostSlice(u16).?, 7001 + @as(u64, @intCast(ci)) * 13, 0.5);
        harness.fillDeterministicBf16(w.hostSlice(u16).?, 8001 + @as(u64, @intCast(ci)) * 17, 0.5);

        const core = nax_bf16.dispatch.selectCore(cs.m);
        const bm: u32 = if (core == .narrow_bm16) nax_bf16.dispatch.BM_NARROW else nax_bf16.dispatch.BM_DENSE;
        const bn: u32 = nax_bf16.dispatch.BN_TILE;
        const nsg: u32 = nax_bf16.dispatch.NSG_TILE;
        const swz: u32 = if (core == .narrow_bm16) 0 else nax_bf16.dispatch.SWZ_DENSE;
        const tm = (cs.m + bm - 1) / bm;
        const tn = (cs.n + bn - 1) / bn;
        const tg_x: u32 = nsg * 32;
        const v1_grid: [3]u32 = .{ tm * tn * tg_x, 1, 1 };
        const v1_tg: [3]u32 = .{ tg_x, 1, 1 };

        var v1 = try compileV1Bf16Gemm(allocator, &ctx, bm, bn, nsg, swz, cs.n, cs.k, x, w, y1.view);
        defer v1.deinit(allocator);

        var v2_res: nax_bf16.DispatchResult = undefined;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const ins = [_]qs.Tensor{ x, w };
            const outs = [_]qs.Tensor{y1.view};
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, v1_grid, v1_tg, null);
            v2_res = try nax_bf16.encodeBf16Dense(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = x, .w_in = w, .y_out = y2.view });
            try std.testing.expectEqual(core, v2_res.core);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const pairs = [_]harness.OutputPair{.{ .name = "y", .v1 = y1, .v2 = y2 }};
        try harness.verifyAllOutputsExact(&pairs, cs.label);

        // Independent CPU f64 oracle on both cores (`M=4` narrow_bm16 and `M=32` dense_bm64, N=64, K=2048).
        if (cs.n == 64 and cs.k == 2048 and (cs.m == 4 or cs.m == 32)) {
            const x_s = x.hostSlice(u16).?;
            const w_s = w.hostSlice(u16).?;
            const y2_s = y2.view.hostSlice(u16).?;
            const f32_u = std.math.ldexp(@as(f64, 1.0), -24);
            for (0..cs.m) |mi| {
                for (0..cs.n) |ni| {
                    var acc: f64 = 0.0;
                    var abs_acc: f64 = 0.0;
                    for (0..cs.k) |ki| {
                        const xv: f64 = @floatCast(harness.bf16BitsToF32(x_s[mi * cs.k + ki]));
                        const wv: f64 = @floatCast(harness.bf16BitsToF32(w_s[ni * cs.k + ki]));
                        acc += xv * wv;
                        abs_acc += @abs(xv * wv);
                    }
                    const got: f64 = @floatCast(harness.bf16BitsToF32(y2_s[mi * cs.n + ni]));
                    const bound = 0.5 * @max(bf16Ulp(acc), bf16Ulp(got)) + (@as(f64, @floatFromInt(cs.k + 4))) * f32_u * @max(abs_acc, 1.0);
                    try std.testing.expect(@abs(got - acc) <= bound);
                }
            }
        }

        // Core-math GPU mutant on `NaxBf16GemmCore` (`ple_proj` M=128, N=256 -> TN=4 tiles, kills 3/4 of output).
        if (cs.m == 128 and cs.n == 256 and cs.k == 2048) {
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "bf16_wrong_weight_n0",
                    .site_class = .indexing,
                    .needle = "auto tB = WeightLoader::make_tensor(b, n0, cols, K);",
                    .replacement = "auto tB = WeightLoader::make_tensor(b, 0, cols, K);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = cs.m * (cs.n / 2) }},
                .min_total_kills = cs.m * (cs.n / 2),
            }};
            try harness.runGpuMutantSuite(
                Bf16MutCtx,
                allocator,
                &ctx,
                "nax_bf16_gemm_nt_bm64",
                fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_fn,
                fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_msl,
                fusion_gen.nax_bf16_gemm_nt_bm64_bf16_metal_math_mode,
                &pairs,
                &muts,
                .{ .x = x, .w = w, .y_v2 = y2.view, .params = .{ .m_dim = cs.m, .n_dim = cs.n, .k_dim = cs.k }, .grid = v2_res.grid, .tg = v2_res.tg },
                dispatchBf16Mut,
            );
            std.debug.print("  [BF16 ORACLE+MUTANT] M=4/32 f64 oracle + M=128 N=256 GPU mutant PASS\n", .{});
        }

        if (run_timing and cs.time) {
            var warm_ms: f64 = 0.0;
            while (warm_ms < WARMUP_MIN_MS) {
                warm_ms += (try runBf16ArmUs(&ctx, false, &v1, x, w, y1.view, v1_grid, v1_tg)) / 1000.0;
                warm_ms += (try runBf16ArmUs(&ctx, true, &v1, x, w, y2.view, v1_grid, v1_tg)) / 1000.0;
            }
            var sv1: [harness.ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var sv2: [harness.ABBA_CALLS_PER_ARM]f64 = @splat(0.0);
            var si: usize = 0;
            for (0..harness.ABBA_ROUNDS) |_| {
                for (0..harness.ABBA_ITERS_PER_ROUND) |_| {
                    sv1[si] = try runBf16ArmUs(&ctx, false, &v1, x, w, y1.view, v1_grid, v1_tg);
                    sv2[si] = try runBf16ArmUs(&ctx, true, &v1, x, w, y2.view, v1_grid, v1_tg);
                    sv2[si + 1] = try runBf16ArmUs(&ctx, true, &v1, x, w, y2.view, v1_grid, v1_tg);
                    sv1[si + 1] = try runBf16ArmUs(&ctx, false, &v1, x, w, y1.view, v1_grid, v1_tg);
                    si += 2;
                }
            }
            _ = bf16_tracker.recordRow(@intCast(ci + 1), cs.label, v2_res.graph_name, harness.medianUs(&sv1), harness.medianUs(&sv2), 1.0);
            bf16_timed_count += 1;
        } else if (!run_timing) {
            std.debug.print("  [BF16 0-ULP] {s:<12} M={d:<5} N={d:<3} K={d:<4} -> {s} PASS\n", .{
                cs.label, cs.m, cs.n, cs.k, v2_res.graph_name,
            });
        }
        }
    }

    if (run_timing) {
        try lm_tracker.finish(lm_rows_checked, "lm_head_13rows");
        try bf16_tracker.finish(bf16_timed_count, "nax_bf16_dense_nt");
    }
}

test "gpu-bf16-lmhead-parity: 13 lm_head rows + BF16 dense NT 0-ULP parity + f64 oracles + GPU mutants" {
    try runGate(false);
}

test "gpu-bf16-lmhead-abba: 13 lm_head rows + BF16 dense NT 0-ULP + >=60ms warmup A/B/B/A speed gate" {
    try runGate(true);
}
