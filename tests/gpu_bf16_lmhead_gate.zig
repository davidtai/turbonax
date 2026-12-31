// SPDX-License-Identifier: Apache-2.0
//! Focused GPU Verification & Standard Speed Gate for PR #14 (13 served large-N `lm_head` GEMV rows).
//!
//! Uses shared `tests/gpu_gate_harness.zig` (`GuardedTensor`, `verifyAllOutputsExact`,
//! `runGpuMutantSuite`, `SpeedGate`) and single-owner domain bounds from `nax_int8.dispatch`.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const table = @import("generated_served_dispatch_table.zig");

const v1_hint8_gemv_src = @embedFile("ref/v1/w8a8/hint8_gemv.metal");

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
    gen: qmlx.custom_kernel.GeneratedKernel,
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
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = row.base_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = "",
        .atomic_outputs = false,
        .math_mode = toQsMathMode(row.math_mode),
    };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "BM", .value = .{ .int = @intCast(g.bm) } },
        .{ .name = "B_BLK", .value = .{ .int = @intCast(g.b_blk) } },
        .{ .name = "XT", .value = .{ .dtype = xt_dt } },
        .{ .name = "TY", .value = .{ .dtype = ty_dt } },
    };
    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs = [_]qs.Tensor{y_v1};
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
    errdefer gen.deinit(allocator);
    try std.testing.expectEqualStrings(row.pipeline, gen.fn_name_z);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, desc.math_mode);
    return .{ .gen = gen, .pso = pso };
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
    const facts: qs.op_contract.Facts(nax_int8.dispatch.GemvArg) = .init(.{
        .x_in = u.x_rot.facts(),
        .w_q = u.wq.facts(),
        .w_s = u.ws.facts(),
        .y_out = u.y_v2.facts(),
    });
    const v = try qs.op_contract.validate(&nax_int8.dispatch.GEMV_CONTRACT, .metal, &facts, {});
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    const root = nax_int8.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single;
    try enc.setTensorReadOnly(u.x_rot, comptime nax_int8.dispatch.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(u.wq, comptime nax_int8.dispatch.bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(u.ws, comptime nax_int8.dispatch.bufSlot(root, "w_s"));
    try enc.setTensor(u.y_v2, comptime nax_int8.dispatch.bufSlot(root, "y_out"));
    try enc.setValue(nax_int8.graphs.GemvParams, &u.params, comptime nax_int8.dispatch.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
    enc.end();
    _ = try cb.commitAndWait();
}

fn runGate(comptime run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    if (run_timing) try harness.initSpeedGate();
    var speed_done = false;
    defer if (run_timing and !speed_done) harness.unwindSpeedGate();

    // 1 GiB arena accommodates N=248320, K=2048 int8 weights (508 MB) + scales + dual f32 outputs.
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();

    var lm_gate: harness.SpeedGate = .{};

    // ── All 9 Served Large-N LM-head rows (N=248320, K=2048; f32 BM=9..12 retired) ──
    var lm_rows_checked: usize = 0;
    for (table.ROWS) |row| {
        if (row.family != .hint8_gemv) continue;
        const g = row.gemv orelse return error.MissingGemvSpec;
        if (row.shapes.len == 0 or row.shapes[0].n_dim < nax_int8.dispatch.LARGE_N_FAST1_THRESHOLD) continue;
        const v2_id = row.v2_graph orelse continue;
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
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs, sh.grid, sh.tg, null);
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
                var label_buf: [160]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "L{d} {s} BM={d} N={d}", .{ row.record_line, v2_id, g.bm, sh.n_dim }) catch v2_id;
                const GemvTimingCtx = struct {
                    ctx: *qs.Context,
                    v1: *const V1Compiled,
                    x_rot: qs.Tensor,
                    wq: qs.Tensor,
                    ws: qs.Tensor,
                    y_out: qs.Tensor,
                    v1_grid: [3]u32,
                    v1_tg: [3]u32,

                    fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        const ins = [_]qs.Tensor{ self.x_rot, self.wq, self.ws };
                        const outs = [_]qs.Tensor{self.y_out};
                        try qmlx.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, enc, self.v1.pso, self.v1.gen.shape_infos, &ins, &outs, self.v1_grid, self.v1_tg, null);
                    }
                    fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try nax_int8.encodeGemv(self.ctx.dev, &self.ctx.pipelines, enc, .{ .x_in = self.x_rot, .w_q = self.wq, .w_s = self.ws, .y_out = self.y_out });
                    }
                };
                const tctx: GemvTimingCtx = .{
                    .ctx = &ctx,
                    .v1 = &v1,
                    .x_rot = x_rot,
                    .wq = wq,
                    .ws = ws,
                    .y_out = y2.view,
                    .v1_grid = sh.grid,
                    .v1_tg = sh.tg,
                };
                const parity_bufs = [_]harness.ParityBuffer{harness.parityBuffer("y", y2.view)};
                _ = try harness.runStandardSpeedRow(allocator, &lm_gate, &ctx, label, &tctx, GemvTimingCtx.runOld, GemvTimingCtx.runNew, &parity_bufs, .{});
            } else {
                std.debug.print("  [LMHEAD 0-ULP] L{d:<3} {s:<24} BM={d:<2} TY={s:<7} N={d} K={d} -> {s} PASS\n", .{
                    row.record_line, row.base_name, g.bm, g.ty, sh.n_dim, sh.k_dim, v2_id,
                });
            }
            lm_rows_checked += 1;
        }
    }
    const EXPECTED_LM_HEAD_ROWS: usize = comptime blk: {
        @setEvalBranchQuota(200_000);
        var n: usize = 0;
        for (table.ROWS) |row| {
            if (row.family != .hint8_gemv) continue;
            if (row.v2_graph == null) continue;
            if (row.shapes.len == 0 or row.shapes[0].n_dim < nax_int8.dispatch.LARGE_N_FAST1_THRESHOLD) continue;
            n += row.shapes.len;
        }
        if (n != 9) @compileError("expected 9 served lm_head shapes in generated_served_dispatch_table");
        break :blk n;
    };
    try harness.expectVisitedShapes(EXPECTED_LM_HEAD_ROWS, lm_rows_checked);

    if (run_timing) {
        try lm_gate.finish(EXPECTED_LM_HEAD_ROWS, "lm_head_9rows");
        try harness.doneSpeedGate();
        speed_done = true;
    }
}

test "gpu-bf16-lmhead-parity: 9 served lm_head rows 0-ULP parity + f64 oracles + GPU mutants" {
    try runGate(false);
}

test "gpu-bf16-lmhead-parity: LM-head N=248320 BM in {1,4..16} BF16 matches f32ToBf16(F32) 0-ULP + prewarmGemvFc rt_jit == 0" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // 1 GiB arena accommodates N=248320, K=2048 weights (508 MB) + scales + per-BM BF16/F32 outputs.
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();

    const lm0 = nax_int8.dispatch.LM_HEAD_SHAPES[0];
    const N = lm0.n;
    const K = lm0.k;
    const nb = K / nax_int8.dispatch.ALIGN_GEMV_K;
    const n_i: i32 = @intCast(N);
    const k_i: i32 = @intCast(K);
    const nb_i: i32 = @intCast(nb);

    const wq = try arena.allocTensor(&.{ n_i, k_i }, .int8);
    const ws = try arena.allocTensor(&.{ nb_i, n_i }, .float32);
    fillDeterministicI8(wq.hostSlice(i8).?, 0x51A7_0001 + N);
    fillDeterministicPosF32(ws.hostSlice(f32).?, 0x51A7_0002 + K);

    // Fail-closed boundary refusal on prewarmGemvFc for unserved BM in {2, 3, 17} large-N BF16.
    for ([_]u32{ 2, 3, nax_int8.dispatch.MAX_COMPILED_BM + 1 }) |bad_m| {
        try std.testing.expectError(
            error.InvalidShape,
            nax_int8.prewarmGemvFc(ctx.dev, &ctx.pipelines, bad_m, N, K, .bfloat16),
        );
    }

    const served_bf16_cases = [_]struct { m: u32, graph_name: []const u8 }{
        .{ .m = 1, .graph_name = "nax_int8_gemv_i8_b256f_fast1_m1_bf16" },
        .{ .m = 4, .graph_name = "nax_int8_gemv_i8_b256f_fast1_m4_bf16" },
        .{ .m = 5, .graph_name = "nax_int8_gemv_i8_b256f_fast1_m5_bf16" },
        .{ .m = 6, .graph_name = "nax_int8_gemv_i8_b256f_fast1_m6_bf16" },
        .{ .m = 7, .graph_name = "nax_int8_gemv_i8_b256f_m7_bf16" },
        .{ .m = 8, .graph_name = "nax_int8_gemv_i8_b256f_m8_bf16" },
        .{ .m = 9, .graph_name = "nax_int8_gemv_i8_b256f_m9_bf16" },
        .{ .m = 10, .graph_name = "nax_int8_gemv_i8_b256f_m10_bf16" },
        .{ .m = 11, .graph_name = "nax_int8_gemv_i8_b256f_m11_bf16" },
        .{ .m = 12, .graph_name = "nax_int8_gemv_i8_b256f_m12_bf16" },
        .{ .m = 13, .graph_name = "nax_int8_gemv_i8_b256f_m13_bf16" },
        .{ .m = 14, .graph_name = "nax_int8_gemv_i8_b256f_m14_bf16" },
        .{ .m = 15, .graph_name = "nax_int8_gemv_i8_b256f_m15_bf16" },
        .{ .m = 16, .graph_name = "nax_int8_gemv_i8_b256f_m16_bf16" },
    };

    for (served_bf16_cases) |sc| {
        const m: u32 = sc.m;
        const m_i: i32 = @intCast(m);
        const expected_bn: u32 = if (m <= nax_int8.dispatch.FAST1_MAX_BM) nax_int8.dispatch.GEMV_FAST1_BN else nax_int8.dispatch.GEMV_BN;
        const expected_grid: [3]u32 = .{ (N + expected_bn - 1) / expected_bn, 1, 1 };
        const expected_tg: [3]u32 = .{ nax_int8.dispatch.SIMD_WIDTH, nax_int8.dispatch.GEMV_NSG, 1 };

        const x_rot = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
        const y_f32 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .float32, false);
        const y_bf16 = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, true);
        const y_bf16_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, n_i }, .bfloat16, false);

        harness.fillDeterministicBf16(x_rot.hostSlice(u16).?, 0x51A7_1000 + @as(u64, m) * 131, 0.75);

        // 1. Fail-closed before prewarm: encodeGemvFc returns PipelineNotPrepared.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.PipelineNotPrepared,
                nax_int8.encodeGemvFc(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_rot,
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = y_bf16_fc.view,
                }),
            );
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 2. Unspecialized encodeGemv: run NaxStoreF32 oracle and NaxStoreBf16 target.
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            // The F32 head serves at most 8 rows per launch.
            var row: u32 = 0;
            while (row < m) {
                const cnt = @min(nax_int8.dispatch.MAX_COMPILED_F32_BM, m - row);
                const res_f32 = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = try x_rot.sliceDim0(row, cnt),
                    .w_q = wq,
                    .w_s = ws,
                    .y_out = try y_f32.view.sliceDim0(row, cnt),
                });
                try std.testing.expectEqual(expected_tg, res_f32.tg);
                row += cnt;
            }

            const res_bf16 = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_rot,
                .w_q = wq,
                .w_s = ws,
                .y_out = y_bf16.view,
            });
            try std.testing.expectEqualStrings(sc.graph_name, res_bf16.graph_name);
            try std.testing.expectEqual(expected_grid, res_bf16.grid);
            try std.testing.expectEqual(expected_tg, res_bf16.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try harness.assertGuardTailUntouched(y_f32);
        try harness.assertGuardTailUntouched(y_bf16);

        const f32_vals = y_f32.view.hostSlice(f32).?;
        const bf16_vals = y_bf16.view.hostSlice(u16).?;
        try std.testing.expectEqual(f32_vals.len, bf16_vals.len);
        var diffs_unspec: usize = 0;
        for (f32_vals, bf16_vals) |fv, bv| {
            if (harness.f32ToBf16Bits(fv) != bv) diffs_unspec += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), diffs_unspec);

        // 3. Load-time prewarm + request-path encodeGemvFc with rt_jit == 0 & 0-ULP parity.
        const count_before_prewarm = ctx.pipelines.count();
        const pso_fc = try nax_int8.prewarmGemvFc(ctx.dev, &ctx.pipelines, m, N, K, .bfloat16);
        const count_after_prewarm = ctx.pipelines.count();
        try std.testing.expectEqual(count_before_prewarm + 1, count_after_prewarm);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const res_fc = try nax_int8.encodeGemvFc(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_rot,
                .w_q = wq,
                .w_s = ws,
                .y_out = y_bf16_fc.view,
            });
            try std.testing.expectEqualStrings(sc.graph_name, res_fc.graph_name);
            try std.testing.expectEqual(expected_grid, res_fc.grid);
            try std.testing.expectEqual(expected_tg, res_fc.tg);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Zero request-time compilation (`rt_jit == 0`).
        try std.testing.expectEqual(count_after_prewarm, ctx.pipelines.count());
        try harness.assertGuardTailUntouched(y_bf16_fc);

        const bf16_fc_vals = y_bf16_fc.view.hostSlice(u16).?;
        try std.testing.expectEqual(bf16_vals.len, bf16_fc_vals.len);
        var diffs_fc: usize = 0;
        for (bf16_vals, bf16_fc_vals) |b0, b1| {
            if (b0 != b1) diffs_fc += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), diffs_fc);

        std.debug.print("  [LMHEAD BF16 0-ULP+FC] BM={d} N={d} K={d} -> {s} (BN={d}, max_tg_threads={d}, rt_jit=0) PASS\n", .{
            m, N, K, sc.graph_name, expected_bn, pso_fc.max_tg_threads,
        });
    }
}

test "gpu-bf16-lmhead-abba: 9 served lm_head rows 0-ULP + standard speed gate" {
    try runGate(true);
}
