// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, CPU Oracle, Kernel-Code Mutants & Paired A/B/B/A Speed Gate for
//! `DenseInt8NarrowRfCore` (`src/w8a8/hint8_nax_narrow.metal`, `IS_BLOCK == 0`, `NARROW_OP in {1, 3}`).
//!
//! Covers all 18 Inkling 2 Mini narrow-RF graphs (single-input BN=64/32/128, BM=16/32/64,
//! BF16/F16/F32, and Multi-3 combined QKV) with 0-ULP parity vs live v1 Metal source,
//! signed int8 extreme & edge-scale tests, 4 compiled GPU kernel mutants, and paired A/B/B/A timing.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");

const nrf = dense.narrow_rf_dispatch;
const v1_narrow_src = @embedFile("v1_hint8_nax_narrow_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

fn fillI8(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(i8).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        slot.* = @bitCast(@as(u8, @truncate(r >> 56)));
    }
}

fn fillI8AllNeg128(t: qs.Tensor) void {
    @memset(t.hostSlice(i8).?, -128);
}

fn fillF32Scales(t: qs.Tensor, seed: u64, signed_mix: bool) void {
    const s = t.hostSlice(f32).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const mag: f32 = 0.001 + (u / 65535.0) * 0.03;
        slot.* = if (signed_mix and ((r >> 16) & 1) == 1) -mag else mag;
    }
}

fn rawBytes(t: qs.Tensor) []const u8 {
    return switch (t.dtype) {
        .bfloat16, .float16 => std.mem.sliceAsBytes(t.hostSlice(u16).?),
        .float32 => std.mem.sliceAsBytes(t.hostSlice(f32).?),
        .int8 => std.mem.sliceAsBytes(t.hostSlice(i8).?),
        else => unreachable,
    };
}

fn expectBitExact(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    const ba = rawBytes(a);
    const bb = rawBytes(b);
    if (!std.mem.eql(u8, ba, bb)) {
        var first_diff: usize = 0;
        while (first_diff < ba.len and ba[first_diff] == bb[first_diff]) : (first_diff += 1) {}
        std.debug.print("FAIL bit-exact {s}: first byte diff at {d}/{d} (v1=0x{x:0>2} v2=0x{x:0>2})\n", .{
            label, first_diff, ba.len, ba[first_diff], bb[first_diff],
        });
        return error.ParityMismatch;
    }
}

fn expectNotEqualBytes(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    if (std.mem.eql(u8, rawBytes(a), rawBytes(b))) {
        std.debug.print("FAIL mutant survived: {s}\n", .{label});
        return error.MutantSurvived;
    }
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @intCast((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF +% lsb);
    return @intCast(rounded >> 16);
}

fn checkCpuOracleSingle(
    label: []const u8,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    got: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const xq_s = xq.hostSlice(i8).?;
    const wq_s = wq.hostSlice(i8).?;
    const xs_s = xs.hostSlice(f32).?;
    const ws_s = ws.hostSlice(f32).?;
    for (0..m) |mi| {
        const xsv = xs_s[mi];
        for (0..n) |ni| {
            var acc: i32 = 0;
            const x_row = xq_s[mi * k .. (mi + 1) * k];
            const w_row = wq_s[ni * k .. (ni + 1) * k];
            for (0..k) |ki| {
                acc += @as(i32, x_row[ki]) * @as(i32, w_row[ki]);
            }
            const val: f32 = (@as(f32, @floatFromInt(acc)) * xsv) * ws_s[ni];
            switch (got.dtype) {
                .bfloat16 => {
                    const exp = f32ToBf16Rne(val);
                    const g = got.hostSlice(u16).?[mi * n + ni];
                    if (exp != g) {
                        std.debug.print("FAIL oracle {s} ({d},{d}): exp=0x{x:0>4} got=0x{x:0>4}\n", .{ label, mi, ni, exp, g });
                        return error.OracleMismatch;
                    }
                },
                .float16 => {
                    const exp: u16 = @bitCast(@as(f16, @floatCast(val)));
                    const g = got.hostSlice(u16).?[mi * n + ni];
                    if (exp != g) {
                        std.debug.print("FAIL oracle {s} ({d},{d}): exp=0x{x:0>4} got=0x{x:0>4}\n", .{ label, mi, ni, exp, g });
                        return error.OracleMismatch;
                    }
                },
                .float32 => {
                    const exp: u32 = @bitCast(val);
                    const g: u32 = @bitCast(got.hostSlice(f32).?[mi * n + ni]);
                    if (exp != g) {
                        std.debug.print("FAIL oracle {s} ({d},{d}): exp=0x{x:0>8} got=0x{x:0>8}\n", .{ label, mi, ni, exp, g });
                        return error.OracleMismatch;
                    }
                },
                else => unreachable,
            }
        }
    }
}

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1NarrowRf(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    multi3: bool,
    bm: u32,
    bn: u32,
    eff_nsg: u32,
    out_dt: qs.DType,
    n0_end: u32,
    n1_end: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const op: u32 = if (multi3) 3 else 1;
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define NARROW_OP {d}\n#define IS_BLOCK 0\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
        .{ op, bm, bn, eff_nsg },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_narrow_src });
    defer allocator.free(src_full);

    var name_buf: [128]u8 = undefined;
    const kern_name = if (multi3)
        try std.fmt.bufPrint(&name_buf, "v1_narrow_rf_m3_bm{d}_bn{d}_sg{d}_n0{d}_n1{d}", .{ bm, bn, eff_nsg, n0_end, n1_end })
    else
        try std.fmt.bufPrint(&name_buf, "v1_narrow_rf_bm{d}_bn{d}_sg{d}", .{ bm, bn, eff_nsg });

    const in_single = [_][]const u8{ "xq", "wq", "xs", "ws" };
    const in_m3 = [_][]const u8{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kern_name,
        .input_names = if (multi3) &in_m3 else &in_single,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs_single = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = out_dt } },
    };
    const targs_m3 = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "N0", .value = .{ .int = @intCast(n0_end) } },
        .{ .name = "N01", .value = .{ .int = @intCast(n1_end) } },
        .{ .name = "T", .value = .{ .dtype = out_dt } },
    };
    var gen = try qmlx.custom_kernel.generateSource(
        allocator,
        desc,
        inputs,
        outputs,
        if (multi3) &targs_m3 else &targs_single,
    );
    errdefer gen.deinit(allocator);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn findTableRow(multi3: bool, bm: u32, bn: nrf.NarrowRfBn, nsg: nrf.NarrowRfNsg, out_dt: qs.DType) ?usize {
    const eff_nsg: nrf.NarrowRfNsg = if (bm == 64 and bn == .bn128) .sg4 else nsg;
    for (nrf.NARROW_RF_TABLE, 0..) |row, i| {
        if (row.multi3 == multi3 and row.bm == bm and row.bn == bn and row.nsg == eff_nsg and row.out_dtype == out_dt) return i;
    }
    return null;
}

const FillKind = enum { random, all_neg128, edge_scales };

fn runSingleCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    bn: nrf.NarrowRfBn,
    nsg: nrf.NarrowRfNsg,
    out_dt: qs.DType,
    seed: u64,
    fill: FillKind,
    check_oracle: bool,
    speed_gate: ?*harness.SpeedGate,
    speed_cfg: harness.GateConfig,
) !usize {
    const bm = nrf.selectNarrowBm(m);
    const bn_u = nrf.bnValue(bn);
    const eff_nsg = nrf.effectiveNsg(bm, bn, nsg);
    const ridx = findTableRow(false, bm, bn, nsg, out_dt) orelse return error.RowNotFound;
    const bundle = nrf.NARROW_RF_TABLE[ridx].bundle;

    try arena.reset();
    const xq = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const xs = try arena.allocTensor(&.{@intCast(m)}, .float32);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, out_dt);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, out_dt);

    switch (fill) {
        .random => {
            fillI8(xq, seed);
            fillI8(wq, seed + 1);
            fillF32Scales(xs, seed + 2, false);
            fillF32Scales(ws, seed + 3, false);
        },
        .all_neg128 => {
            fillI8AllNeg128(xq);
            fillI8AllNeg128(wq);
            for (xs.hostSlice(f32).?) |*s| s.* = 1.0 / 1024.0;
            for (ws.hostSlice(f32).?) |*s| s.* = 1.0 / 1024.0;
        },
        .edge_scales => {
            fillI8(xq, seed);
            fillI8(wq, seed + 1);
            fillF32Scales(xs, seed + 2, true);
            fillF32Scales(ws, seed + 3, true);
            const xss = xs.hostSlice(f32).?;
            const wss = ws.hostSlice(f32).?;
            if (xss.len >= 4) {
                xss[0] = -0.0;
                xss[1] = 1e-18;
                xss[2] = 1e4;
                xss[3] = -1e-6;
            }
            if (wss.len >= 4) {
                wss[0] = -0.0;
                wss[1] = 1e-18;
                wss[2] = 1e2;
                wss[3] = -0.5;
            }
        },
    }
    @memset(@constCast(rawBytes(y1)), 0xA5);
    @memset(@constCast(rawBytes(y2)), 0x5A);

    const ins = [_]qs.Tensor{ xq, wq, xs, ws };
    const outs1 = [_]qs.Tensor{y1};
    var v1 = try compileV1NarrowRf(allocator, ctx, false, bm, bn_u, eff_nsg, out_dt, 0, 0, &ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = nrf.narrowRfGridTgs(m, n, bm, bn_u);
    const tg_x = eff_nsg * 32;
    const grid_th: [3]u32 = .{ tgs * tg_x, 1, 1 };
    const tg_th: [3]u32 = .{ tg_x, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, grid_th, tg_th, null);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const spec: nrf.DenseNarrowRfSpec = .{
        .xq = xq,
        .wq = wq,
        .xs = xs,
        .ws = ws,
        .y = y2,
        .bn = bn,
        .nsg = nsg,
    };
    const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nrf.encodeDenseNarrowRfWithPso(ctx.dev, &enc, pso_v2, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try expectBitExact(label, y1, y2);
    if (check_oracle) {
        try checkCpuOracleSingle(label, xq, wq, xs, ws, y2, m, n, k);
    }

    if (speed_gate) |sg| {
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [4]qs.Tensor,
            spec: nrf.DenseNarrowRfSpec,
            grid_th: [3]u32,
            tg_th: [3]u32,

            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try nrf.encodeDenseNarrowRfWithPso(a.ctx.dev, enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("narrow_rf.y", y2)};
        _ = try harness.runStandardSpeedRow(
            allocator,
            sg,
            ctx,
            label,
            Arm{
                .ctx = ctx,
                .v1 = &v1,
                .pso_v2 = pso_v2,
                .ins = ins,
                .spec = spec,
                .grid_th = grid_th,
                .tg_th = tg_th,
            },
            Arm.encOld,
            Arm.encNew,
            &pbufs,
            speed_cfg,
        );
    }
    return ridx;
}

fn runMulti3Case(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    n0_end: u32,
    n1_end: u32,
    seed: u64,
    speed_gate: ?*harness.SpeedGate,
    speed_cfg: harness.GateConfig,
) !usize {
    const bm = nrf.selectNarrowBm(m);
    const ridx = findTableRow(true, bm, .bn64, .sg4, .bfloat16) orelse return error.RowNotFound;
    const bundle = nrf.NARROW_RF_TABLE[ridx].bundle;

    try arena.reset();
    const xq0 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const xs0 = try arena.allocTensor(&.{@intCast(m)}, .float32);
    const xq1 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const xs1 = try arena.allocTensor(&.{@intCast(m)}, .float32);
    const xq2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const xs2 = try arena.allocTensor(&.{@intCast(m)}, .float32);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);

    fillI8(xq0, seed);
    fillF32Scales(xs0, seed + 1, false);
    fillI8(xq1, seed + 2);
    fillF32Scales(xs1, seed + 3, false);
    fillI8(xq2, seed + 4);
    fillF32Scales(xs2, seed + 5, false);
    fillI8(wq, seed + 6);
    fillF32Scales(ws, seed + 7, false);
    @memset(@constCast(rawBytes(y1)), 0xA5);
    @memset(@constCast(rawBytes(y2)), 0x5A);

    const ins = [_]qs.Tensor{ xq0, xs0, xq1, xs1, xq2, xs2, wq, ws };
    const outs1 = [_]qs.Tensor{y1};
    var v1 = try compileV1NarrowRf(allocator, ctx, true, bm, 64, 4, .bfloat16, n0_end, n1_end, &ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = nrf.narrowRfGridTgs(m, n, bm, 64);
    const tg_x: u32 = 128;
    const grid_th: [3]u32 = .{ tgs * tg_x, 1, 1 };
    const tg_th: [3]u32 = .{ tg_x, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, grid_th, tg_th, null);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const spec: nrf.DenseNarrowRfMulti3Spec = .{
        .xq0 = xq0,
        .xs0 = xs0,
        .xq1 = xq1,
        .xs1 = xs1,
        .xq2 = xq2,
        .xs2 = xs2,
        .wq = wq,
        .ws = ws,
        .y = y2,
        .n0_end = n0_end,
        .n1_end = n1_end,
    };
    const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nrf.encodeDenseNarrowRfMulti3WithPso(ctx.dev, &enc, pso_v2, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try expectBitExact(label, y1, y2);

    if (speed_gate) |sg| {
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [8]qs.Tensor,
            spec: nrf.DenseNarrowRfMulti3Spec,
            grid_th: [3]u32,
            tg_th: [3]u32,

            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try nrf.encodeDenseNarrowRfMulti3WithPso(a.ctx.dev, enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("narrow_rf_m3.y", y2)};
        _ = try harness.runStandardSpeedRow(
            allocator,
            sg,
            ctx,
            label,
            Arm{
                .ctx = ctx,
                .v1 = &v1,
                .pso_v2 = pso_v2,
                .ins = ins,
                .spec = spec,
                .grid_th = grid_th,
                .tg_th = tg_th,
            },
            Arm.encOld,
            Arm.encNew,
            &pbufs,
            speed_cfg,
        );
    }
    return ridx;
}

test "gpu-narrow-rf-parity: all 18 graphs 0-ULP + CPU oracle + boundary/extremes + 4 GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    var covered: [nrf.NARROW_RF_TABLE.len]bool = @splat(false);

    // 1. Cover all 15 single-input graphs (including edge M, unaligned BN=128 N=6592, and CPU oracle)
    const SingleCase = struct {
        label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        bn: nrf.NarrowRfBn,
        nsg: nrf.NarrowRfNsg,
        out_dt: qs.DType,
        oracle: bool = false,
    };
    const single_cases = [_]SingleCase{
        // Primary served BN=64 NSG=4 (BM=16, 32, 64) x {bf16, f16, f32}
        .{ .label = "nrf_16x64_sg4_bf16_m11", .m = 11, .n = 320, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_16x64_sg4_f16_m15", .m = 15, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float16, .oracle = true },
        .{ .label = "nrf_16x64_sg4_f32_m16", .m = 16, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float32, .oracle = true },
        .{ .label = "nrf_32x64_sg4_bf16_m25", .m = 25, .n = 320, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_32x64_sg4_f16_m32", .m = 32, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float16, .oracle = true },
        .{ .label = "nrf_32x64_sg4_f32_m17", .m = 17, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float32, .oracle = true },
        .{ .label = "nrf_64x64_sg4_bf16_m49", .m = 49, .n = 320, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_64x64_sg4_f16_m64", .m = 64, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float16, .oracle = true },
        .{ .label = "nrf_64x64_sg4_f32_m33", .m = 33, .n = 256, .k = 512, .bn = .bn64, .nsg = .sg4, .out_dt = .float32, .oracle = true },
        // DFlash2 BN=32 NSG=2
        .{ .label = "nrf_16x32_sg2_bf16_m9", .m = 9, .n = 192, .k = 512, .bn = .bn32, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_32x32_sg2_bf16_m24", .m = 24, .n = 192, .k = 512, .bn = .bn32, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_64x32_sg2_bf16_m48", .m = 48, .n = 192, .k = 512, .bn = .bn32, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
        // DFlash2 BN=128 (NSG=2 for BM=16/32, promoted to NSG=4 for BM=64; includes N%128==64 tail!)
        .{ .label = "nrf_16x128_sg2_bf16_m13", .m = 13, .n = 256, .k = 512, .bn = .bn128, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_32x128_sg2_bf16_m24_tail", .m = 24, .n = 320, .k = 512, .bn = .bn128, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
        .{ .label = "nrf_64x128_sg4_bf16_m48_tail", .m = 48, .n = 320, .k = 512, .bn = .bn128, .nsg = .sg2, .out_dt = .bfloat16, .oracle = true },
    };

    for (single_cases, 0..) |tc, i| {
        const ridx = try runSingleCase(allocator, &ctx, &arena, tc.label, tc.m, tc.n, tc.k, tc.bn, tc.nsg, tc.out_dt, 0x9100 + i * 17, .random, tc.oracle, null, .{});
        covered[ridx] = true;
    }

    // 2. Cover all 3 Multi-3 combined QKV graphs (BM=16, 32, 64)
    for ([_]struct { label: []const u8, m: u32, n: u32, n0: u32, n1: u32 }{
        .{ .label = "nrf_m3_16x64_m12", .m = 12, .n = 8640, .n0 = 1024, .n1 = 2048 },
        .{ .label = "nrf_m3_32x64_m24", .m = 24, .n = 8640, .n0 = 1024, .n1 = 2048 },
        .{ .label = "nrf_m3_64x64_m48", .m = 48, .n = 8640, .n0 = 1024, .n1 = 2048 },
    }, 0..) |tc, i| {
        const ridx = try runMulti3Case(allocator, &ctx, &arena, tc.label, tc.m, tc.n, 2304, tc.n0, tc.n1, 0x9400 + i * 29, null, .{});
        covered[ridx] = true;
    }

    for (covered, 0..) |hit, i| {
        if (!hit) {
            std.debug.print("FAIL uncovered NARROW_RF_TABLE row {d} ({s})\n", .{
                i, dense.common.graphNameFromBundle(nrf.NARROW_RF_TABLE[i].bundle),
            });
            return error.UncoveredGraphRow;
        }
    }

    // 3. Real Inkling 2 Mini shapes, M=1..64 boundaries, K=65536 all-neg128 extremes, and edge scales (-0.0, tiny, huge, negative)
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m1_ink2_w6", 1, 8640, 2304, .bn64, .sg4, .bfloat16, 0x9701, .random, false, null, .{});
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m32_ink2_q4_bn128_tail", 32, 6592, 2304, .bn128, .sg2, .bfloat16, 0x9702, .random, false, null, .{});
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m16_k65536_all_neg128", 16, 128, 65536, .bn64, .sg4, .bfloat16, 0x9703, .all_neg128, false, null, .{});
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m32_k65536_all_neg128", 32, 128, 65536, .bn64, .sg4, .float32, 0x9704, .all_neg128, false, null, .{});
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m16_edge_scales", 16, 256, 512, .bn64, .sg4, .bfloat16, 0x9705, .edge_scales, false, null, .{});
    _ = try runSingleCase(allocator, &ctx, &arena, "nrf_m32_edge_scales", 32, 256, 512, .bn64, .sg4, .bfloat16, 0x9706, .edge_scales, false, null, .{});

    // 4. Four compiled GPU kernel-code mutants (proving tests catch real arithmetic/reduction/routing bugs)
    {
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();
        const empty_fc: qs.FnConstants = .{};

        // Mutant 1 & 2: BM=16 single-input (scale bug + SG-reduction bug)
        try arena.reset();
        const xq = try arena.allocTensor(&.{ 12, 512 }, .int8);
        const wq = try arena.allocTensor(&.{ 256, 512 }, .int8);
        const xs = try arena.allocTensor(&.{12}, .float32);
        const ws = try arena.allocTensor(&.{256}, .float32);
        const y_ok = try arena.allocTensor(&.{ 12, 256 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 12, 256 }, .bfloat16);
        fillI8(xq, 0xA101);
        fillI8(wq, 0xA102);
        fillF32Scales(xs, 0xA103, false);
        fillF32Scales(ws, 0xA104, false);
        const sp16: nrf.DenseNarrowRfSpec = .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y_ok, .bn = .bn64, .nsg = .sg4 };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRf(ctx.dev, &ctx.pipelines, &enc, sp16);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const b16 = nrf.lookupBundle(false, 16, .bn64, .sg4, .bfloat16).?;
        const pso_m1 = try harness.compileMutatedMslWithCache(allocator, ctx.dev, &mut_cache, b16.fn_name_z, b16.msl_source.?, b16.math_mode, &empty_fc, .{
            .name = "narrow_rf_bm16_scale",
            .site_class = .sign_or_scale,
            .needle =
            \\            if (over) {
            \\                TNX_FOR_HELD(ct_c, idx_, row_, col_) {
            \\                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
            \\                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
            \\                    }
            \\                }
            \\            } else if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
            \\                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_);
            ,
            .replacement =
            \\            if (over) {
            \\                TNX_FOR_HELD(ct_c, idx_, row_, col_) {
            \\                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
            \\                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
            \\                    }
            \\                }
            \\            } else if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
            \\                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_) + 1.0f;
            ,
        });
        var sp16_m = sp16;
        sp16_m.y = y_mut;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRfWithPso(ctx.dev, &enc, pso_m1, sp16_m);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("narrow_rf_bm16_scale_mutant", y_ok, y_mut);

        const pso_m2 = try harness.compileMutatedMslWithCache(allocator, ctx.dev, &mut_cache, b16.fn_name_z, b16.msl_source.?, b16.math_mode, &empty_fc, .{
            .name = "narrow_rf_bm16_sg_red",
            .site_class = .sign_or_scale,
            .needle = "ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];",
            .replacement = "ct_c[idx_] += 0;",
        });
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRfWithPso(ctx.dev, &enc, pso_m2, sp16_m);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("narrow_rf_bm16_sg_red_mutant", y_ok, y_mut);

        // Mutant 3: BM=32 full-tile cooperative store bug
        try arena.reset();
        const xq32 = try arena.allocTensor(&.{ 32, 512 }, .int8);
        const wq32 = try arena.allocTensor(&.{ 256, 512 }, .int8);
        const xs32 = try arena.allocTensor(&.{32}, .float32);
        const ws32 = try arena.allocTensor(&.{256}, .float32);
        const y32_ok = try arena.allocTensor(&.{ 32, 256 }, .bfloat16);
        const y32_mut = try arena.allocTensor(&.{ 32, 256 }, .bfloat16);
        fillI8(xq32, 0xA201);
        fillI8(wq32, 0xA202);
        fillF32Scales(xs32, 0xA203, false);
        fillF32Scales(ws32, 0xA204, false);
        const sp32: nrf.DenseNarrowRfSpec = .{ .xq = xq32, .wq = wq32, .xs = xs32, .ws = ws32, .y = y32_ok, .bn = .bn64, .nsg = .sg4 };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRf(ctx.dev, &ctx.pipelines, &enc, sp32);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const b32 = nrf.lookupBundle(false, 32, .bn64, .sg4, .bfloat16).?;
        const pso_m3 = try harness.compileMutatedMslWithCache(allocator, ctx.dev, &mut_cache, b32.fn_name_z, b32.msl_source.?, b32.math_mode, &empty_fc, .{
            .name = "narrow_rf_bm32_full_store",
            .site_class = .sign_or_scale,
            .needle =
            \\                if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_));
            ,
            .replacement =
            \\                if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_) + 1.0f);
            ,
        });
        var sp32_m = sp32;
        sp32_m.y = y32_mut;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRfWithPso(ctx.dev, &enc, pso_m3, sp32_m);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("narrow_rf_bm32_full_store_mutant", y32_ok, y32_mut);

        // Mutant 4: Multi-3 segment selection mutant
        try arena.reset();
        const mq0 = try arena.allocTensor(&.{ 12, 512 }, .int8);
        const ms0 = try arena.allocTensor(&.{12}, .float32);
        const mq1 = try arena.allocTensor(&.{ 12, 512 }, .int8);
        const ms1 = try arena.allocTensor(&.{12}, .float32);
        const mq2 = try arena.allocTensor(&.{ 12, 512 }, .int8);
        const ms2 = try arena.allocTensor(&.{12}, .float32);
        const mwq = try arena.allocTensor(&.{ 384, 512 }, .int8);
        const mws = try arena.allocTensor(&.{384}, .float32);
        const my_ok = try arena.allocTensor(&.{ 12, 384 }, .bfloat16);
        const my_mut = try arena.allocTensor(&.{ 12, 384 }, .bfloat16);
        fillI8(mq0, 0xA301);
        fillF32Scales(ms0, 0xA302, false);
        fillI8(mq1, 0xA303);
        fillF32Scales(ms1, 0xA304, false);
        fillI8(mq2, 0xA305);
        fillF32Scales(ms2, 0xA306, false);
        fillI8(mwq, 0xA307);
        fillF32Scales(mws, 0xA308, false);
        const spm3: nrf.DenseNarrowRfMulti3Spec = .{
            .xq0 = mq0,
            .xs0 = ms0,
            .xq1 = mq1,
            .xs1 = ms1,
            .xq2 = mq2,
            .xs2 = ms2,
            .wq = mwq,
            .ws = mws,
            .y = my_ok,
            .n0_end = 128,
            .n1_end = 256,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRfMulti3(ctx.dev, &ctx.pipelines, &enc, spm3);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const bm3 = nrf.lookupBundle(true, 16, .bn64, .sg4, .bfloat16).?;
        const pso_m4 = try harness.compileMutatedMslWithCache(allocator, ctx.dev, &mut_cache, bm3.fn_name_z, bm3.msl_source.?, bm3.math_mode, &empty_fc, .{
            .name = "narrow_rf_m3_seg_select",
            .site_class = .sign_or_scale,
            .needle = "return (n0 < n0_end) ? 0 : ((n0 < n1_end) ? 1 : 2);",
            .replacement = "return 0;",
        });
        var spm3_m = spm3;
        spm3_m.y = my_mut;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRfMulti3WithPso(ctx.dev, &enc, pso_m4, spm3_m);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("narrow_rf_m3_seg_select_mutant", my_ok, my_mut);
    }

    std.debug.print("[NARROW-RF-PARITY] 18/18 graphs + CPU oracle + M=1..64 + K=65536 extremes + edge scales + 4/4 mutants PASS\n", .{});
}

test "gpu-narrow-rf-abba: Inkling 2 served shapes paired A/B/B/A speed gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const SingleSpeedRow = struct {
        label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        bn: nrf.NarrowRfBn = .bn64,
        nsg: nrf.NarrowRfNsg = .sg4,
        out_dt: qs.DType = .bfloat16,
        rounds: usize = 11,
        min_cb_ns: f64 = 2_000_000.0,
        max_noise_retries: usize = 3,
    };

    const single_rows = [_]SingleSpeedRow{
        // Inkling 2 Mini served trunk (INKLING2_HINT8_PRESET=int8: NARROW_MIN_M=9, NARROW_MAX_M=32/64)
        .{ .label = "ink2_w6_9x8640x2304_16x64", .m = 9, .n = 8640, .k = 2304 },
        .{ .label = "ink2_w6_16x8640x2304_16x64", .m = 16, .n = 8640, .k = 2304 },
        .{ .label = "ink2_w6_24x8640x2304_32x64", .m = 24, .n = 8640, .k = 2304 },
        .{ .label = "ink2_w6_32x8640x2304_32x64", .m = 32, .n = 8640, .k = 2304 },
        .{ .label = "ink2_w6_48x8640x2304_64x64", .m = 48, .n = 8640, .k = 2304 },
        .{ .label = "ink2_w6_64x8640x2304_64x64", .m = 64, .n = 8640, .k = 2304 },
        .{ .label = "ink2_q4_16x6592x2304_16x64", .m = 16, .n = 6592, .k = 2304 },
        .{ .label = "ink2_q4_32x6592x2304_32x64", .m = 32, .n = 6592, .k = 2304 },
        .{ .label = "ink2_o_16x2304x3072_16x64", .m = 16, .n = 2304, .k = 3072 },
        .{ .label = "ink2_o_32x2304x3072_32x64", .m = 32, .n = 2304, .k = 3072 },
        // Inkling 2 Mini LM head (LM_HEAD=cached, M=9..32)
        .{ .label = "ink2_lmhead_16x201024x2304_16x64", .m = 16, .n = 201024, .k = 2304, .rounds = 11, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 },
        .{ .label = "ink2_lmhead_32x201024x2304_32x64", .m = 32, .n = 201024, .k = 2304, .rounds = 11, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 },
        // DFlash2 batched RF narrow (BN=32 NSG=2, BN=128 NSG=2/4)
        .{ .label = "ink2_df_24x2304x2304_32x32_sg2", .m = 24, .n = 2304, .k = 2304, .bn = .bn32, .nsg = .sg2 },
        .{ .label = "ink2_df_48x2304x2304_64x32_sg2", .m = 48, .n = 2304, .k = 2304, .bn = .bn32, .nsg = .sg2 },
        .{ .label = "ink2_df_24x8640x2304_32x128_sg2", .m = 24, .n = 8640, .k = 2304, .bn = .bn128, .nsg = .sg2 },
        .{ .label = "ink2_df_48x8640x2304_64x128_sg4", .m = 48, .n = 8640, .k = 2304, .bn = .bn128, .nsg = .sg2 },
    };

    const M3SpeedRow = struct {
        label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        n0_end: u32,
        n1_end: u32,
    };
    const m3_rows = [_]M3SpeedRow{
        .{ .label = "ink2_qkv_m3_16x8640x2304_16x64", .m = 16, .n = 8640, .k = 2304, .n0_end = 1024, .n1_end = 2048 },
        .{ .label = "ink2_qkv_m3_32x8640x2304_32x64", .m = 32, .n = 8640, .k = 2304, .n0_end = 1024, .n1_end = 2048 },
    };

    var gate: harness.SpeedGate = .{};
    for (single_rows, 0..) |r, i| {
        _ = try runSingleCase(
            allocator,
            &ctx,
            &arena,
            r.label,
            r.m,
            r.n,
            r.k,
            r.bn,
            r.nsg,
            r.out_dt,
            0xB100 + i * 23,
            .random,
            false,
            &gate,
            .{ .rounds = r.rounds, .min_cb_ns = r.min_cb_ns, .max_noise_retries = r.max_noise_retries },
        );
    }
    for (m3_rows, 0..) |r, i| {
        _ = try runMulti3Case(
            allocator,
            &ctx,
            &arena,
            r.label,
            r.m,
            r.n,
            r.k,
            r.n0_end,
            r.n1_end,
            0xB400 + i * 23,
            &gate,
            .{ .rounds = 11, .min_cb_ns = 2_000_000.0, .max_noise_retries = 3 },
        );
    }
    try gate.finish(single_rows.len + m3_rows.len, "narrow_rf");
    try harness.doneSpeedGate();
    speed_done = true;
}
