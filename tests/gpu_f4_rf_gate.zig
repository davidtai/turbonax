// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Kernel-Code Mutants & Paired A/B/B/A Speed Gate for F4-A
//! (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1, all 16 caller-backed Option-B graphs).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");

const rf = dense.rf_dispatch;
const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

fn fillI8(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(i8).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillBf16(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(u16).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const f: f32 = (u / 65535.0) * 2.0 - 1.0;
        const bits: u32 = @bitCast(f);
        slot.* = @intCast(bits >> 16);
    }
}

fn fillPosF32(t: qs.Tensor, seed: u64, scale: f32) void {
    const s = t.hostSlice(f32).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        slot.* = 0.002 + (u / 65535.0) * scale;
    }
}

fn rawBytes(t: qs.Tensor) []const u8 {
    return switch (t.dtype) {
        .bfloat16, .float16 => std.mem.sliceAsBytes(t.hostSlice(u16).?),
        .float32 => std.mem.sliceAsBytes(t.hostSlice(f32).?),
        .int32 => std.mem.sliceAsBytes(t.hostSlice(i32).?),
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

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1GemmMode01(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    row: rf.GemmMode01GraphRow,
    meta: rf.GemmMode01Meta,
    n_dim: u32,
    k_dim: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define TX {s}\n#define TACC {s}\n#define INT8 {d}\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG {d}\n#define SPLIT {d}\n",
        .{
            if (row.is_int8) "int8_t" else "bfloat",
            if (row.is_int8) "int32_t" else "float",
            @as(u32, if (row.is_int8) 1 else 0),
            meta.mode,
            row.bm,
            row.bn,
            row.nsg,
            meta.swz,
            @as(u32, if (meta.order2d) 1 else 0),
            @as(u32, if (meta.no_dead_tg) 1 else 0),
            meta.split,
        },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_gemm_src });
    defer allocator.free(src_full);

    const has_scales = row.is_int8 and !row.split_gt1;
    const in_names_scaled = [_][]const u8{ "x", "w", "xs", "ws" };
    const in_names_raw = [_][]const u8{ "x", "w" };
    const out_names = [_][]const u8{"y"};
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = "v1_f4_rf_gemm",
        .input_names = if (has_scales) &in_names_scaled else &in_names_raw,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const t_dt: qs.DType = if (row.split_gt1)
        (if (row.is_int8) .bfloat16 else .float32)
    else
        @fromBackingInt(@intCast(@backingInt(row.out_dt)));
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n_dim) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "T", .value = .{ .dtype = t_dt } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn findRow(is_int8: bool, tile: rf.GemmMode01Tile, split_gt1: bool, out_dt: qs.op_contract.DType) !rf.GemmMode01GraphRow {
    for (rf.GEMM_MODE01_TABLE) |r| {
        if (r.is_int8 == is_int8 and r.tile == tile and r.split_gt1 == split_gt1 and r.out_dt == out_dt) return r;
    }
    return error.RowNotFound;
}

fn runCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    row: rf.GemmMode01GraphRow,
    meta: rf.GemmMode01Meta,
    m: u32,
    n: u32,
    k: u32,
    seed: u64,
    speed_gate: ?*harness.SpeedGate,
) !void {
    try arena.reset();
    const in_dt: qs.DType = if (row.is_int8) .int8 else .bfloat16;
    const out_dt: qs.DType = @fromBackingInt(@intCast(@backingInt(row.out_dt)));
    const has_scales = row.is_int8 and !row.split_gt1;

    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, in_dt);
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, in_dt);
    const xs: ?qs.Tensor = if (has_scales) try arena.allocTensor(&.{@intCast(m)}, .float32) else null;
    const ws: ?qs.Tensor = if (has_scales) try arena.allocTensor(&.{@intCast(n)}, .float32) else null;
    const y1 = try arena.allocTensor(&.{ @intCast(m * meta.split), @intCast(n) }, out_dt);
    const y2 = try arena.allocTensor(&.{ @intCast(m * meta.split), @intCast(n) }, out_dt);

    if (row.is_int8) {
        fillI8(x, seed);
        fillI8(w, seed + 1);
    } else {
        fillBf16(x, seed);
        fillBf16(w, seed + 1);
    }
    if (xs) |t| fillPosF32(t, seed + 2, 0.02);
    if (ws) |t| fillPosF32(t, seed + 3, 0.02);
    @memset(@constCast(rawBytes(y1)), 0xA5);
    @memset(@constCast(rawBytes(y2)), 0x5A);

    const ins_scaled = [_]qs.Tensor{ x, w, xs orelse x, ws orelse w };
    const ins_raw = [_]qs.Tensor{ x, w };
    const ins: []const qs.Tensor = if (has_scales) &ins_scaled else &ins_raw;
    const outs1 = [_]qs.Tensor{y1};

    var v1 = try compileV1GemmMode01(allocator, ctx, row, meta, n, k, ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = rf.gemmSliceThreadgroups(row.bm, row.bn, meta.swz, meta.order2d, meta.no_dead_tg, m, n) * meta.split;
    const tg_x = row.nsg * 32;
    const grid_th: [3]u32 = .{ tgs * tg_x, 1, 1 };
    const tg_th: [3]u32 = .{ tg_x, 1, 1 };

    // Run v1
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, &outs1, grid_th, tg_th, null);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Run v2
    const spec: rf.GemmMode01Spec = .{
        .x = x,
        .w = w,
        .xs = xs,
        .ws = ws,
        .y = y2,
        .meta = meta,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try rf.encodeGemmMode01(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try expectBitExact(label, y1, y2);

    if (speed_gate) |sg| {
        const fc = try rf.makeGemmMode01FnConstants(n, k, meta);
        const pso_v2 = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, row.bundle, &fc);
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: []const qs.Tensor,
            spec: rf.GemmMode01Spec,
            grid_th: [3]u32,
            tg_th: [3]u32,

            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try rf.encodeGemmMode01WithPso(enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("rf.y", y2)};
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
            .{},
        );
    }
}

fn compileMutatedKernel(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    needle: []const u8,
    repl: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingSource;
    const pos = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    const mut_src = try std.fmt.allocPrint(allocator, "{s}{s}{s}", .{ src[0..pos], repl, src[pos + needle.len ..] });
    defer allocator.free(mut_src);
    return cache.getOrCompileStaticFc(dev, .msl, mut_src, bundle.fn_name_z, bundle.math_mode, fc);
}

test "gpu-f4-rf-parity: all 16 GemmMode01 graphs 0-ULP + MODE0/1 + edge tiles + code mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. Every single one of the 16 graphs in GEMM_MODE01_TABLE with edge M/N, MODE 0/1, swz, order2d, no_dead_tg
    for (rf.GEMM_MODE01_TABLE, 0..) |row, idx| {
        const split: u8 = if (!row.split_gt1) 1 else if (row.tile == .t32x32_sg4) 9 else if ((idx % 2) == 0) 2 else 4;
        const mode: u8 = @intCast(idx % 2);
        const order2d = (idx % 3) == 1;
        const no_dead = (idx % 3) == 2;
        const swz: u8 = if (row.tile == .t32x32_sg4) 0 else @intCast((idx % 3) + 1);
        const m: u32 = if (row.bm >= 256) 277 else if (row.bm >= 128) 141 else if (row.bm >= 64) 73 else 37;
        const n: u32 = if (row.bn >= 256) 269 else if (row.bn >= 128) 143 else if (row.bn >= 64) 77 else 45;
        const k: u32 = if (split == 9) 2304 else @as(u32, split) * 128;

        var lbl_buf: [160]u8 = undefined;
        const label = try std.fmt.bufPrint(&lbl_buf, "rf_row{d}_{s}_m{d}_sp{d}", .{
            idx, dense.common.graphNameFromBundle(row.bundle), mode, split,
        });
        try runCase(allocator, &ctx, &arena, label, row, .{
            .mode = mode,
            .tile = row.tile,
            .swz = swz,
            .order2d = order2d,
            .no_dead_tg = no_dead,
            .split = split,
        }, m, n, k, 0xF400 + idx * 31, null);
    }

    // 2. Real compiled GPU code mutants (INT8 scale mutant + BF16 output mutant)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();

        // 2a. INT8 scale mutant
        const row_i8 = try findRow(true, .t64x128_sg4, false, .bfloat16);
        const x = try arena.allocTensor(&.{ 73, 128 }, .int8);
        const w = try arena.allocTensor(&.{ 143, 128 }, .int8);
        const xs = try arena.allocTensor(&.{73}, .float32);
        const ws = try arena.allocTensor(&.{143}, .float32);
        const y_ok = try arena.allocTensor(&.{ 73, 143 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 73, 143 }, .bfloat16);
        fillI8(x, 7001);
        fillI8(w, 7002);
        fillPosF32(xs, 7003, 0.02);
        fillPosF32(ws, 7004, 0.02);
        const sp_i8: rf.GemmMode01Spec = .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y_ok,
            .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 1, .split = 1 },
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try rf.encodeGemmMode01(ctx.dev, &ctx.pipelines, &enc, sp_i8);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const fc_i8 = try rf.makeGemmMode01FnConstants(143, 128, sp_i8.meta);
        const pso_i8_mut = try compileMutatedKernel(
            allocator,
            ctx.dev,
            &mut_cache,
            row_i8.bundle,
            &fc_i8,
            "(float(cT[i_]) * XsLoader::read_xs(b, xs_seg, m)) * float(b.qs__op_ws[n])",
            "(float(cT[i_]) * XsLoader::read_xs(b, xs_seg, m)) * float(b.qs__op_ws[n]) + 1.0f",
        );
        var sp_i8_mut = sp_i8;
        sp_i8_mut.y = y_mut;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try rf.encodeGemmMode01WithPso(&enc, pso_i8_mut, sp_i8_mut);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("f4_rf_i8_code_mutant", y_ok, y_mut);

        // 2b. BF16 router output mutant
        const row_bf = try findRow(false, .t64x128_sg4, false, .float32);
        const bx = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
        const bw = try arena.allocTensor(&.{ 128, 256 }, .bfloat16);
        const by_ok = try arena.allocTensor(&.{ 64, 128 }, .float32);
        const by_mut = try arena.allocTensor(&.{ 64, 128 }, .float32);
        fillBf16(bx, 7101);
        fillBf16(bw, 7102);
        const sp_bf: rf.GemmMode01Spec = .{
            .x = bx,
            .w = bw,
            .y = by_ok,
            .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 3, .order2d = true, .split = 1 },
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try rf.encodeGemmMode01(ctx.dev, &ctx.pipelines, &enc, sp_bf);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const fc_bf = try rf.makeGemmMode01FnConstants(128, 256, sp_bf.meta);
        const pso_bf_mut = try compileMutatedKernel(
            allocator,
            ctx.dev,
            &mut_cache,
            row_bf.bundle,
            &fc_bf,
            "TNX_FOR_HELD_V(cT, i_) dT[i_] = OutT(cT[i_]);",
            "TNX_FOR_HELD_V(cT, i_) dT[i_] = OutT(cT[i_] + 1.0f);",
        );
        var sp_bf_mut = sp_bf;
        sp_bf_mut.y = by_mut;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try rf.encodeGemmMode01WithPso(&enc, pso_bf_mut, sp_bf_mut);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("f4_rf_bf16_code_mutant", by_ok, by_mut);
    }
}

test "gpu-f4-rf-abba: real caller shapes paired A/B/B/A speed gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const SpeedCase = struct {
        label: []const u8,
        is_int8: bool,
        tile: rf.GemmMode01Tile,
        out_dt: qs.op_contract.DType,
        meta: rf.GemmMode01Meta,
        m: u32,
        n: u32,
        k: u32,
    };

    const cases = [_]SpeedCase{
        .{ .label = "ds41_wob_1024x5120x8192_256x64", .is_int8 = true, .tile = .t256x64_sg8, .out_dt = .bfloat16, .meta = .{ .mode = 0, .tile = .t256x64_sg8, .swz = 3, .split = 1 }, .m = 1024, .n = 5120, .k = 8192 },
        .{ .label = "ds41_wob_2048x5120x8192_256x128", .is_int8 = true, .tile = .t256x128_sg16, .out_dt = .bfloat16, .meta = .{ .mode = 0, .tile = .t256x128_sg16, .swz = 0, .split = 1 }, .m = 2048, .n = 5120, .k = 8192 },
        .{ .label = "ds41_wqa_1024x1792x5120_64x128", .is_int8 = true, .tile = .t64x128_sg4, .out_dt = .bfloat16, .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 3, .split = 1 }, .m = 1024, .n = 1792, .k = 5120 },
        .{ .label = "ds41_k16384_1024x6144x16384_m1", .is_int8 = true, .tile = .t256x64_sg8, .out_dt = .bfloat16, .meta = .{ .mode = 1, .tile = .t256x64_sg8, .swz = 3, .split = 1 }, .m = 1024, .n = 6144, .k = 16384 },
        .{ .label = "qwen4_rf_512x2048x2048_64x128_sg8", .is_int8 = true, .tile = .t64x128_sg8, .out_dt = .bfloat16, .meta = .{ .mode = 0, .tile = .t64x128_sg8, .swz = 3, .order2d = true, .split = 1 }, .m = 512, .n = 2048, .k = 2048 },
        .{ .label = "ink2_df_32x2304x4096_32x128_sp4", .is_int8 = true, .tile = .t32x128_sg4, .out_dt = .int32, .meta = .{ .mode = 0, .tile = .t32x128_sg4, .swz = 0, .split = 4 }, .m = 32, .n = 2304, .k = 4096 },
        .{ .label = "ink2_df_64x2304x4096_64x128_sp4", .is_int8 = true, .tile = .t64x128_sg4, .out_dt = .int32, .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 0, .split = 4 }, .m = 64, .n = 2304, .k = 4096 },
        .{ .label = "ink2_128x256_1024x1088x2304", .is_int8 = true, .tile = .t128x256_sg16, .out_dt = .bfloat16, .meta = .{ .mode = 0, .tile = .t128x256_sg16, .swz = 3, .split = 1 }, .m = 1024, .n = 1088, .k = 2304 },
        .{ .label = "ink2_router_32x128x2304_32x32_sp9", .is_int8 = false, .tile = .t32x32_sg4, .out_dt = .float32, .meta = .{ .mode = 0, .tile = .t32x32_sg4, .swz = 0, .split = 9 }, .m = 32, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_512x128x2304_64x128", .is_int8 = false, .tile = .t64x128_sg4, .out_dt = .float32, .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 3, .order2d = true, .split = 1 }, .m = 512, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_1024x128x2304_sp2_m1", .is_int8 = false, .tile = .t64x128_sg4, .out_dt = .float32, .meta = .{ .mode = 1, .tile = .t64x128_sg4, .swz = 3, .split = 2 }, .m = 1024, .n = 128, .k = 2304 },
    };

    var gate: harness.SpeedGate = .{};
    for (cases, 0..) |c, i| {
        const row = try findRow(c.is_int8, c.tile, c.meta.split > 1, c.out_dt);
        try runCase(allocator, &ctx, &arena, c.label, row, c.meta, c.m, c.n, c.k, 0xA400 + i * 19, &gate);
    }
    try gate.finish(cases.len, "f4_rf");
    try harness.doneSpeedGate();
    speed_done = true;
}
