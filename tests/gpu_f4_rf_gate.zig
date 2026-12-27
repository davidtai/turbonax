// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Kernel-Code Mutants & Paired A/B/B/A Speed Gate for F4-A
//! (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1, all 32 caller-backed Option-B graphs).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");
const tune = @import("tune");

const rf = dense.rf_dispatch;
const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

fn fillI8(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(i8).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        // Full signed int8 range [-128, 127], explicitly including -128.
        slot.* = @bitCast(@as(u8, @truncate(r >> 56)));
    }
}

fn fillI8Extreme(t: qs.Tensor, neg_only: bool) void {
    const s = t.hostSlice(i8).?;
    for (s, 0..) |*slot, i| {
        if (neg_only) {
            slot.* = -128;
        } else {
            // Mix -128 and +127 across rows/columns to exercise both signed extremes at K=65536.
            slot.* = if ((i & 1) == 0) -128 else 127;
        }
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
    const idx = rf.lookupRowIndex(is_int8, tile, split_gt1, out_dt) orelse return error.RowNotFound;
    return rf.GEMM_MODE01_TABLE[idx];
}

fn tileFromTune(cfg: tune.Config) !rf.GemmMode01Tile {
    if (cfg.bm == 32 and cfg.bn == 32 and cfg.nsg == 4) return .t32x32_sg4;
    if (cfg.bm == 32 and cfg.bn == 128 and cfg.nsg == 4) return .t32x128_sg4;
    if (cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 4) return .t64x128_sg4;
    if (cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 8) return .t64x128_sg8;
    if (cfg.bm == 128 and cfg.bn == 64 and cfg.nsg == 8) return .t128x64_sg8;
    if (cfg.bm == 128 and cfg.bn == 128 and cfg.nsg == 8) return .t128x128_sg8;
    if (cfg.bm == 256 and cfg.bn == 64 and cfg.nsg == 8) return .t256x64_sg8;
    if (cfg.bm == 256 and cfg.bn == 128 and cfg.nsg == 16) return .t256x128_sg16;
    if (cfg.bm == 128 and cfg.bn == 256 and cfg.nsg == 16) return .t128x256_sg16;
    return error.UnsupportedTuneTile;
}

fn metaFromTune(cfg: tune.Config) !rf.GemmMode01Meta {
    return .{
        .mode = @intCast(cfg.mode),
        .tile = try tileFromTune(cfg),
        .swz = @intCast(cfg.swz),
        .order2d = cfg.two,
        .no_dead_tg = false,
        .split = @intCast(cfg.split),
    };
}

const InputFill = enum { random, i8_extreme, bf16_edges };

fn runCaseOpts(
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
    fill: InputFill,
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

    switch (fill) {
        .random => {
            if (row.is_int8) {
                fillI8(x, seed);
                fillI8(w, seed + 1);
            } else {
                fillBf16(x, seed);
                fillBf16(w, seed + 1);
            }
            if (xs) |t| fillPosF32(t, seed + 2, 0.02);
            if (ws) |t| fillPosF32(t, seed + 3, 0.02);
        },
        .i8_extreme => {
            fillI8Extreme(x, true);
            fillI8Extreme(w, false);
            if (xs) |t| {
                for (t.hostSlice(f32).?, 0..) |*slot, i| slot.* = if ((i & 1) == 0) 1.0 / 1024.0 else -1.0 / 1024.0;
            }
            if (ws) |t| {
                for (t.hostSlice(f32).?, 0..) |*slot, i| slot.* = if ((i & 1) == 0) 1.0 / 1024.0 else 1.0 / 2048.0;
            }
        },
        .bf16_edges => {
            fillBf16(x, seed);
            fillBf16(w, seed + 1);
            const xs_u16 = x.hostSlice(u16).?;
            const ws_u16 = w.hostSlice(u16).?;
            // Isolate IEEE-754 edge classes on distinct rows so NaN does not mask -0.0/large/Inf:
            // row 0: all -0.0; row 1: large +/-1e4; row 2: +Inf; row 3: -Inf; row 4: qNaN.
            const BF16_NEG_ZERO: u16 = 0x8000;
            const BF16_LARGE_POS: u16 = @intCast(@as(u32, @bitCast(@as(f32, 16384.0))) >> 16);
            const BF16_LARGE_NEG: u16 = @intCast(@as(u32, @bitCast(@as(f32, -16384.0))) >> 16);
            const BF16_POS_INF: u16 = 0x7F80;
            const BF16_NEG_INF: u16 = 0xFF80;
            const BF16_QNAN: u16 = 0x7FC0;
            if (m >= 5) {
                for (0..k) |j| {
                    xs_u16[0 * k + j] = BF16_NEG_ZERO;
                    xs_u16[1 * k + j] = if ((j & 1) == 0) BF16_LARGE_POS else BF16_LARGE_NEG;
                }
                xs_u16[2 * k + 0] = BF16_POS_INF;
                xs_u16[3 * k + 0] = BF16_NEG_INF;
                xs_u16[4 * k + 0] = BF16_QNAN;
            }
            if (n >= 2) {
                for (0..k) |j| ws_u16[0 * k + j] = BF16_NEG_ZERO;
                ws_u16[1 * k + 0] = BF16_LARGE_POS;
            }
        },
    }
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

    // Run v2 (prewarm + strict Fc path proves prewarmGemmMode01 + encodeGemmMode01Fc end-to-end)
    const spec: rf.GemmMode01Spec = .{
        .x = x,
        .w = w,
        .xs = xs,
        .ws = ws,
        .y = y2,
        .meta = meta,
    };
    const pso_v2 = try rf.prewarmGemmMode01(ctx.dev, &ctx.pipelines, row.is_int8, row.out_dt, n, k, meta);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try rf.encodeGemmMode01Fc(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try expectBitExact(label, y1, y2);

    if (speed_gate) |sg| {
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

test "gpu-f4-rf-parity: all 32 GemmMode01 graphs 0-ULP + MODE0/1 + K=64/odd/65536 + extremes/NaN + mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. Every single one of the 32 graphs in GEMM_MODE01_TABLE with edge M/N, MODE 0/1, swz, order2d, no_dead_tg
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
        try runCaseOpts(allocator, &ctx, &arena, label, row, .{
            .mode = mode,
            .tile = row.tile,
            .swz = swz,
            .order2d = order2d,
            .no_dead_tg = no_dead,
            .split = split,
        }, m, n, k, 0xF400 + idx * 31, .random, null);
    }

    // 2. Explicit MODE 0 on 128x64 & 128x128 (used by Inkling & qwen4 callers),
    //    K=64 (single slice), odd slice count (K=192 = 3*64), and K=65536 all-extreme (-128/+127).
    {
        const r_128x64 = try findRow(true, .t128x64_sg8, false, .bfloat16);
        try runCaseOpts(allocator, &ctx, &arena, "rf_128x64_mode0_k64", r_128x64, .{ .mode = 0, .tile = .t128x64_sg8, .swz = 3, .split = 1 }, 141, 77, 64, 0xE101, .random, null);
        try runCaseOpts(allocator, &ctx, &arena, "rf_128x64_mode1_k192_odd", r_128x64, .{ .mode = 1, .tile = .t128x64_sg8, .swz = 0, .split = 1 }, 141, 77, 192, 0xE102, .random, null);

        const r_128x128 = try findRow(true, .t128x128_sg8, false, .bfloat16);
        try runCaseOpts(allocator, &ctx, &arena, "rf_128x128_mode0_k192_odd", r_128x128, .{ .mode = 0, .tile = .t128x128_sg8, .swz = 3, .split = 1 }, 141, 143, 192, 0xE103, .random, null);

        const r_64x128 = try findRow(true, .t64x128_sg4, false, .bfloat16);
        try runCaseOpts(allocator, &ctx, &arena, "rf_64x128_mode0_k65536_extreme_i8", r_64x128, .{ .mode = 0, .tile = .t64x128_sg4, .swz = 0, .split = 1 }, 32, 64, rf.MAX_K, 0xE104, .i8_extreme, null);
        try runCaseOpts(allocator, &ctx, &arena, "rf_64x128_mode1_k65536_extreme_i8", r_64x128, .{ .mode = 1, .tile = .t64x128_sg4, .swz = 0, .split = 1 }, 16, 32, rf.MAX_K, 0xE105, .i8_extreme, null);

        const r_64x128_f32 = try findRow(true, .t64x128_sg4, false, .float32);
        try runCaseOpts(allocator, &ctx, &arena, "rf_64x128_f32_k65536_extreme_i8", r_64x128_f32, .{ .mode = 0, .tile = .t64x128_sg4, .swz = 0, .split = 1 }, 16, 32, rf.MAX_K, 0xE106, .i8_extreme, null);

        // BF16 router IEEE-754 edge values (-0.0, +/-16384, +Inf, -Inf, qNaN)
        const r_bf_64x128 = try findRow(false, .t64x128_sg4, false, .float32);
        try runCaseOpts(allocator, &ctx, &arena, "rf_bf16_64x128_ieee_edges", r_bf_64x128, .{ .mode = 0, .tile = .t64x128_sg4, .swz = 3, .order2d = true, .split = 1 }, 64, 128, 192, 0xE107, .bf16_edges, null);
        const r_bf_32x32_sp = try findRow(false, .t32x32_sg4, true, .float32);
        try runCaseOpts(allocator, &ctx, &arena, "rf_bf16_32x32_sp9_ieee_edges", r_bf_32x32_sp, .{ .mode = 0, .tile = .t32x32_sg4, .swz = 0, .split = 9 }, 16, 128, 2304, 0xE108, .bf16_edges, null);
    }

    // 3. Real compiled GPU code mutants (INT8 bf16/f16/f32 scale mutants + BF16 router mutant)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();

        for ([_]qs.op_contract.DType{ .bfloat16, .float16, .float32 }) |out_dt| {
            try arena.reset();
            const row_i8 = try findRow(true, .t64x128_sg4, false, out_dt);
            const qs_out_dt: qs.DType = @fromBackingInt(@intCast(@backingInt(out_dt)));
            const x = try arena.allocTensor(&.{ 73, 128 }, .int8);
            const w = try arena.allocTensor(&.{ 143, 128 }, .int8);
            const xs = try arena.allocTensor(&.{73}, .float32);
            const ws = try arena.allocTensor(&.{143}, .float32);
            const y_ok = try arena.allocTensor(&.{ 73, 143 }, qs_out_dt);
            const y_mut = try arena.allocTensor(&.{ 73, 143 }, qs_out_dt);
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
                "(float(cT[i_]) * float(b.qs__op_xs[m])) * float(b.qs__op_ws[n])",
                "(float(cT[i_]) * float(b.qs__op_xs[m])) * float(b.qs__op_ws[n]) + 1.0f",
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
        }

        // BF16 router output mutant
        try arena.reset();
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
    std.debug.print("[F4-RF-PARITY] 32/32 graphs + MODE0/1 + K=64/192/65536 extreme + BF16 IEEE edges + 4/4 mutants PASS\n", .{});
}

test "gpu-f4-rf-abba: real caller shapes paired A/B/B/A speed gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const arch = "applegpu_g17d";

    const SpeedRow = struct {
        label: []const u8,
        kind: tune.Kind,
        out_dt: qs.op_contract.DType,
        m: u32,
        n: u32,
        k: u32,
        explicit_cfg: ?tune.Config = null,
    };

    // Every tuned row takes its config directly from `tune.pick(&tune.rows, "applegpu_g17d", ...)`;
    // explicit caller configs (`tune.router_small_m`, dflash2 batched `32x128`) match their callers.
    const rows = [_]SpeedRow{
        // DeepSeek-V4.1-Flash trunk (all served projections via tune.pick)
        .{ .label = "ds41_wqb_1024x32768x1280", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 32768, .k = 1280 },
        .{ .label = "ds41_wob_1024x5120x8192", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 5120, .k = 8192 },
        .{ .label = "ds41_wob_2048x5120x8192", .kind = .int8, .out_dt = .bfloat16, .m = 2048, .n = 5120, .k = 8192 },
        .{ .label = "ds41_sh_gu_1024x4608x5120", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 4608, .k = 5120 },
        .{ .label = "ds41_sh_dn_1024x5120x2304", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 5120, .k = 2304 },
        .{ .label = "ds41_wqa_1024x1792x5120", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 1792, .k = 5120 },
        // GLM-5.3 rows via tune.pick (covers 128x128_sp, 256x128_sp, and MODE 1 K=16384)
        .{ .label = "glm_oproj_1024x6144x16384_m1", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 6144, .k = 16384 },
        .{ .label = "glm_wk_8192x128x6144_128x128_sp2", .kind = .int8, .out_dt = .int32, .m = 8192, .n = 128, .k = 6144 },
        .{ .label = "glm_kva_1024x576x6144_256x128_sp4", .kind = .int8, .out_dt = .int32, .m = 1024, .n = 576, .k = 6144 },
        // Inkling 2 Mini + DFlash2 + lm_head (covers 64x128_sg8, 128x64, 128x64_sp, 128x128, 128x256, 32x128, 32x128_sp, 64x128_sp, f16, f32)
        .{ .label = "ink2_w6_512x8640x2304_128x128", .kind = .int8, .out_dt = .bfloat16, .m = 512, .n = 8640, .k = 2304 },
        .{ .label = "ink2_kv_256x2048x2304_64x128_sg8", .kind = .int8, .out_dt = .bfloat16, .m = 256, .n = 2048, .k = 2304 },
        .{ .label = "ink2_o_256x2304x3072_128x64", .kind = .int8, .out_dt = .bfloat16, .m = 256, .n = 2304, .k = 3072 },
        .{ .label = "ink2_df_fc_256x2304x9216_128x64_sp2", .kind = .int8, .out_dt = .int32, .m = 256, .n = 2304, .k = 9216 },
        .{ .label = "ink2_df_fc_64x2304x9216_64x128_sp4", .kind = .int8, .out_dt = .int32, .m = 64, .n = 2304, .k = 9216 },
        .{ .label = "ink2_kvd_4096x1088x2304_128x256", .kind = .int8, .out_dt = .bfloat16, .m = 4096, .n = 1088, .k = 2304 },
        .{ .label = "ink2_df_lmhead_32x201024x2304_32x128", .kind = .int8, .out_dt = .bfloat16, .m = 32, .n = 201024, .k = 2304, .explicit_cfg = .{ .mode = 0, .bm = 32, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } },
        .{ .label = "ink2_df_32x2304x4096_32x128_sp4", .kind = .int8, .out_dt = .int32, .m = 32, .n = 2304, .k = 4096, .explicit_cfg = .{ .mode = 0, .bm = 32, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 } },
        .{ .label = "ink2_o_256x2304x3072_128x64_f16", .kind = .int8, .out_dt = .float16, .m = 256, .n = 2304, .k = 3072 },
        .{ .label = "ink2_kv_256x2048x2304_64x128_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 256, .n = 2048, .k = 2304 },
        // Inkling 2 BF16 router (step router ends 16 & 128 via tune.router_small_m; prompt router <512, 512, 1024 via tune.pick)
        .{ .label = "ink2_router_16x128x2304_32x32_sp9", .kind = .bf16, .out_dt = .float32, .m = 16, .n = 128, .k = 2304, .explicit_cfg = tune.router_small_m },
        .{ .label = "ink2_router_128x128x2304_32x32_sp9", .kind = .bf16, .out_dt = .float32, .m = 128, .n = 128, .k = 2304, .explicit_cfg = tune.router_small_m },
        .{ .label = "ink2_router_256x128x2304_64x128", .kind = .bf16, .out_dt = .float32, .m = 256, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_512x128x2304_64x128", .kind = .bf16, .out_dt = .float32, .m = 512, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_1024x128x2304_sp2_m1", .kind = .bf16, .out_dt = .float32, .m = 1024, .n = 128, .k = 2304 },
    };

    var gate: harness.SpeedGate = .{};
    for (rows, 0..) |r, i| {
        const cfg = r.explicit_cfg orelse tune.pick(&tune.rows, arch, r.kind, @intCast(r.m), @intCast(r.n), @intCast(r.k));
        const meta = try metaFromTune(cfg);
        const row = try findRow(r.kind == .int8, meta.tile, meta.split > 1, r.out_dt);
        try runCaseOpts(allocator, &ctx, &arena, r.label, row, meta, r.m, r.n, r.k, 0xA400 + i * 19, .random, &gate);
    }
    try gate.finish(rows.len, "f4_rf");
    try harness.doneSpeedGate();
    speed_done = true;
}
