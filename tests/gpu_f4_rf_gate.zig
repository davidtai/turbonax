// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Kernel-Code Mutants & Paired A/B/B/A Speed Gate for F4-A
//! (`DenseInt8RfGemmCore`, `gemm.metal` MODE 0/1, all 30 live-caller graphs).
//!
//! Both v1 and v2 arms derive their schedule exclusively from the single shared rules owner
//! `dense.rf_rules.rfConfigFor` (`src/dense_rf_rules.zig`) with zero manual tile overrides.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");

const rf = dense.rf_dispatch;
const rules = dense.rf_rules;
const tune = rules.tune;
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
    cfg: tune.Config,
    n_dim: u32,
    k_dim: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    if (cfg.bk != 64 or cfg.fold != 0) return error.UnsupportedTuneConfig;
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define TX {s}\n#define TACC {s}\n#define INT8 {d}\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG 0\n#define SPLIT {d}\n",
        .{
            if (row.is_int8) "int8_t" else "bfloat",
            if (row.is_int8) "int32_t" else "float",
            @as(u32, if (row.is_int8) 1 else 0),
            cfg.mode,
            row.bm,
            row.bn,
            row.nsg,
            cfg.swz,
            @as(u32, if (cfg.two) 1 else 0),
            cfg.split,
        },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_gemm_src });
    defer allocator.free(src_full);

    // Encode every compile-time #define in `desc.name` so `ctx.pipelines` never aliases
    // two distinct v1 schedules that share the same `(N, K, T)` template args.
    var name_buf: [128]u8 = undefined;
    const kern_name = try std.fmt.bufPrint(&name_buf, "v1_f4_rf_i{d}_m{d}_{d}x{d}_sg{d}_sw{d}_o{d}_sp{d}", .{
        @as(u32, if (row.is_int8) 1 else 0),
        cfg.mode,
        row.bm,
        row.bn,
        row.nsg,
        cfg.swz,
        @as(u32, if (cfg.two) 1 else 0),
        cfg.split,
    });

    const has_scales = row.is_int8 and !row.split_gt1;
    const in_names_scaled = [_][]const u8{ "x", "w", "xs", "ws" };
    const in_names_raw = [_][]const u8{ "x", "w" };
    const out_names = [_][]const u8{"y"};
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kern_name,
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

const InputFill = enum { random, i8_extreme, i8_all_neg128, bf16_edges };

fn runCaseOpts(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    kind: tune.Kind,
    out_dt_oc: qs.op_contract.DType,
    m: u32,
    n: u32,
    k: u32,
    route: rules.RfRoute,
    seed: u64,
    fill: InputFill,
    speed_gate: ?*harness.SpeedGate,
    speed_cfg: harness.GateConfig,
) !usize {
    const cfg = rules.rfConfigFor(ctx.dev.info.archName(), kind, @intCast(m), @intCast(n), @intCast(k), route) orelse return error.UnsupportedRoute;
    if (cfg.bk != 64 or cfg.fold != 0) return error.UnsupportedTuneConfig;
    const tile = rf.tileFromConfig(cfg) orelse return error.UnsupportedTuneTile;
    const is_int8 = (kind == .int8);
    const split_gt1 = (cfg.split > 1);
    const ridx = rf.lookupRowIndex(is_int8, tile, split_gt1, out_dt_oc) orelse return error.RowNotFound;
    const row = rf.GEMM_MODE01_TABLE[ridx];

    try arena.reset();
    const in_dt: qs.DType = if (row.is_int8) .int8 else .bfloat16;
    const out_dt: qs.DType = @fromBackingInt(@intCast(@backingInt(row.out_dt)));
    const has_scales = row.is_int8 and !row.split_gt1;
    const split_u32: u32 = @intCast(cfg.split);

    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, in_dt);
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, in_dt);
    const xs: ?qs.Tensor = if (has_scales) try arena.allocTensor(&.{@intCast(m)}, .float32) else null;
    const ws: ?qs.Tensor = if (has_scales) try arena.allocTensor(&.{@intCast(n)}, .float32) else null;
    const y1 = try arena.allocTensor(&.{ @intCast(m * split_u32), @intCast(n) }, out_dt);
    const y2 = try arena.allocTensor(&.{ @intCast(m * split_u32), @intCast(n) }, out_dt);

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
        .i8_all_neg128 => {
            // Both x and w are all -128 -> at K=65536 each int32 dot product reaches 65536 * 16384 = 2^30.
            fillI8Extreme(x, true);
            fillI8Extreme(w, true);
            if (xs) |t| {
                for (t.hostSlice(f32).?) |*slot| slot.* = 1.0 / 1024.0;
            }
            if (ws) |t| {
                for (t.hostSlice(f32).?) |*slot| slot.* = 1.0 / 1024.0;
            }
        },
        .bf16_edges => {
            fillBf16(x, seed);
            fillBf16(w, seed + 1);
            const xs_u16 = x.hostSlice(u16).?;
            const ws_u16 = w.hostSlice(u16).?;
            // Isolate IEEE-754 edge classes on distinct rows so NaN does not mask -0.0/large/Inf:
            // row 0: all -0.0; row 1: large +/-16384; row 2: +Inf; row 3: -Inf; row 4: qNaN.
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

    var v1 = try compileV1GemmMode01(allocator, ctx, row, cfg, n, k, ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = rules.sliceThreadgroups(cfg, m, n) * split_u32;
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
        .route = route,
    };
    const pso_v2 = try rf.prewarmGemmMode01(ctx.dev, &ctx.pipelines, row.is_int8, row.out_dt, m, n, k, route);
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
                _ = try rf.encodeGemmMode01WithPso(a.ctx.dev, enc, a.pso_v2, a.spec);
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
            speed_cfg,
        );
    }
    return ridx;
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

test "gpu-f4-rf-parity: all 30 GemmMode01 graphs 0-ULP + MODE0/1 + K=64/192/65536 all-neg128 + IEEE edges + mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const ParityCase = struct {
        label: []const u8,
        kind: tune.Kind,
        out_dt: qs.op_contract.DType,
        m: u32,
        n: u32,
        k: u32,
        route: rules.RfRoute = .default,
    };

    // Real shapes covering every one of the 30 live-caller graphs in GEMM_MODE01_TABLE through rfConfigFor
    // (with non-multiple edge M/N, MODE 0/1, swz, and order2d; device arch derived from ctx.dev.info).
    const all_30_cases = [_]ParityCase{
        // i8 32x128_sg4 (dflash_batch: edge M=25, edge N=32833)
        .{ .label = "rf_32x128_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 25, .n = 32833, .k = 128, .route = .dflash_batch },
        .{ .label = "rf_32x128_f16", .kind = .int8, .out_dt = .float16, .m = 25, .n = 32833, .k = 128, .route = .dflash_batch },
        .{ .label = "rf_32x128_f32", .kind = .int8, .out_dt = .float32, .m = 25, .n = 32833, .k = 128, .route = .dflash_batch },
        .{ .label = "rf_32x128_sp4", .kind = .int8, .out_dt = .int32, .m = 25, .n = 143, .k = 4096, .route = .dflash_batch },
        // i8 64x128_sg4 (inkling2 w6 unpadded N=8600 % 128 = 24, edge M=73; + kd/vd MODE 1 split=4)
        .{ .label = "rf_64x128_sg4_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 73, .n = 8600, .k = 2304 },
        .{ .label = "rf_64x128_sg4_f16", .kind = .int8, .out_dt = .float16, .m = 73, .n = 8600, .k = 2304 },
        .{ .label = "rf_64x128_sg4_f32", .kind = .int8, .out_dt = .float32, .m = 73, .n = 8600, .k = 2304 },
        .{ .label = "rf_64x128_sg4_sp4_m1", .kind = .int8, .out_dt = .int32, .m = 73, .n = 32, .k = 2304 },
        // i8 64x128_sg8 (applegpu_g17d int8 default: swz=3, two=true, edge M=73, edge N=143)
        .{ .label = "rf_64x128_sg8_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 73, .n = 143, .k = 128 },
        .{ .label = "rf_64x128_sg8_f16", .kind = .int8, .out_dt = .float16, .m = 73, .n = 143, .k = 128 },
        .{ .label = "rf_64x128_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 73, .n = 143, .k = 128 },
        // i8 128x64_sg8 (inkling2 k+kd/v+vd N=1056 % 64 = 32, edge M=277; + kd/vd split=2 N=32)
        .{ .label = "rf_128x64_sg8_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 277, .n = 1056, .k = 2304 },
        .{ .label = "rf_128x64_sg8_f16", .kind = .int8, .out_dt = .float16, .m = 277, .n = 1056, .k = 2304 },
        .{ .label = "rf_128x64_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 277, .n = 1056, .k = 2304 },
        .{ .label = "rf_128x64_sg8_sp2", .kind = .int8, .out_dt = .int32, .m = 2061, .n = 32, .k = 2304 },
        // i8 128x128_sg8 (inkling2 w6 unpadded N=8600 % 128 = 24, edge M=525 % 128 = 13)
        .{ .label = "rf_128x128_sg8_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 525, .n = 8600, .k = 2304 },
        .{ .label = "rf_128x128_sg8_f16", .kind = .int8, .out_dt = .float16, .m = 525, .n = 8600, .k = 2304 },
        .{ .label = "rf_128x128_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 525, .n = 8600, .k = 2304 },
        // i8 256x64_sg8 (qwen4 hc_up N=8192, K=256, edge M=1037)
        .{ .label = "rf_256x64_sg8_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 1037, .n = 8192, .k = 256 },
        .{ .label = "rf_256x64_sg8_f16", .kind = .int8, .out_dt = .float16, .m = 1037, .n = 8192, .k = 256 },
        .{ .label = "rf_256x64_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 1037, .n = 8192, .k = 256 },
        // i8 256x128_sg16 (applegpu_g17d int8 default m>=8192: edge M=8205, edge N=143)
        .{ .label = "rf_256x128_sg16_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 8205, .n = 143, .k = 128 },
        .{ .label = "rf_256x128_sg16_f16", .kind = .int8, .out_dt = .float16, .m = 8205, .n = 143, .k = 128 },
        .{ .label = "rf_256x128_sg16_f32", .kind = .int8, .out_dt = .float32, .m = 8205, .n = 143, .k = 128 },
        // i8 128x256_sg16 (inkling2 k+kd/v+vd N=1088 % 256 = 64, edge M=4109)
        .{ .label = "rf_128x256_sg16_bf16", .kind = .int8, .out_dt = .bfloat16, .m = 4109, .n = 1088, .k = 2304 },
        .{ .label = "rf_128x256_sg16_f16", .kind = .int8, .out_dt = .float16, .m = 4109, .n = 1088, .k = 2304 },
        .{ .label = "rf_128x256_sg16_f32", .kind = .int8, .out_dt = .float32, .m = 4109, .n = 1088, .k = 2304 },
        // bf16 -> f32 router (32x32_sg4_sp9 fixed N=128 with edge M=37, 64x128_sg4 unsplit, 64x128_sg4_sp2 MODE 1)
        .{ .label = "rf_bf16_32x32_sp9", .kind = .bf16, .out_dt = .float32, .m = 37, .n = 128, .k = 2304, .route = .router_small_m },
        .{ .label = "rf_bf16_64x128_f32", .kind = .bf16, .out_dt = .float32, .m = 73, .n = 143, .k = 128 },
        .{ .label = "rf_bf16_64x128_sp2_m1", .kind = .bf16, .out_dt = .float32, .m = 1037, .n = 128, .k = 2304 },
    };

    var covered: [rf.GEMM_MODE01_TABLE.len]bool = @splat(false);
    for (all_30_cases, 0..) |tc, idx| {
        const ridx = try runCaseOpts(
            allocator,
            &ctx,
            &arena,
            tc.label,
            tc.kind,
            tc.out_dt,
            tc.m,
            tc.n,
            tc.k,
            tc.route,
            0xF400 + idx * 31,
            .random,
            null,
            .{},
        );
        covered[ridx] = true;
    }
    for (covered, 0..) |hit, i| {
        if (!hit) {
            std.debug.print("FAIL uncovered GEMM_MODE01_TABLE row {d} ({s})\n", .{
                i, dense.common.graphNameFromBundle(rf.GEMM_MODE01_TABLE[i].bundle),
            });
            return error.UncoveredGraphRow;
        }
    }

    // 2. K=64 (single slice), odd slice count (K=192 = 3*64), MODE 0/1 extremes at K=65536
    //    including both x and w all -128 (dot sum reaches 65536 * 16384 = 2^30), and BF16 IEEE edges.
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_k64_single_slice", .int8, .bfloat16, 73, 143, 64, .default, 0xE101, .random, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_k192_odd_slices_default", .int8, .bfloat16, 73, 143, 192, .default, 0xE102, .random, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_64x128_sp2_mode0", .int8, .int32, 73, 1024, 2304, .default, 0xE104, .random, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_k65536_extreme_bf16", .int8, .bfloat16, 32, 64, rf.MAX_K, .default, 0xE105, .i8_extreme, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_k65536_all_neg128_bf16", .int8, .bfloat16, 16, 32, rf.MAX_K, .default, 0xE106, .i8_all_neg128, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_k65536_all_neg128_f32", .int8, .float32, 16, 32, rf.MAX_K, .default, 0xE107, .i8_all_neg128, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_bf16_64x128_ieee_edges", .bf16, .float32, 64, 128, 192, .default, 0xE108, .bf16_edges, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_bf16_32x32_sp9_ieee_edges", .bf16, .float32, 16, 128, 2304, .router_small_m, 0xE109, .bf16_edges, null, .{});
    _ = try runCaseOpts(allocator, &ctx, &arena, "rf_bf16_64x128_sp2_m1_ieee_edges", .bf16, .float32, 1024, 128, 2304, .default, 0xE10A, .bf16_edges, null, .{});

    // Direct MODE 1 (BK=64 loop) K=65536 all-neg128 parity check (exercises 1024 BK=64 slices summing to 2^30)
    {
        try arena.reset();
        const m_m1: u32 = 16;
        const n_m1: u32 = 32;
        const k_m1: u32 = rf.MAX_K;
        const cfg_m1: tune.Config = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 };
        const row_m1 = rf.GEMM_MODE01_TABLE[rf.lookupRowIndex(true, .t64x128_sg8, false, .bfloat16).?];
        const x = try arena.allocTensor(&.{ @intCast(m_m1), @intCast(k_m1) }, .int8);
        const w = try arena.allocTensor(&.{ @intCast(n_m1), @intCast(k_m1) }, .int8);
        const xs = try arena.allocTensor(&.{@intCast(m_m1)}, .float32);
        const ws = try arena.allocTensor(&.{@intCast(n_m1)}, .float32);
        const y1 = try arena.allocTensor(&.{ @intCast(m_m1), @intCast(n_m1) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(m_m1), @intCast(n_m1) }, .bfloat16);
        fillI8Extreme(x, true);
        fillI8Extreme(w, true);
        for (xs.hostSlice(f32).?) |*s| s.* = 1.0 / 1024.0;
        for (ws.hostSlice(f32).?) |*s| s.* = 1.0 / 1024.0;
        @memset(@constCast(rawBytes(y1)), 0xA5);
        @memset(@constCast(rawBytes(y2)), 0x5A);
        const ins_m1 = [_]qs.Tensor{ x, w, xs, ws };
        const outs_m1 = [_]qs.Tensor{y1};
        var v1_m1 = try compileV1GemmMode01(allocator, &ctx, row_m1, cfg_m1, n_m1, k_m1, &ins_m1, &outs_m1);
        defer v1_m1.deinit(allocator);
        const tgs_m1 = rules.sliceThreadgroups(cfg_m1, m_m1, n_m1);
        const tg_m1 = row_m1.nsg * 32;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_m1.pso, v1_m1.gen.shape_infos, &ins_m1, &outs_m1, .{ tgs_m1 * tg_m1, 1, 1 }, .{ tg_m1, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const fc_m1 = try rf.makeGemmMode01FnConstants(&row_m1, n_m1, k_m1, cfg_m1);
        const pso_m1 = try ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, row_m1.bundle.msl_source.?, row_m1.bundle.fn_name_z, row_m1.bundle.math_mode, &fc_m1);
        const tt = qs.op_contract.mintTestTicket();
        const p_m1: dense.rf_graphs.MParams = .{ .m_rows = m_m1 };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(tt, pso_m1, &fc_m1);
            try enc.setTensorReadOnly(x, 0);
            try enc.setTensorReadOnly(w, 1);
            try enc.setTensorReadOnly(xs, 2);
            try enc.setTensorReadOnly(ws, 3);
            try enc.setTensor(y2, 4);
            try enc.setValue(dense.rf_graphs.MParams, &p_m1, 5);
            try enc.launchThreadgroups(tt, .{ tgs_m1, 1, 1 }, .{ tg_m1, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitExact("rf_k65536_mode1_all_neg128_bf16", y1, y2);
    }

    // 3. Real compiled GPU code mutants (INT8 bf16/f16/f32 scale mutants + BF16 router mutant)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();

        const cfg_i8 = rules.rfConfigFor(ctx.dev.info.archName(), .int8, 73, 143, 128, .default).?;
        const tile_i8 = rf.tileFromConfig(cfg_i8).?;
        for ([_]qs.op_contract.DType{ .bfloat16, .float16, .float32 }) |out_dt| {
            try arena.reset();
            const row_i8 = rf.GEMM_MODE01_TABLE[rf.lookupRowIndex(true, tile_i8, false, out_dt).?];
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
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try rf.encodeGemmMode01(ctx.dev, &ctx.pipelines, &enc, sp_i8);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const fc_i8 = try rf.makeGemmMode01FnConstants(&row_i8, 143, 128, cfg_i8);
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
                _ = try rf.encodeGemmMode01WithPso(ctx.dev, &enc, pso_i8_mut, sp_i8_mut);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_rf_i8_code_mutant", y_ok, y_mut);
        }

        // BF16 router output mutant
        try arena.reset();
        const cfg_bf = rules.rfConfigFor(ctx.dev.info.archName(), .bf16, 64, 128, 256, .default).?;
        const row_bf = rf.GEMM_MODE01_TABLE[rf.lookupRowIndex(false, rf.tileFromConfig(cfg_bf).?, false, .float32).?];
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
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try rf.encodeGemmMode01(ctx.dev, &ctx.pipelines, &enc, sp_bf);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const fc_bf = try rf.makeGemmMode01FnConstants(&row_bf, 128, 256, cfg_bf);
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
            _ = try rf.encodeGemmMode01WithPso(ctx.dev, &enc, pso_bf_mut, sp_bf_mut);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectNotEqualBytes("f4_rf_bf16_code_mutant", by_ok, by_mut);
    }
    std.debug.print("[F4-RF-PARITY] 30/30 graphs + MODE0/1 + K=64/192/65536 all-neg128 + BF16 IEEE edges + 4/4 mutants PASS\n", .{});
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

    const SpeedRow = struct {
        label: []const u8,
        kind: tune.Kind,
        out_dt: qs.op_contract.DType,
        m: u32,
        n: u32,
        k: u32,
        route: rules.RfRoute = .default,
        rounds: usize = 7,
        min_cb_ns: f64 = 1_000_000.0,
        max_noise_retries: usize = 2,
    };

    // Every row is a live engine/plugin caller routed exclusively through `dense_rf_rules.rfConfigFor`
    // using `ctx.dev.info.archName()`:
    //   - DeepSeek-V4.1-Flash RF trunk (`plugins/inkling2_hint8` / `quicksilver-deepseek41`)
    //   - Qwen4-35B-A3B hyper-connection up (`qwen4` / `plugins/qwen4_hint8`: N=8192, K=256)
    //   - Inkling 2 Mini trunk + DFlash2 + lm_head (`plugins/inkling2_hint8/src/inkling2/{hint8_trunk,dflash2,pf_int8,hint8}.zig`:
    //     f16 output in hint8_trunk.zig:389,439 / pf_int8.zig:245,370,396;
    //     f32 output in hint8.zig:246-255 / hint8_trunk.zig:208,439,991;
    //     batched DFlash2 32x128 & 32x128_sp4 in dflash2.zig:324-332,341,370)
    //   - Inkling 2 BF16 router (`plugins/inkling2_hint8/src/inkling2/kernels.zig:4346-4348`)
    const rows = [_]SpeedRow{
        // DeepSeek-V4.1-Flash trunk (longer CB window + retries on 350-900 us rows that exceeded 0.5% noise at 1 ms)
        .{ .label = "ds41_wqb_1024x32768x1280", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 32768, .k = 1280 },
        .{ .label = "ds41_wob_1024x5120x8192", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 5120, .k = 8192 },
        .{ .label = "ds41_wob_2048x5120x8192", .kind = .int8, .out_dt = .bfloat16, .m = 2048, .n = 5120, .k = 8192, .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 },
        .{ .label = "ds41_sh_gu_1024x4608x5120", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 4608, .k = 5120 },
        .{ .label = "ds41_sh_dn_1024x5120x2304", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 5120, .k = 2304 },
        .{ .label = "ds41_wqa_1024x1792x5120", .kind = .int8, .out_dt = .bfloat16, .m = 1024, .n = 1792, .k = 5120 },
        .{ .label = "ds41_wqa_4096x1792x5120", .kind = .int8, .out_dt = .bfloat16, .m = 4096, .n = 1792, .k = 5120, .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 },
        // Qwen4-35B-A3B hyper-connection up (RF, K=256)
        .{ .label = "q4_hcup_16x8192x256_128x64", .kind = .int8, .out_dt = .bfloat16, .m = 16, .n = 8192, .k = 256, .rounds = 15, .min_cb_ns = 2_000_000.0, .max_noise_retries = 4 },
        // Inkling 2 Mini + DFlash2 + lm_head (all live tiles, MODE 1 split-K, f16 & f32 outputs)
        .{ .label = "ink2_kd_16x64x2304_64x128_sp4_m1", .kind = .int8, .out_dt = .int32, .m = 16, .n = 64, .k = 2304 },
        .{ .label = "ink2_w6_512x8640x2304_128x128", .kind = .int8, .out_dt = .bfloat16, .m = 512, .n = 8640, .k = 2304 },
        .{ .label = "ink2_kv_256x2048x2304_64x128_sg8", .kind = .int8, .out_dt = .bfloat16, .m = 256, .n = 2048, .k = 2304 },
        .{ .label = "ink2_o_256x2304x3072_128x64", .kind = .int8, .out_dt = .bfloat16, .m = 256, .n = 2304, .k = 3072 },
        .{ .label = "ink2_df_fc_256x2304x9216_128x64_sp2", .kind = .int8, .out_dt = .int32, .m = 256, .n = 2304, .k = 9216 },
        .{ .label = "ink2_df_fc_64x2304x9216_64x128_sp4", .kind = .int8, .out_dt = .int32, .m = 64, .n = 2304, .k = 9216 },
        .{ .label = "ink2_kvd_4096x1088x2304_128x256", .kind = .int8, .out_dt = .bfloat16, .m = 4096, .n = 1088, .k = 2304 },
        .{ .label = "ink2_df_lmhead_32x201024x2304_32x128", .kind = .int8, .out_dt = .bfloat16, .m = 32, .n = 201024, .k = 2304, .route = .dflash_batch, .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 },
        .{ .label = "ink2_df_32x2304x4096_32x128_sp4", .kind = .int8, .out_dt = .int32, .m = 32, .n = 2304, .k = 4096, .route = .dflash_batch },
        .{ .label = "ink2_o_256x2304x3072_128x64_f16", .kind = .int8, .out_dt = .float16, .m = 256, .n = 2304, .k = 3072 },
        .{ .label = "ink2_kv_256x2048x2304_64x128_sg8_f32", .kind = .int8, .out_dt = .float32, .m = 256, .n = 2048, .k = 2304 },
        // Inkling 2 BF16 router (step router 16 & 128 via .router_small_m; prompt router 256/512/1024 via .default)
        .{ .label = "ink2_router_16x128x2304_32x32_sp9", .kind = .bf16, .out_dt = .float32, .m = 16, .n = 128, .k = 2304, .route = .router_small_m },
        .{ .label = "ink2_router_128x128x2304_32x32_sp9", .kind = .bf16, .out_dt = .float32, .m = 128, .n = 128, .k = 2304, .route = .router_small_m },
        .{ .label = "ink2_router_256x128x2304_64x128", .kind = .bf16, .out_dt = .float32, .m = 256, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_512x128x2304_64x128", .kind = .bf16, .out_dt = .float32, .m = 512, .n = 128, .k = 2304 },
        .{ .label = "ink2_router_1024x128x2304_sp2_m1", .kind = .bf16, .out_dt = .float32, .m = 1024, .n = 128, .k = 2304 },
    };

    var gate: harness.SpeedGate = .{};
    for (rows, 0..) |r, i| {
        _ = try runCaseOpts(
            allocator,
            &ctx,
            &arena,
            r.label,
            r.kind,
            r.out_dt,
            r.m,
            r.n,
            r.k,
            r.route,
            0xA400 + i * 19,
            .random,
            &gate,
            .{ .rounds = r.rounds, .min_cb_ns = r.min_cb_ns, .max_noise_retries = r.max_noise_retries },
        );
    }
    try gate.finish(rows.len, "f4_rf");
    try harness.doneSpeedGate();
    speed_done = true;
}
