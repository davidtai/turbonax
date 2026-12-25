// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, f64 Oracle, GPU Mutant, and Paired A/B/B/A Speed Gate for:
//!   1. Split-K `turbonax_dense_int8` (`DenseInt8FoldCore` SPLIT in {2, 4} + `DenseSplitKReduceCore`
//!      across plain f32, WROW=1 B/R, and INT8=1 i32 scale epilogues, outputs bf16/f16/f32)
//!   2. Composable `NaxW8A16Core` (`turbonax_nax_int8/src/w8a16.zig`: `hint8_w8a16_b256` single
//!      incl. served TSV L248, BM=8, MULTI3, inline ROT_X, and `hint8_w8a16_hw` RF single + MULTI3).
//!
//! Compares every v2 graph bit-for-bit against verbatim v1 Metal sources (`src/kernels/gemm.metal`,
//! `src/kernels/reduce.metal`, `src/w8a8/hint8_w8a16_b256.metal`, `src/w8a8/hint8_w8a16_hw.metal`)
//! in `.mlx_safe` mode with distinct V1/V2 guarded sentinels, plus independent `f64` oracles,
//! 4 compiled GPU mutants via `gpu_gate_harness.runGpuMutantSuite`, and >=60 ms warmup paired A/B/B/A.

const std = @import("std");
const qs = @import("quicksilver");
const dense = @import("turbonax_dense_int8");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("v1_sign_lut");

const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_reduce_src = @embedFile("v1_reduce_metal");
const v1_w8a16_b256_src = @embedFile("v1_w8a16_b256_metal");
const v1_w8a16_hw_src = @embedFile("v1_w8a16_hw_metal");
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

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillF32Scales(dst: []f32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        slot.* = 0.002 + (u / 65535.0) * 0.018;
    }
}

fn fillF32Range(dst: []f32, seed: u64, amp: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5 - 1.0;
        slot.* = u * amp;
    }
}

fn fillBf16(dst: []u16, seed: u64, amp: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5 - 1.0;
        slot.* = harness.f32ToBf16Bits(u * amp);
    }
}

fn fillF16(dst: []u16, seed: u64, amp: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5 - 1.0;
        const h: f16 = @floatCast(u * amp);
        slot.* = @bitCast(h);
    }
}

fn fillI32(dst: []i32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i32 = @intCast(@as(i32, @truncate(@as(i64, @bitCast(r >> 48)))));
        slot.* = raw;
    }
}

fn computeRelL2(got: []const f64, want: []const f64) f64 {
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got, want) |g, w| {
        const d = g - w;
        err_sq += d * d;
        ref_sq += w * w;
    }
    return if (ref_sq > 0.0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
}

fn readTensorElemF64(t: qs.Tensor, idx: usize) f64 {
    return switch (t.dtype) {
        .float32 => @floatCast(t.hostSlice(f32).?[idx]),
        .bfloat16 => @floatCast(bf16BitsToF32(t.hostSlice(u16).?[idx])),
        .float16 => blk: {
            const h: f16 = @bitCast(t.hostSlice(u16).?[idx]);
            break :blk @floatCast(h);
        },
        else => unreachable,
    };
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Custom(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    source: []const u8,
    header: []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    targs: []const qs.custom_kernel.TemplateBinding,
) !V1Compiled {
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn execV1Once(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    grid_th: [3]u32,
    tg_th: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, inputs, outputs, grid_th, tg_th, null);
    enc.end();
    _ = try cb.commitAndWait();
}

// ── 1. Split-K Dense Fold + Reduce Parity ────────────────────────────────────

fn foldSplitParams(sched: dense.DenseFoldSplitKSchedule) struct { bm: u32, bn: u32, swz: u5, order2d: bool } {
    return switch (sched) {
        .m2_128x64_sg8_s3 => .{ .bm = 128, .bn = 64, .swz = 3, .order2d = false },
        .m2_64x128_sg8_s3_2d => .{ .bm = 64, .bn = 128, .swz = 3, .order2d = true },
        .m2_64x128_sg8_s0 => .{ .bm = 64, .bn = 128, .swz = 0, .order2d = false },
    };
}

fn verifyDenseSplitKCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    sched: dense.DenseFoldSplitKSchedule,
    m: u32,
    n: u32,
    k: u32,
    n_splits: u32,
    out_dt: qs.DType,
    seed: u64,
    check_oracle: bool,
) !void {
    try arena.reset();
    const nb = k / 256;
    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(nb), @intCast(m) }, .float32);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    fillI8(x.hostSlice(i8).?, seed);
    fillI8(w.hostSlice(i8).?, seed + 17);
    fillF32Scales(xs.hostSlice(f32).?, seed + 33);
    fillF32Scales(ws.hostSlice(f32).?, seed + 51);

    const p_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(n_splits * m), @intCast(n) }, .float32, false);
    const p_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(n_splits * m), @intCast(n) }, .float32, true);
    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const sp = foldSplitParams(sched);
    const gemm_src = try std.fmt.allocPrint(
        allocator,
        "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define FB 256\n#define WROW 0\n" ++
            "#define BM {d}\n#define BN {d}\n#define NSG 8\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n{s}",
        .{ sp.bm, sp.bn, sp.swz, @intFromBool(sp.order2d), n_splits, v1_gemm_src },
    );
    defer allocator.free(gemm_src);

    const gemm_ins = [_]qs.Tensor{ x, w, xs, ws };
    const gemm_outs_v1 = [_]qs.Tensor{p_v1.view};
    const gemm_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n) } },
        .{ .name = "K", .value = .{ .int = @intCast(k) } },
        .{ .name = "T", .value = .{ .dtype = .float32 } },
    };
    var v1_prod = try compileV1Custom(
        allocator,
        ctx,
        "v1_dense_fold_splitk",
        &.{ "x", "w", "xs", "ws" },
        &.{"y"},
        gemm_src,
        v1_mpp_header,
        &gemm_ins,
        &gemm_outs_v1,
        &gemm_targs,
    );
    defer v1_prod.deinit(allocator);

    const red_src = try std.fmt.allocPrint(allocator, "#define TACC float\n#define INT8 0\n#define WROW 0\n{s}", .{v1_reduce_src});
    defer allocator.free(red_src);
    const red_ins_v1 = [_]qs.Tensor{p_v1.view};
    const red_outs_v1 = [_]qs.Tensor{y_v1.view};
    const red_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n) } },
        .{ .name = "S", .value = .{ .int = @intCast(n_splits) } },
        .{ .name = "T", .value = .{ .dtype = out_dt } },
    };
    var v1_red = try compileV1Custom(
        allocator,
        ctx,
        "v1_splitk_reduce_plain",
        &.{"part"},
        &.{"y"},
        red_src,
        "",
        &red_ins_v1,
        &red_outs_v1,
        &red_targs,
    );
    defer v1_red.deinit(allocator);

    const grid_tgs: u32 = switch (sched) {
        .m2_128x64_sg8_s3 => dense.foldSplitKGridTgs(128, 64, 3, false, m, n, n_splits),
        .m2_64x128_sg8_s3_2d => dense.foldSplitKGridTgs(64, 128, 3, true, m, n, n_splits),
        .m2_64x128_sg8_s0 => dense.foldSplitKGridTgs(64, 128, 0, false, m, n, n_splits),
    };
    try execV1Once(ctx, &v1_prod, &gemm_ins, &gemm_outs_v1, .{ grid_tgs * 256, 1, 1 }, .{ 256, 1, 1 });
    try execV1Once(ctx, &v1_red, &red_ins_v1, &red_outs_v1, .{ ((m * n + 255) / 256) * 256, 1, 1 }, .{ 256, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try dense.encodeDenseFoldSplitKAndReduce(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .part = p_v2.view,
            .n_splits = n_splits,
            .schedule = sched,
        }, y_v2.view);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(p_v1, p_v2, "dense_splitk.part"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "dense_splitk.y"));

    if (check_oracle) {
        const total: usize = @as(usize, m) * @as(usize, n);
        const got_f64 = try allocator.alloc(f64, total);
        defer allocator.free(got_f64);
        const ref_f64 = try allocator.alloc(f64, total);
        defer allocator.free(ref_f64);
        const x_h = x.hostSlice(i8).?;
        const w_h = w.hostSlice(i8).?;
        const xs_h = xs.hostSlice(f32).?;
        const ws_h = ws.hostSlice(f32).?;
        for (0..m) |mi| {
            for (0..n) |ni| {
                var acc: f64 = 0.0;
                for (0..nb) |bi| {
                    var dot: i64 = 0;
                    const k0 = bi * 256;
                    for (0..256) |kk| {
                        dot += @as(i64, x_h[mi * k + k0 + kk]) * @as(i64, w_h[ni * k + k0 + kk]);
                    }
                    acc += @as(f64, @floatFromInt(dot)) * @as(f64, xs_h[bi * m + mi]) * @as(f64, ws_h[bi * n + ni]);
                }
                const idx = mi * n + ni;
                ref_f64[idx] = acc;
                got_f64[idx] = readTensorElemF64(y_v2.view, idx);
            }
        }
        const rel = computeRelL2(got_f64, ref_f64);
        const lim: f64 = if (out_dt == .float32) 1e-5 else 5e-3;
        try std.testing.expect(rel <= lim);
    }
}

fn verifyReduceModeCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    mode: dense.SplitKReduceMode,
    m: u32,
    n: u32,
    n_splits: u32,
    out_dt: qs.DType,
    seed: u64,
) !void {
    try arena.reset();
    const part_dt: qs.DType = if (mode == .i32_scale) .int32 else .float32;
    const part = try arena.allocTensor(&.{ @intCast(n_splits * m), @intCast(n) }, part_dt);
    if (part_dt == .int32) fillI32(part.hostSlice(i32).?, seed) else fillF32Range(part.hostSlice(f32).?, seed, 3.0);

    var xs_opt: ?qs.Tensor = null;
    var ws_opt: ?qs.Tensor = null;
    if (mode == .i32_scale) {
        const t = try arena.allocTensor(&.{@intCast(m)}, .float32);
        fillF32Scales(t.hostSlice(f32).?, seed + 11);
        xs_opt = t;
    }
    if (mode == .wrow_f32 or mode == .i32_scale) {
        const t = try arena.allocTensor(&.{@intCast(n)}, .float32);
        fillF32Scales(t.hostSlice(f32).?, seed + 23);
        ws_opt = t;
    }

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const defs: []const u8 = switch (mode) {
        .plain_f32 => "#define TACC float\n#define INT8 0\n#define WROW 0\n",
        .wrow_f32 => "#define TACC float\n#define INT8 0\n#define WROW 1\n",
        .i32_scale => "#define TACC int32_t\n#define INT8 1\n#define WROW 0\n",
    };
    const red_src = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_reduce_src });
    defer allocator.free(red_src);

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n) } },
        .{ .name = "S", .value = .{ .int = @intCast(n_splits) } },
        .{ .name = "T", .value = .{ .dtype = out_dt } },
    };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const grid_th: [3]u32 = .{ ((m * n + 255) / 256) * 256, 1, 1 };
    switch (mode) {
        .plain_f32 => {
            const ins = [_]qs.Tensor{part};
            var v1 = try compileV1Custom(allocator, ctx, "v1_red_plain", &.{"part"}, &.{"y"}, red_src, "", &ins, &outs_v1, &targs);
            defer v1.deinit(allocator);
            try execV1Once(ctx, &v1, &ins, &outs_v1, grid_th, .{ 256, 1, 1 });
        },
        .wrow_f32 => {
            const ins = [_]qs.Tensor{ part, ws_opt.? };
            var v1 = try compileV1Custom(allocator, ctx, "v1_red_wrow", &.{ "part", "ws" }, &.{"y"}, red_src, "", &ins, &outs_v1, &targs);
            defer v1.deinit(allocator);
            try execV1Once(ctx, &v1, &ins, &outs_v1, grid_th, .{ 256, 1, 1 });
        },
        .i32_scale => {
            const ins = [_]qs.Tensor{ part, xs_opt.?, ws_opt.? };
            var v1 = try compileV1Custom(allocator, ctx, "v1_red_i32", &.{ "part", "xs", "ws" }, &.{"y"}, red_src, "", &ins, &outs_v1, &targs);
            defer v1.deinit(allocator);
            try execV1Once(ctx, &v1, &ins, &outs_v1, grid_th, .{ 256, 1, 1 });
        },
    }

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try dense.encodeDenseSplitKReduce(ctx.dev, &ctx.pipelines, &enc, .{
            .part = part,
            .xs = xs_opt,
            .ws = ws_opt,
            .y = y_v2.view,
            .n_splits = n_splits,
            .mode = mode,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "dense_splitk_reduce.y"));
}

// ── 2. NaxW8A16Core Parity (B256F single, MULTI3, ROT_X, HW RF) ──────────────

fn cfgDims(cfg: nax_int8.W8A16Cfg) struct { cb: u32, ks: u32 } {
    return switch (cfg) {
        .bn64_ks2 => .{ .cb = 2, .ks = 2 },
        .bn32_ks4 => .{ .cb = 1, .ks = 4 },
        .bn32_ks2 => .{ .cb = 1, .ks = 2 },
    };
}

fn verifyW8A16B256Single(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    m: u32,
    n: u32,
    k: u32,
    bm: nax_int8.W8A16Bm,
    cfg: nax_int8.W8A16Cfg,
    out_dt: qs.DType,
    seed: u64,
    check_oracle: bool,
) !void {
    try arena.reset();
    const nb = k / 256;
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    fillBf16(x_rot.hostSlice(u16).?, seed, 1.5);
    fillI8(wq.hostSlice(i8).?, seed + 7);
    fillF32Scales(ws.hostSlice(f32).?, seed + 19);

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const cd = cfgDims(cfg);
    const bm_u: u32 = @intFromEnum(bm);
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 0\n#define BM_TILE {d}\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ bm_u, cd.cb, cd.ks, v1_w8a16_b256_src },
    );
    defer allocator.free(src);

    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = out_dt } }};
    var v1 = try compileV1Custom(allocator, ctx, "v1_w8a16_b256", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs_v1, &targs);
    defer v1.deinit(allocator);

    const tg_th: u32 = cd.cb * cd.ks * 32;
    const bn: u32 = cd.cb * 32;
    const grid_x = ((n + bn - 1) / bn) * tg_th;
    const grid_y = (m + bm_u - 1) / bm_u;
    try execV1Once(ctx, &v1, &ins, &outs_v1, .{ grid_x, grid_y, 1 }, .{ tg_th, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeW8A16B256PreRotated(ctx.dev, &ctx.pipelines, &enc, .{
            .x_rot = x_rot,
            .wq = wq,
            .ws = ws,
            .y = y_v2.view,
            .bm = bm,
            .cfg = cfg,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "w8a16_b256_single.y"));

    if (check_oracle) {
        const total: usize = @as(usize, m) * @as(usize, n);
        const got_f64 = try allocator.alloc(f64, total);
        defer allocator.free(got_f64);
        const ref_f64 = try allocator.alloc(f64, total);
        defer allocator.free(ref_f64);
        const x_h = x_rot.hostSlice(u16).?;
        const w_h = wq.hostSlice(i8).?;
        const ws_h = ws.hostSlice(f32).?;
        for (0..m) |mi| {
            for (0..n) |ni| {
                var acc: f64 = 0.0;
                for (0..nb) |bi| {
                    var dot: f64 = 0.0;
                    const k0 = bi * 256;
                    for (0..256) |kk| {
                        dot += @as(f64, bf16BitsToF32(x_h[mi * k + k0 + kk])) * @as(f64, @floatFromInt(w_h[ni * k + k0 + kk]));
                    }
                    acc += dot * @as(f64, ws_h[bi * n + ni]);
                }
                const idx = mi * n + ni;
                ref_f64[idx] = acc;
                got_f64[idx] = readTensorElemF64(y_v2.view, idx);
            }
        }
        const rel = computeRelL2(got_f64, ref_f64);
        const lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
        try std.testing.expect(rel <= lim);
    }
}

fn verifyW8A16B256Multi3(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    m: u32,
    n: u32,
    k: u32,
    sp0: u32,
    sp1: u32,
    bm: nax_int8.W8A16Bm,
    cfg: nax_int8.W8A16Cfg,
    out_dt: qs.DType,
    seed: u64,
) !void {
    try arena.reset();
    const nb = k / 256;
    const x0 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const x1 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const x2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    fillBf16(x0.hostSlice(u16).?, seed, 1.2);
    fillBf16(x1.hostSlice(u16).?, seed + 5, 1.3);
    fillBf16(x2.hostSlice(u16).?, seed + 9, 1.4);
    fillI8(wq.hostSlice(i8).?, seed + 13);
    fillF32Scales(ws.hostSlice(f32).?, seed + 21);

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const cd = cfgDims(cfg);
    const bm_u: u32 = @intFromEnum(bm);
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 1\n#define W8A16_ROT_X 0\n#define BM_TILE {d}\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ bm_u, cd.cb, cd.ks, v1_w8a16_b256_src },
    );
    defer allocator.free(src);

    const ins = [_]qs.Tensor{ x0, x1, x2, wq, ws };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = out_dt } },
        .{ .name = "N_SPLIT0", .value = .{ .int = @intCast(sp0) } },
        .{ .name = "N_SPLIT1", .value = .{ .int = @intCast(sp1) } },
    };
    var v1 = try compileV1Custom(allocator, ctx, "v1_w8a16_b256_m3", &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs_v1, &targs);
    defer v1.deinit(allocator);

    const tg_th: u32 = cd.cb * cd.ks * 32;
    const bn: u32 = cd.cb * 32;
    try execV1Once(ctx, &v1, &ins, &outs_v1, .{ ((n + bn - 1) / bn) * tg_th, (m + bm_u - 1) / bm_u, 1 }, .{ tg_th, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeW8A16B256PreRotatedMulti3(ctx.dev, &ctx.pipelines, &enc, .{
            .x0 = x0,
            .x1 = x1,
            .x2 = x2,
            .wq = wq,
            .ws = ws,
            .y = y_v2.view,
            .n_split0 = sp0,
            .n_split1 = sp1,
            .bm = bm,
            .cfg = cfg,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "w8a16_b256_multi3.y"));
}

fn verifyW8A16B256RotX(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    m: u32,
    n: u32,
    k: u32,
    x_dt: qs.DType,
    out_dt: qs.DType,
    bm: nax_int8.W8A16Bm,
    cfg: nax_int8.W8A16Cfg,
    seed: u64,
) !void {
    try arena.reset();
    const nb = k / 256;
    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, x_dt);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    switch (x_dt) {
        .bfloat16 => fillBf16(x.hostSlice(u16).?, seed, 1.5),
        .float16 => fillF16(x.hostSlice(u16).?, seed, 1.5),
        .float32 => fillF32Range(x.hostSlice(f32).?, seed, 1.5),
        else => unreachable,
    }
    fillI8(wq.hostSlice(i8).?, seed + 7);
    fillF32Scales(ws.hostSlice(f32).?, seed + 19);

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const cd = cfgDims(cfg);
    const bm_u: u32 = @intFromEnum(bm);
    const max_m_u: u32 = if (m <= 4) 4 else 8;
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE {d}\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ bm_u, cd.cb, cd.ks, v1_w8a16_b256_src },
    );
    defer allocator.free(src);
    const rot_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ v1_mpp_header, sign_lut.SIGN_LUT_HEADER });
    defer allocator.free(rot_hdr);

    const ins = [_]qs.Tensor{ x, wq, ws };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = out_dt } },
        .{ .name = "XT", .value = .{ .dtype = x_dt } },
        .{ .name = "MAX_M", .value = .{ .int = @intCast(max_m_u) } },
    };
    var v1 = try compileV1Custom(allocator, ctx, "v1_w8a16_b256_rot", &.{ "x", "wq", "ws" }, &.{"y"}, src, rot_hdr, &ins, &outs_v1, &targs);
    defer v1.deinit(allocator);

    const tg_th: u32 = cd.cb * cd.ks * 32;
    const bn: u32 = cd.cb * 32;
    try execV1Once(ctx, &v1, &ins, &outs_v1, .{ ((n + bn - 1) / bn) * tg_th, 1, 1 }, .{ tg_th, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeW8A16B256RotX(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .wq = wq,
            .ws = ws,
            .y = y_v2.view,
            .bm = bm,
            .cfg = cfg,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "w8a16_b256_rotx.y"));
}

fn verifyW8A16Hw(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    m: u32,
    n: u32,
    k: u32,
    cfg: nax_int8.W8A16HwCfg,
    out_dt: qs.DType,
    seed: u64,
    check_oracle: bool,
) !void {
    try arena.reset();
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    fillBf16(x_rot.hostSlice(u16).?, seed, 1.5);
    fillI8(wq.hostSlice(i8).?, seed + 7);
    fillF32Scales(ws.hostSlice(f32).?, seed + 19);

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, out_dt, true);

    const cb_u: u32 = if (cfg == .bn64_ks2) 2 else 1;
    const ks_u: u32 = if (cfg == .bn64_ks2) 2 else 4;
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ cb_u, ks_u, v1_w8a16_hw_src },
    );
    defer allocator.free(src);

    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = out_dt } }};
    var v1 = try compileV1Custom(allocator, ctx, "v1_w8a16_hw", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs_v1, &targs);
    defer v1.deinit(allocator);

    const bn: u32 = cb_u * 32;
    try execV1Once(ctx, &v1, &ins, &outs_v1, .{ ((n + bn - 1) / bn) * 128, 1, 1 }, .{ 128, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeW8A16HwPreRotated(ctx.dev, &ctx.pipelines, &enc, .{
            .x_rot = x_rot,
            .wq = wq,
            .ws = ws,
            .y = y_v2.view,
            .cfg = cfg,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "w8a16_hw_single.y"));

    if (check_oracle) {
        const total: usize = @as(usize, m) * @as(usize, n);
        const got_f64 = try allocator.alloc(f64, total);
        defer allocator.free(got_f64);
        const ref_f64 = try allocator.alloc(f64, total);
        defer allocator.free(ref_f64);
        const x_h = x_rot.hostSlice(u16).?;
        const w_h = wq.hostSlice(i8).?;
        const ws_h = ws.hostSlice(f32).?;
        for (0..m) |mi| {
            for (0..n) |ni| {
                var dot: f64 = 0.0;
                for (0..k) |kk| {
                    dot += @as(f64, bf16BitsToF32(x_h[mi * k + kk])) * @as(f64, @floatFromInt(w_h[ni * k + kk]));
                }
                const idx = mi * n + ni;
                ref_f64[idx] = dot * @as(f64, ws_h[ni]);
                got_f64[idx] = readTensorElemF64(y_v2.view, idx);
            }
        }
        const rel = computeRelL2(got_f64, ref_f64);
        const lim: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
        try std.testing.expect(rel <= lim);
    }
}

fn verifyW8A16HwMulti3(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    m: u32,
    n: u32,
    k: u32,
    sp0: u32,
    sp1: u32,
    cfg: nax_int8.W8A16HwCfg,
    seed: u64,
) !void {
    try arena.reset();
    const x0 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const x1 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const x2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    fillBf16(x0.hostSlice(u16).?, seed, 1.2);
    fillBf16(x1.hostSlice(u16).?, seed + 5, 1.3);
    fillBf16(x2.hostSlice(u16).?, seed + 9, 1.4);
    fillI8(wq.hostSlice(i8).?, seed + 13);
    fillF32Scales(ws.hostSlice(f32).?, seed + 21);

    const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
    const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);

    const cb_u: u32 = if (cfg == .bn64_ks2) 2 else 1;
    const ks_u: u32 = if (cfg == .bn64_ks2) 2 else 4;
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 1\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ cb_u, ks_u, v1_w8a16_hw_src },
    );
    defer allocator.free(src);

    const ins = [_]qs.Tensor{ x0, x1, x2, wq, ws };
    const outs_v1 = [_]qs.Tensor{y_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "N_SPLIT0", .value = .{ .int = @intCast(sp0) } },
        .{ .name = "N_SPLIT1", .value = .{ .int = @intCast(sp1) } },
    };
    var v1 = try compileV1Custom(allocator, ctx, "v1_w8a16_hw_m3", &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs_v1, &targs);
    defer v1.deinit(allocator);

    const bn: u32 = cb_u * 32;
    try execV1Once(ctx, &v1, &ins, &outs_v1, .{ ((n + bn - 1) / bn) * 128, 1, 1 }, .{ 128, 1, 1 });

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeW8A16HwPreRotatedMulti3(ctx.dev, &ctx.pipelines, &enc, .{
            .x0 = x0,
            .x1 = x1,
            .x2 = x2,
            .wq = wq,
            .ws = ws,
            .y = y_v2.view,
            .n_split0 = sp0,
            .n_split1 = sp1,
            .cfg = cfg,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(y_v1, y_v2, "w8a16_hw_multi3.y"));
}

// ── 3. Compiled GPU Mutant Suite (3 cores) ───────────────────────────────────

const RedMutCtx = struct { part: qs.Tensor, y: qs.Tensor, m: u32, n: u32, s: u32 };
fn dispatchRedMut(ctx: *qs.Context, pso: qs.Pipeline, u: RedMutCtx) !void {
    const facts: qs.op_contract.Facts(dense.dense_splitk.DenseSplitKReduceArg) = .init(.{
        .part = u.part.facts(),
        .xs = null,
        .ws = null,
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&dense.dense_splitk.DENSE_SPLITK_REDUCE_CONTRACT, .metal, &facts, .{ .n_splits = u.s, .mode = .plain_f32 });
    const p: dense.graphs.DenseSplitKReduceParams = .{ .m_rows = u.m, .n_cols = u.n, .n_splits = u.s };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.part, 0);
    try enc.setTensor(u.y, 1);
    try enc.setValue(dense.graphs.DenseSplitKReduceParams, &p, 2);
    try enc.launchThreadgroups(v.ticket(), .{ (u.m * u.n + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const W8B256MutCtx = struct { x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor, m: u32, n: u32, k: u32 };
fn dispatchW8B256Mut(ctx: *qs.Context, pso: qs.Pipeline, u: W8B256MutCtx) !void {
    const facts: qs.op_contract.Facts(nax_int8.w8a16.W8A16SingleArg) = .init(.{
        .x_rot = u.x_rot.facts(),
        .wq = u.wq.facts(),
        .ws = u.ws.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&nax_int8.w8a16.W8A16_B256_SINGLE_CONTRACT, .metal, &facts, {});
    const p: nax_int8.w8a16_graphs.W8A16Params = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = u.k };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.x_rot, 0);
    try enc.setTensorReadOnly(u.wq, 1);
    try enc.setTensorReadOnly(u.ws, 2);
    try enc.setTensor(u.y, 3);
    try enc.setValue(nax_int8.w8a16_graphs.W8A16Params, &p, 4);
    try enc.launchThreadgroups(v.ticket(), .{ (u.n + 31) / 32, (u.m + 15) / 16, 1 }, .{ 128, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const W8HwMutCtx = struct { x_rot: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor, m: u32, n: u32, k: u32 };
fn dispatchW8HwMut(ctx: *qs.Context, pso: qs.Pipeline, u: W8HwMutCtx) !void {
    const facts: qs.op_contract.Facts(nax_int8.w8a16.W8A16SingleArg) = .init(.{
        .x_rot = u.x_rot.facts(),
        .wq = u.wq.facts(),
        .ws = u.ws.facts(),
        .y = u.y.facts(),
    });
    const v = try qs.op_contract.validate(&nax_int8.w8a16.W8A16_HW_SINGLE_CONTRACT, .metal, &facts, {});
    const p: nax_int8.w8a16_graphs.W8A16Params = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = u.k };
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.x_rot, 0);
    try enc.setTensorReadOnly(u.wq, 1);
    try enc.setTensorReadOnly(u.ws, 2);
    try enc.setTensor(u.y, 3);
    try enc.setValue(nax_int8.w8a16_graphs.W8A16Params, &p, 4);
    try enc.launchThreadgroups(v.ticket(), .{ (u.n + 63) / 64, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

const DenseSplitMutCtx = struct { x: qs.Tensor, w: qs.Tensor, xs: qs.Tensor, ws: qs.Tensor, part: qs.Tensor, m: u32, n: u32 };
fn dispatchDenseSplitMut(ctx: *qs.Context, pso: qs.Pipeline, u: DenseSplitMutCtx) !void {
    const facts: qs.op_contract.Facts(dense.dense_splitk.DenseFoldSplitKArg) = .init(.{
        .x = u.x.facts(),
        .w = u.w.facts(),
        .xs = u.xs.facts(),
        .ws = u.ws.facts(),
        .part = u.part.facts(),
    });
    const v = try qs.op_contract.validate(&dense.dense_splitk.DENSE_FOLD_SPLITK_CONTRACT, .metal, &facts, .{ .n_splits = 2, .schedule = .m2_128x64_sg8_s3 });
    const p: dense.graphs.DenseFoldParams = .{ .m_rows = u.m, .n_cols = u.n, .k_dim = 2048 };
    const tgs = dense.foldSplitKGridTgs(128, 64, 3, false, u.m, u.n, 2);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(u.x, 0);
    try enc.setTensorReadOnly(u.w, 1);
    try enc.setTensorReadOnly(u.xs, 2);
    try enc.setTensorReadOnly(u.ws, 3);
    try enc.setTensor(u.part, 4);
    try enc.setValue(dense.graphs.DenseFoldParams, &p, 5);
    try enc.launchThreadgroups(v.ticket(), .{ tgs, 1, 1 }, .{ 256, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
}

fn runMutantChecks(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    // 0. DenseInt8FoldCore SPLIT=2 mutant (split-K scale index offset)
    {
        try arena.reset();
        const m: u32 = 32;
        const n: u32 = 64;
        const k: u32 = 2048;
        const s: u32 = 2;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
        const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(k / 256), @intCast(m) }, .float32);
        const ws = try arena.allocTensor(&.{ @intCast(k / 256), @intCast(n) }, .float32);
        fillI8(x.hostSlice(i8).?, 0x1011);
        fillI8(w.hostSlice(i8).?, 0x1012);
        fillF32Scales(xs.hostSlice(f32).?, 0x1013);
        fillF32Scales(ws.hostSlice(f32).?, 0x1014);
        const p_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(s * m), @intCast(n) }, .float32, false);
        const p_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(s * m), @intCast(n) }, .float32, true);

        const gemm_src = try std.fmt.allocPrint(
            allocator,
            "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define FB 256\n#define WROW 0\n" ++
                "#define BM 128\n#define BN 64\n#define NSG 8\n#define BK 64\n#define SWZ 3\n#define ORDER2D 0\n#define SPLIT 2\n{s}",
            .{v1_gemm_src},
        );
        defer allocator.free(gemm_src);
        const ins = [_]qs.Tensor{ x, w, xs, ws };
        const outs = [_]qs.Tensor{p_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(n) } },
            .{ .name = "K", .value = .{ .int = @intCast(k) } },
            .{ .name = "T", .value = .{ .dtype = .float32 } },
        };
        var v1 = try compileV1Custom(allocator, ctx, "v1_mut_dense_sp2", &.{ "x", "w", "xs", "ws" }, &.{"y"}, gemm_src, v1_mpp_header, &ins, &outs, &targs);
        defer v1.deinit(allocator);
        const tgs = dense.foldSplitKGridTgs(128, 64, 3, false, m, n, s);
        try execV1Once(ctx, &v1, &ins, &outs, .{ tgs * 256, 1, 1 }, .{ 256, 1, 1 });

        const out_pairs = [_]harness.OutputPair{.{ .name = "dense_sp2.part", .v1 = p_v1, .v2 = p_v2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "dense_splitk_kb0_zero",
                .site_class = .indexing,
                .needle = "const size_t kb0 = size_t(ks) * size_t(kNb);",
                .replacement = "const size_t kb0 = 0;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            DenseSplitMutCtx,
            allocator,
            ctx,
            "DenseInt8FoldCore_Split2",
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_fn,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_msl,
            fusion_gen.dense_i8_fold_128x64_sg8_s3_k2048_sp2_f32_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .x = x, .w = w, .xs = xs, .ws = ws, .part = p_v2.view, .m = m, .n = n },
            dispatchDenseSplitMut,
        );
    }

    // 1. DenseSplitKReduceCore mutant
    {
        try arena.reset();
        const m: u32 = 32;
        const n: u32 = 64;
        const s: u32 = 4;
        const part = try arena.allocTensor(&.{ @intCast(s * m), @intCast(n) }, .float32);
        fillF32Range(part.hostSlice(f32).?, 0x1111, 2.0);
        const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
        const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);

        const red_src = try std.fmt.allocPrint(allocator, "#define TACC float\n#define INT8 0\n#define WROW 0\n{s}", .{v1_reduce_src});
        defer allocator.free(red_src);
        const ins = [_]qs.Tensor{part};
        const outs = [_]qs.Tensor{y_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(n) } },
            .{ .name = "S", .value = .{ .int = @intCast(s) } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        var v1 = try compileV1Custom(allocator, ctx, "v1_mut_red", &.{"part"}, &.{"y"}, red_src, "", &ins, &outs, &targs);
        defer v1.deinit(allocator);
        try execV1Once(ctx, &v1, &ins, &outs, .{ ((m * n + 255) / 256) * 256, 1, 1 }, .{ 256, 1, 1 });

        const out_pairs = [_]harness.OutputPair{.{ .name = "reduce.y", .v1 = y_v1, .v2 = y_v2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "dense_splitk_reduce_add_bias",
                .site_class = .reduction,
                .needle = "float acc = b.qs__op_part[size_t(idx)];\n        for (uint32_t s = 1u; s < n_splits; ++s) {\n            acc += b.qs__op_part[size_t(s) * total + size_t(idx)];",
                .replacement = "float acc = b.qs__op_part[size_t(idx)];\n        for (uint32_t s = 1u; s < n_splits; ++s) {\n            acc += b.qs__op_part[size_t(s) * total + size_t(idx)] + 1.0f;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            RedMutCtx,
            allocator,
            ctx,
            "DenseSplitKReduceCore",
            fusion_gen.dense_splitk_reduce_f32_bf16_metal_fn,
            fusion_gen.dense_splitk_reduce_f32_bf16_metal_msl,
            fusion_gen.dense_splitk_reduce_f32_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .part = part, .y = y_v2.view, .m = m, .n = n, .s = s },
            dispatchRedMut,
        );
    }

    // 2. NaxW8A16Core B256F mutant
    {
        try arena.reset();
        const m: u32 = 8;
        const n: u32 = 64;
        const k: u32 = 512;
        const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const ws = try arena.allocTensor(&.{ @intCast(k / 256), @intCast(n) }, .float32);
        fillBf16(x_rot.hostSlice(u16).?, 0x2222, 1.5);
        fillI8(wq.hostSlice(i8).?, 0x2223);
        fillF32Scales(ws.hostSlice(f32).?, 0x2224);

        const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
        const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);
        const src = try std.fmt.allocPrint(allocator, "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 0\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n{s}", .{v1_w8a16_b256_src});
        defer allocator.free(src);
        const ins = [_]qs.Tensor{ x_rot, wq, ws };
        const outs = [_]qs.Tensor{y_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
        var v1 = try compileV1Custom(allocator, ctx, "v1_mut_w8a16_b256", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs, &targs);
        defer v1.deinit(allocator);
        try execV1Once(ctx, &v1, &ins, &outs, .{ 2 * 128, 1, 1 }, .{ 128, 1, 1 });

        const out_pairs = [_]harness.OutputPair{.{ .name = "w8a16_b256.y", .v1 = y_v1, .v2 = y_v2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "w8a16_b256_fold_bias",
                .site_class = .sign_or_scale,
                .needle = "gemm_op.run(tA, tB, ct_c);\n#pragma clang loop unroll(full)\n                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {\n                            (void)row_;\n                            const float wsv = Loader::load_ws_b256(b, g, safe_col0 + col_, n_cols);\n                            acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_]);",
                .replacement = "gemm_op.run(tA, tB, ct_c);\n#pragma clang loop unroll(full)\n                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {\n                            (void)row_;\n                            const float wsv = Loader::load_ws_b256(b, g, safe_col0 + col_, n_cols);\n                            acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_] + 1.0f);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            W8B256MutCtx,
            allocator,
            ctx,
            "NaxW8A16Core_B256F",
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_msl,
            fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .x_rot = x_rot, .wq = wq, .ws = ws, .y = y_v2.view, .m = m, .n = n, .k = k },
            dispatchW8B256Mut,
        );
    }

    // 3. NaxW8A16Core HW RF mutant
    {
        try arena.reset();
        const m: u32 = 8;
        const n: u32 = 64;
        const k: u32 = 256;
        const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
        fillBf16(x_rot.hostSlice(u16).?, 0x3333, 1.5);
        fillI8(wq.hostSlice(i8).?, 0x3334);
        fillF32Scales(ws.hostSlice(f32).?, 0x3335);

        const y_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, false);
        const y_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(n) }, .bfloat16, true);
        const src = try std.fmt.allocPrint(allocator, "#define W8A16_MULTI3 0\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n{s}", .{v1_w8a16_hw_src});
        defer allocator.free(src);
        const ins = [_]qs.Tensor{ x_rot, wq, ws };
        const outs = [_]qs.Tensor{y_v1.view};
        const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
        var v1 = try compileV1Custom(allocator, ctx, "v1_mut_w8a16_hw", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs, &targs);
        defer v1.deinit(allocator);
        try execV1Once(ctx, &v1, &ins, &outs, .{ 128, 1, 1 }, .{ 128, 1, 1 });

        const out_pairs = [_]harness.OutputPair{.{ .name = "w8a16_hw.y", .v1 = y_v1, .v2 = y_v2 }};
        const muts = [_]harness.MutantExpectation{.{
            .patch = .{
                .name = "w8a16_hw_red_bias",
                .site_class = .reduction,
                .needle = "ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)];",
                .replacement = "ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)] + 10.0f;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        }};
        try harness.runGpuMutantSuite(
            W8HwMutCtx,
            allocator,
            ctx,
            "NaxW8A16Core_HW",
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_fn,
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_msl,
            fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_math_mode,
            &out_pairs,
            &muts,
            .{ .x_rot = x_rot, .wq = wq, .ws = ws, .y = y_v2.view, .m = m, .n = n, .k = k },
            dispatchW8HwMut,
        );
    }
}

// ── 4. Paired A/B/B/A Timing Helpers ─────────────────────────────────────────

const SPEED_MIN_RATIO: f64 = 0.98;
const RETRY_COPIES_PER_ARM: usize = 8;
const RETRY_PALINDROME_ROUNDS: usize = 6;
const RETRY_PALINDROME_ITERS: usize = 4;

const AbbaResult = struct {
    v1_us: f64,
    v2_us: f64,
    ratio: f64,
};

const SpeedRow = struct {
    label: []const u8,
    v1_us: f64,
    v2_us: f64,
    ratio: f64,
    is_served: bool,
    retried_8x: bool = false,
};

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn compileFreshRetryPipeline(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    base_src: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
    row_name: []const u8,
    arm_tag: []const u8,
    copy_idx: usize,
    order_idx: usize,
) !qs.Pipeline {
    const src_k = try std.fmt.allocPrint(
        allocator,
        "{s}\n// retry8x row={s} arm={s} copy={d} order={d}\nkernel void _qs_retry8x_pad_c{d}_o{d}(device int* p [[buffer(0)]]) {{ p[0] = {d}; }}\n",
        .{ base_src, row_name, arm_tag, copy_idx, order_idx, copy_idx, order_idx, order_idx },
    );
    defer allocator.free(src_k);
    return cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name_z,
        .msl_source = src_k,
        .math_mode = math_mode,
    });
}

fn timePairedAbba(
    runner: anytype,
    comptime runV1: fn (@TypeOf(runner)) anyerror!f64,
    comptime runV2: fn (@TypeOf(runner)) anyerror!f64,
) !AbbaResult {
    const t0 = monotonicNs();
    var w: usize = 0;
    while (w < harness.ABBA_WARMUP or (monotonicNs() - t0) < WARMUP_MIN_NS) : (w += 1) {
        _ = try runV1(runner);
        _ = try runV2(runner);
    }
    var a_times: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var b_times: [ABBA_CALLS_PER_ARM]f64 = undefined;
    var ai: usize = 0;
    var bi: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| {
            a_times[ai] = try runV1(runner);
            ai += 1;
            b_times[bi] = try runV2(runner);
            bi += 1;
            b_times[bi] = try runV2(runner);
            bi += 1;
            a_times[ai] = try runV1(runner);
            ai += 1;
        }
    }
    const v1_m = harness.medianUs(&a_times);
    const v2_m = harness.medianUs(&b_times);
    return .{ .v1_us = v1_m, .v2_us = v2_m, .ratio = v1_m / v2_m };
}

/// Unbiased 8-pipeline-per-arm shuffled retry used when Pass 1 falls below `SPEED_MIN_RATIO`.
/// Prints all 8 v1 and 8 v2 pipeline medians and returns the median-of-8 ratio.
fn retry8xSingleKernel(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    v1_src: []const u8,
    v1_fn: [:0]const u8,
    v2_bundle: qs.KernelBundle,
    runner: anytype,
    comptime runV1WithPso: fn (@TypeOf(runner), qs.Pipeline) anyerror!f64,
    comptime runV2WithPso: fn (@TypeOf(runner), qs.Pipeline) anyerror!f64,
) !AbbaResult {
    const TOTAL: usize = RETRY_COPIES_PER_ARM * 2;
    const Job = struct { is_v2: bool, copy_idx: usize };
    var jobs: [TOTAL]Job = undefined;
    for (0..RETRY_COPIES_PER_ARM) |c| {
        jobs[c] = .{ .is_v2 = false, .copy_idx = c };
        jobs[RETRY_COPIES_PER_ARM + c] = .{ .is_v2 = true, .copy_idx = c };
    }
    var rng = harness.splitmix64(fnv1a64(label));
    var sh_i: usize = TOTAL;
    while (sh_i > 1) {
        sh_i -= 1;
        rng = harness.splitmix64(rng +% 0x9E3779B97F4A7C15);
        const sh_j: usize = @intCast(rng % (sh_i + 1));
        const tmp = jobs[sh_i];
        jobs[sh_i] = jobs[sh_j];
        jobs[sh_j] = tmp;
    }

    var retry_caches: [TOTAL]qs.PipelineCache = undefined;
    for (0..TOTAL) |ci| retry_caches[ci] = qs.PipelineCache.init(allocator);
    defer for (&retry_caches) |*rc| rc.deinit();

    const Inst = struct { is_v2: bool, copy_idx: usize, pso: qs.Pipeline };
    var insts: [TOTAL]Inst = undefined;
    for (jobs, 0..) |job, ord| {
        const pso = if (job.is_v2)
            try compileFreshRetryPipeline(allocator, ctx.dev, &retry_caches[ord], v2_bundle.msl_source.?, v2_bundle.fn_name_z, v2_bundle.math_mode, label, "v2", job.copy_idx, ord)
        else
            try compileFreshRetryPipeline(allocator, ctx.dev, &retry_caches[ord], v1_src, v1_fn, .mlx_safe, label, "v1", job.copy_idx, ord);
        insts[ord] = .{ .is_v2 = job.is_v2, .copy_idx = job.copy_idx, .pso = pso };
    }
    for (0..TOTAL) |i| {
        for (i + 1..TOTAL) |j| {
            if (@intFromPtr(insts[i].pso.raw) == @intFromPtr(insts[j].pso.raw)) {
                return error.DuplicateRetryPipelineHandle;
            }
        }
    }

    const t0 = monotonicNs();
    var wi: usize = 0;
    while (wi < harness.ABBA_WARMUP or (monotonicNs() - t0) < WARMUP_MIN_NS) : (wi += 1) {
        for (insts) |inst| {
            _ = if (inst.is_v2) try runV2WithPso(runner, inst.pso) else try runV1WithPso(runner, inst.pso);
        }
        if (wi >= 200) break;
    }

    const N_SAMP: usize = RETRY_PALINDROME_ROUNDS * RETRY_PALINDROME_ITERS * 2;
    var samples: [TOTAL][N_SAMP]f64 = undefined;
    var counts: [TOTAL]usize = @splat(0);
    for (0..RETRY_PALINDROME_ROUNDS) |_| {
        for (0..RETRY_PALINDROME_ITERS) |_| {
            for (insts, 0..) |inst, idx| {
                samples[idx][counts[idx]] = if (inst.is_v2) try runV2WithPso(runner, inst.pso) else try runV1WithPso(runner, inst.pso);
                counts[idx] += 1;
            }
            var rev: usize = TOTAL;
            while (rev > 0) {
                rev -= 1;
                const inst = insts[rev];
                samples[rev][counts[rev]] = if (inst.is_v2) try runV2WithPso(runner, inst.pso) else try runV1WithPso(runner, inst.pso);
                counts[rev] += 1;
            }
        }
    }

    var v1_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
    var v2_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
    for (insts, 0..) |inst, idx| {
        const med = harness.medianUs(samples[idx][0..counts[idx]]);
        if (inst.is_v2) v2_meds[inst.copy_idx] = med else v1_meds[inst.copy_idx] = med;
    }
    std.debug.print("[splitk-w8a16-retry8x] {s} v1_pipes_us=[", .{label});
    for (v1_meds, 0..) |m_us, i| std.debug.print("{s}{d:.2}", .{ if (i == 0) "" else ",", m_us });
    std.debug.print("] v2_pipes_us=[", .{});
    for (v2_meds, 0..) |m_us, i| std.debug.print("{s}{d:.2}", .{ if (i == 0) "" else ",", m_us });
    const v1_m = harness.medianUs(&v1_meds);
    const v2_m = harness.medianUs(&v2_meds);
    const ratio = v1_m / v2_m;
    std.debug.print("] -> med v1={d:.2} us v2={d:.2} us ratio={d:.3}x\n", .{ v1_m, v2_m, ratio });
    return .{ .v1_us = v1_m, .v2_us = v2_m, .ratio = ratio };
}

fn measureW8A16B256Speed(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    bm: nax_int8.W8A16Bm,
    cfg: nax_int8.W8A16Cfg,
    v2_bundle: qs.KernelBundle,
    is_served: bool,
) !SpeedRow {
    try arena.reset();
    const nb = k / 256;
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    fillBf16(x_rot.hostSlice(u16).?, 0x5101, 1.0);
    fillI8(wq.hostSlice(i8).?, 0x5102);
    fillF32Scales(ws.hostSlice(f32).?, 0x5103);

    const cd = cfgDims(cfg);
    const bm_u: u32 = @intFromEnum(bm);
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 0\n#define BM_TILE {d}\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ bm_u, cd.cb, cd.ks, v1_w8a16_b256_src },
    );
    defer allocator.free(src);
    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs = [_]qs.Tensor{y1};
    const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
    var v1 = try compileV1Custom(allocator, ctx, "v1_spd_w8a16", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const tg_th: u32 = cd.cb * cd.ks * 32;
    const bn: u32 = cd.cb * 32;
    const grid_v2: [3]u32 = .{ (n + bn - 1) / bn, (m + bm_u - 1) / bm_u, 1 };
    const Runner = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        grid_v1: [3]u32,
        tg_v1: [3]u32,
        grid_v2: [3]u32,
        spec: nax_int8.W8A16B256Spec,
        m: u32,
        n: u32,
        k: u32,

        fn runV1(self: @This()) !f64 {
            return self.runV1Pso(self.v1.pso);
        }
        fn runV1Pso(self: @This(), pso: qs.Pipeline) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, &enc, pso, self.v1.gen.shape_infos, self.ins, self.outs, self.grid_v1, self.tg_v1, null);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2(self: @This()) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeW8A16B256PreRotated(self.ctx.dev, &self.ctx.pipelines, &enc, self.spec);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2Pso(self: @This(), pso: qs.Pipeline) !f64 {
            const facts: qs.op_contract.Facts(nax_int8.w8a16.W8A16SingleArg) = .init(.{
                .x_rot = self.spec.x_rot.facts(),
                .wq = self.spec.wq.facts(),
                .ws = self.spec.ws.facts(),
                .y = self.spec.y.facts(),
            });
            const v = try qs.op_contract.validate(&nax_int8.w8a16.W8A16_B256_SINGLE_CONTRACT, .metal, &facts, {});
            const p: nax_int8.w8a16_graphs.W8A16Params = .{ .m_rows = self.m, .n_cols = self.n, .k_dim = self.k };
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(self.spec.x_rot, 0);
            try enc.setTensorReadOnly(self.spec.wq, 1);
            try enc.setTensorReadOnly(self.spec.ws, 2);
            try enc.setTensor(self.spec.y, 3);
            try enc.setValue(nax_int8.w8a16_graphs.W8A16Params, &p, 4);
            try enc.launchThreadgroups(v.ticket(), self.grid_v2, self.tg_v1);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
    };
    const runner = Runner{
        .ctx = ctx,
        .v1 = &v1,
        .ins = &ins,
        .outs = &outs,
        .grid_v1 = .{ ((n + bn - 1) / bn) * tg_th, (m + bm_u - 1) / bm_u, 1 },
        .tg_v1 = .{ tg_th, 1, 1 },
        .grid_v2 = grid_v2,
        .spec = .{ .x_rot = x_rot, .wq = wq, .ws = ws, .y = y2, .bm = bm, .cfg = cfg },
        .m = m,
        .n = n,
        .k = k,
    };
    var r = try timePairedAbba(runner, Runner.runV1, Runner.runV2);
    try std.testing.expectEqualSlices(u16, y1.hostSlice(u16).?, y2.hostSlice(u16).?);
    var retried = false;
    if (r.ratio < SPEED_MIN_RATIO) {
        std.debug.print("[splitk-w8a16-abba] {s} pass1 v1={d:.2} us v2={d:.2} us ratio={d:.3}x < {d:.2}x -> retrying 8x shuffled pipelines\n", .{ label, r.v1_us, r.v2_us, r.ratio, SPEED_MIN_RATIO });
        r = try retry8xSingleKernel(allocator, ctx, label, v1.gen.source, v1.gen.fn_name_z, v2_bundle, runner, Runner.runV1Pso, Runner.runV2Pso);
        retried = true;
    }
    const status: []const u8 = if (r.ratio >= SPEED_MIN_RATIO) "PASS" else "FAIL(<0.98x)";
    std.debug.print("[splitk-w8a16-abba] {s}: v1={d:.2} us  v2={d:.2} us  ratio={d:.3}x  {s} (0-ULP)\n", .{ label, r.v1_us, r.v2_us, r.ratio, status });
    return .{ .label = label, .v1_us = r.v1_us, .v2_us = r.v2_us, .ratio = r.ratio, .is_served = is_served, .retried_8x = retried };
}

fn measureW8A16B256RotXSpeed(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    bm: nax_int8.W8A16Bm,
    cfg: nax_int8.W8A16Cfg,
    v2_bundle: qs.KernelBundle,
) !SpeedRow {
    try arena.reset();
    const nb = k / 256;
    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    fillBf16(x.hostSlice(u16).?, 0x5201, 1.0);
    fillI8(wq.hostSlice(i8).?, 0x5202);
    fillF32Scales(ws.hostSlice(f32).?, 0x5203);

    const cd = cfgDims(cfg);
    const bm_u: u32 = @intFromEnum(bm);
    const max_m_u: u32 = if (m <= 4) 4 else 8;
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define W8A16_ROT_X 1\n#define BM_TILE {d}\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ bm_u, cd.cb, cd.ks, v1_w8a16_b256_src },
    );
    defer allocator.free(src);
    const rot_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ v1_mpp_header, sign_lut.SIGN_LUT_HEADER });
    defer allocator.free(rot_hdr);
    const ins = [_]qs.Tensor{ x, wq, ws };
    const outs = [_]qs.Tensor{y1};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "MAX_M", .value = .{ .int = @intCast(max_m_u) } },
    };
    var v1 = try compileV1Custom(allocator, ctx, "v1_spd_w8a16_rotx", &.{ "x", "wq", "ws" }, &.{"y"}, src, rot_hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const tg_th: u32 = cd.cb * cd.ks * 32;
    const bn: u32 = cd.cb * 32;
    const grid_v2: [3]u32 = .{ (n + bn - 1) / bn, 1, 1 };
    const Runner = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        grid_v1: [3]u32,
        tg_v1: [3]u32,
        grid_v2: [3]u32,
        spec: nax_int8.W8A16B256RotXSpec,
        m: u32,
        n: u32,
        k: u32,

        fn runV1(self: @This()) !f64 {
            return self.runV1Pso(self.v1.pso);
        }
        fn runV1Pso(self: @This(), pso: qs.Pipeline) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, &enc, pso, self.v1.gen.shape_infos, self.ins, self.outs, self.grid_v1, self.tg_v1, null);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2(self: @This()) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeW8A16B256RotX(self.ctx.dev, &self.ctx.pipelines, &enc, self.spec);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2Pso(self: @This(), pso: qs.Pipeline) !f64 {
            const facts: qs.op_contract.Facts(nax_int8.w8a16.W8A16RotXArg) = .init(.{
                .x = self.spec.x.facts(),
                .wq = self.spec.wq.facts(),
                .ws = self.spec.ws.facts(),
                .y = self.spec.y.facts(),
            });
            const v = try qs.op_contract.validate(&nax_int8.w8a16.W8A16_B256_ROTX_CONTRACT, .metal, &facts, {});
            const p: nax_int8.w8a16_graphs.W8A16Params = .{ .m_rows = self.m, .n_cols = self.n, .k_dim = self.k };
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(self.spec.x, 0);
            try enc.setTensorReadOnly(self.spec.wq, 1);
            try enc.setTensorReadOnly(self.spec.ws, 2);
            try enc.setTensor(self.spec.y, 3);
            try enc.setValue(nax_int8.w8a16_graphs.W8A16Params, &p, 4);
            try enc.launchThreadgroups(v.ticket(), self.grid_v2, self.tg_v1);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
    };
    const runner = Runner{
        .ctx = ctx,
        .v1 = &v1,
        .ins = &ins,
        .outs = &outs,
        .grid_v1 = .{ ((n + bn - 1) / bn) * tg_th, 1, 1 },
        .tg_v1 = .{ tg_th, 1, 1 },
        .grid_v2 = grid_v2,
        .spec = .{ .x = x, .wq = wq, .ws = ws, .y = y2, .bm = bm, .cfg = cfg },
        .m = m,
        .n = n,
        .k = k,
    };
    var r = try timePairedAbba(runner, Runner.runV1, Runner.runV2);
    try std.testing.expectEqualSlices(u16, y1.hostSlice(u16).?, y2.hostSlice(u16).?);
    var retried = false;
    if (r.ratio < SPEED_MIN_RATIO) {
        std.debug.print("[splitk-w8a16-abba] {s} pass1 v1={d:.2} us v2={d:.2} us ratio={d:.3}x < {d:.2}x -> retrying 8x shuffled pipelines\n", .{ label, r.v1_us, r.v2_us, r.ratio, SPEED_MIN_RATIO });
        r = try retry8xSingleKernel(allocator, ctx, label, v1.gen.source, v1.gen.fn_name_z, v2_bundle, runner, Runner.runV1Pso, Runner.runV2Pso);
        retried = true;
    }
    const status: []const u8 = if (r.ratio >= SPEED_MIN_RATIO) "PASS" else "FAIL(<0.98x)";
    std.debug.print("[splitk-w8a16-abba] {s}: v1={d:.2} us  v2={d:.2} us  ratio={d:.3}x  {s} (0-ULP)\n", .{ label, r.v1_us, r.v2_us, r.ratio, status });
    return .{ .label = label, .v1_us = r.v1_us, .v2_us = r.v2_us, .ratio = r.ratio, .is_served = false, .retried_8x = retried };
}

fn measureW8A16HwSpeed(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    cfg: nax_int8.W8A16HwCfg,
    v2_bundle: qs.KernelBundle,
) !SpeedRow {
    try arena.reset();
    const x_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    fillBf16(x_rot.hostSlice(u16).?, 0x5301, 1.0);
    fillI8(wq.hostSlice(i8).?, 0x5302);
    fillF32Scales(ws.hostSlice(f32).?, 0x5303);

    const cb_u: u32 = switch (cfg) {
        .bn64_ks2 => 2,
        .bn32_ks4 => 1,
    };
    const ks_u: u32 = switch (cfg) {
        .bn64_ks2 => 2,
        .bn32_ks4 => 4,
    };
    const src = try std.fmt.allocPrint(
        allocator,
        "#define W8A16_MULTI3 0\n#define CB_PER_TG {d}\n#define KS_PER_TG {d}\n{s}",
        .{ cb_u, ks_u, v1_w8a16_hw_src },
    );
    defer allocator.free(src);
    const ins = [_]qs.Tensor{ x_rot, wq, ws };
    const outs = [_]qs.Tensor{y1};
    const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }};
    var v1 = try compileV1Custom(allocator, ctx, "v1_spd_w8a16_hw", &.{ "x_rot", "wq", "ws" }, &.{"y"}, src, v1_mpp_header, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const bn: u32 = cb_u * 32;
    const grid_v2: [3]u32 = .{ (n + bn - 1) / bn, 1, 1 };
    const Runner = struct {
        ctx: *qs.Context,
        v1: *const V1Compiled,
        ins: []const qs.Tensor,
        outs: []const qs.Tensor,
        grid_v1: [3]u32,
        grid_v2: [3]u32,
        spec: nax_int8.W8A16HwSpec,
        m: u32,
        n: u32,
        k: u32,

        fn runV1(self: @This()) !f64 {
            return self.runV1Pso(self.v1.pso);
        }
        fn runV1Pso(self: @This(), pso: qs.Pipeline) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, &enc, pso, self.v1.gen.shape_infos, self.ins, self.outs, self.grid_v1, .{ 128, 1, 1 }, null);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2(self: @This()) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeW8A16HwPreRotated(self.ctx.dev, &self.ctx.pipelines, &enc, self.spec);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2Pso(self: @This(), pso: qs.Pipeline) !f64 {
            const facts: qs.op_contract.Facts(nax_int8.w8a16.W8A16SingleArg) = .init(.{
                .x_rot = self.spec.x_rot.facts(),
                .wq = self.spec.wq.facts(),
                .ws = self.spec.ws.facts(),
                .y = self.spec.y.facts(),
            });
            const v = try qs.op_contract.validate(&nax_int8.w8a16.W8A16_HW_SINGLE_CONTRACT, .metal, &facts, {});
            const p: nax_int8.w8a16_graphs.W8A16Params = .{ .m_rows = self.m, .n_cols = self.n, .k_dim = self.k };
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(self.spec.x_rot, 0);
            try enc.setTensorReadOnly(self.spec.wq, 1);
            try enc.setTensorReadOnly(self.spec.ws, 2);
            try enc.setTensor(self.spec.y, 3);
            try enc.setValue(nax_int8.w8a16_graphs.W8A16Params, &p, 4);
            try enc.launchThreadgroups(v.ticket(), self.grid_v2, .{ 128, 1, 1 });
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
    };
    const runner = Runner{
        .ctx = ctx,
        .v1 = &v1,
        .ins = &ins,
        .outs = &outs,
        .grid_v1 = .{ ((n + bn - 1) / bn) * 128, 1, 1 },
        .grid_v2 = grid_v2,
        .spec = .{ .x_rot = x_rot, .wq = wq, .ws = ws, .y = y2, .cfg = cfg },
        .m = m,
        .n = n,
        .k = k,
    };
    var r = try timePairedAbba(runner, Runner.runV1, Runner.runV2);
    try std.testing.expectEqualSlices(u16, y1.hostSlice(u16).?, y2.hostSlice(u16).?);
    var retried = false;
    if (r.ratio < SPEED_MIN_RATIO) {
        std.debug.print("[splitk-w8a16-abba] {s} pass1 v1={d:.2} us v2={d:.2} us ratio={d:.3}x < {d:.2}x -> retrying 8x shuffled pipelines\n", .{ label, r.v1_us, r.v2_us, r.ratio, SPEED_MIN_RATIO });
        r = try retry8xSingleKernel(allocator, ctx, label, v1.gen.source, v1.gen.fn_name_z, v2_bundle, runner, Runner.runV1Pso, Runner.runV2Pso);
        retried = true;
    }
    const status: []const u8 = if (r.ratio >= SPEED_MIN_RATIO) "PASS" else "FAIL(<0.98x)";
    std.debug.print("[splitk-w8a16-abba] {s}: v1={d:.2} us  v2={d:.2} us  ratio={d:.3}x  {s} (0-ULP)\n", .{ label, r.v1_us, r.v2_us, r.ratio, status });
    return .{ .label = label, .v1_us = r.v1_us, .v2_us = r.v2_us, .ratio = r.ratio, .is_served = false, .retried_8x = retried };
}

fn measureDenseSplitKSpeed(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    sched: dense.DenseFoldSplitKSchedule,
    m: u32,
    n: u32,
    k: u32,
    n_splits: u32,
    v2_prod_bundle: qs.KernelBundle,
) !SpeedRow {
    try arena.reset();
    const nb = k / 256;
    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(nb), @intCast(m) }, .float32);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    const p1 = try arena.allocTensor(&.{ @intCast(n_splits * m), @intCast(n) }, .float32);
    const p2 = try arena.allocTensor(&.{ @intCast(n_splits * m), @intCast(n) }, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    fillI8(x.hostSlice(i8).?, 0x6101);
    fillI8(w.hostSlice(i8).?, 0x6102);
    fillF32Scales(xs.hostSlice(f32).?, 0x6103);
    fillF32Scales(ws.hostSlice(f32).?, 0x6104);

    const sp = foldSplitParams(sched);
    const gemm_src = try std.fmt.allocPrint(
        allocator,
        "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define FB 256\n#define WROW 0\n" ++
            "#define BM {d}\n#define BN {d}\n#define NSG 8\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define SPLIT {d}\n{s}",
        .{ sp.bm, sp.bn, sp.swz, @intFromBool(sp.order2d), n_splits, v1_gemm_src },
    );
    defer allocator.free(gemm_src);
    const gemm_ins = [_]qs.Tensor{ x, w, xs, ws };
    const gemm_outs = [_]qs.Tensor{p1};
    const gemm_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n) } },
        .{ .name = "K", .value = .{ .int = @intCast(k) } },
        .{ .name = "T", .value = .{ .dtype = .float32 } },
    };
    var v1_prod = try compileV1Custom(allocator, ctx, "v1_spd_splitk_p", &.{ "x", "w", "xs", "ws" }, &.{"y"}, gemm_src, v1_mpp_header, &gemm_ins, &gemm_outs, &gemm_targs);
    defer v1_prod.deinit(allocator);

    const red_src = try std.fmt.allocPrint(allocator, "#define TACC float\n#define INT8 0\n#define WROW 0\n{s}", .{v1_reduce_src});
    defer allocator.free(red_src);
    const red_ins = [_]qs.Tensor{p1};
    const red_outs = [_]qs.Tensor{y1};
    const red_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n) } },
        .{ .name = "S", .value = .{ .int = @intCast(n_splits) } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var v1_red = try compileV1Custom(allocator, ctx, "v1_spd_splitk_r", &.{"part"}, &.{"y"}, red_src, "", &red_ins, &red_outs, &red_targs);
    defer v1_red.deinit(allocator);

    const grid_tgs: u32 = switch (sched) {
        .m2_128x64_sg8_s3 => dense.foldSplitKGridTgs(128, 64, 3, false, m, n, n_splits),
        .m2_64x128_sg8_s3_2d => dense.foldSplitKGridTgs(64, 128, 3, true, m, n, n_splits),
        .m2_64x128_sg8_s0 => dense.foldSplitKGridTgs(64, 128, 0, false, m, n, n_splits),
    };
    const Runner = struct {
        ctx: *qs.Context,
        v1_p: *const V1Compiled,
        v1_r: *const V1Compiled,
        g_ins: []const qs.Tensor,
        g_outs: []const qs.Tensor,
        r_ins: []const qs.Tensor,
        r_outs: []const qs.Tensor,
        grid_p: [3]u32,
        grid_r: [3]u32,
        grid_tgs: u32,
        prod_spec: dense.DenseFoldSplitKSpec,
        y2: qs.Tensor,
        m: u32,
        n: u32,
        k: u32,

        fn runV1(self: @This()) !f64 {
            return self.runV1Pso(self.v1_p.pso);
        }
        fn runV1Pso(self: @This(), prod_pso: qs.Pipeline) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, &enc, prod_pso, self.v1_p.gen.shape_infos, self.g_ins, self.g_outs, self.grid_p, .{ 256, 1, 1 }, null);
            enc.memoryBarrierBuffers();
            try qs.custom_kernel.dispatchPsoRw(self.ctx.dev, &self.ctx.pipelines, &enc, self.v1_r.pso, self.v1_r.gen.shape_infos, self.r_ins, self.r_outs, self.grid_r, .{ 256, 1, 1 }, null);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2(self: @This()) !f64 {
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try dense.encodeDenseFoldSplitKAndReduce(self.ctx.dev, &self.ctx.pipelines, &enc, self.prod_spec, self.y2);
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
        fn runV2Pso(self: @This(), prod_pso: qs.Pipeline) !f64 {
            const facts: qs.op_contract.Facts(dense.dense_splitk.DenseFoldSplitKArg) = .init(.{
                .x = self.prod_spec.x.facts(),
                .w = self.prod_spec.w.facts(),
                .xs = self.prod_spec.xs.facts(),
                .ws = self.prod_spec.ws.facts(),
                .part = self.prod_spec.part.facts(),
            });
            const v = try qs.op_contract.validate(&dense.dense_splitk.DENSE_FOLD_SPLITK_CONTRACT, .metal, &facts, .{
                .n_splits = self.prod_spec.n_splits,
                .schedule = self.prod_spec.schedule,
            });
            const p: dense.graphs.DenseFoldParams = .{ .m_rows = self.m, .n_cols = self.n, .k_dim = self.k };
            var cb = try self.ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(v.ticket(), prod_pso);
            try enc.setTensorReadOnly(self.prod_spec.x, 0);
            try enc.setTensorReadOnly(self.prod_spec.w, 1);
            try enc.setTensorReadOnly(self.prod_spec.xs, 2);
            try enc.setTensorReadOnly(self.prod_spec.ws, 3);
            try enc.setTensor(self.prod_spec.part, 4);
            try enc.setValue(dense.graphs.DenseFoldParams, &p, 5);
            try enc.launchThreadgroups(v.ticket(), .{ self.grid_tgs, 1, 1 }, .{ 256, 1, 1 });
            enc.memoryBarrierBuffers();
            _ = try dense.encodeDenseSplitKReduce(self.ctx.dev, &self.ctx.pipelines, &enc, .{
                .part = self.prod_spec.part,
                .y = self.y2,
                .n_splits = self.prod_spec.n_splits,
                .mode = .plain_f32,
            });
            enc.end();
            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
        }
    };
    const runner = Runner{
        .ctx = ctx,
        .v1_p = &v1_prod,
        .v1_r = &v1_red,
        .g_ins = &gemm_ins,
        .g_outs = &gemm_outs,
        .r_ins = &red_ins,
        .r_outs = &red_outs,
        .grid_p = .{ grid_tgs * 256, 1, 1 },
        .grid_r = .{ ((m * n + 255) / 256) * 256, 1, 1 },
        .grid_tgs = grid_tgs,
        .prod_spec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .part = p2, .n_splits = n_splits, .schedule = sched },
        .y2 = y2,
        .m = m,
        .n = n,
        .k = k,
    };
    var r = try timePairedAbba(runner, Runner.runV1, Runner.runV2);
    try std.testing.expectEqualSlices(u16, y1.hostSlice(u16).?, y2.hostSlice(u16).?);
    var retried = false;
    if (r.ratio < SPEED_MIN_RATIO) {
        std.debug.print("[splitk-w8a16-abba] {s} pass1 v1={d:.2} us v2={d:.2} us ratio={d:.3}x < {d:.2}x -> retrying 8x shuffled pipelines\n", .{ label, r.v1_us, r.v2_us, r.ratio, SPEED_MIN_RATIO });
        r = try retry8xSingleKernel(allocator, ctx, label, v1_prod.gen.source, v1_prod.gen.fn_name_z, v2_prod_bundle, runner, Runner.runV1Pso, Runner.runV2Pso);
        retried = true;
    }
    const status: []const u8 = if (r.ratio >= SPEED_MIN_RATIO) "PASS" else "FAIL(<0.98x)";
    std.debug.print("[splitk-w8a16-abba] {s}: v1={d:.2} us  v2={d:.2} us  ratio={d:.3}x  {s} (0-ULP)\n", .{ label, r.v1_us, r.v2_us, r.ratio, status });
    return .{ .label = label, .v1_us = r.v1_us, .v2_us = r.v2_us, .ratio = r.ratio, .is_served = false, .retried_8x = retried };
}

// ── Tests ────────────────────────────────────────────────────────────────────

test "gpu-splitk-w8a16-parity: 0-ULP vs v1 Metal + f64 oracle + 4 GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. Split-K Dense Fold + Reduce across schedules, S in {2, 4}, edge M/N, all output dtypes
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_128x64_sg8_s3, 17, 100, 2048, 2, .bfloat16, 0x1001, true);
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_128x64_sg8_s3, 131, 2048, 4096, 4, .bfloat16, 0x1002, false);
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_64x128_sg8_s3_2d, 1, 1664, 1024, 2, .float32, 0x1003, true);
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_64x128_sg8_s3_2d, 65, 2048, 2048, 4, .float16, 0x1004, true);
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_64x128_sg8_s0, 33, 512, 1024, 2, .bfloat16, 0x1005, true);
    try verifyDenseSplitKCase(allocator, &ctx, &arena, .m2_64x128_sg8_s0, 128, 256, 2048, 4, .bfloat16, 0x1006, false);

    // 2. DenseSplitKReduceCore all 3 modes x all 3 dtypes x S in {2, 3, 4, 8, 16}
    for ([_]dense.SplitKReduceMode{ .plain_f32, .wrow_f32, .i32_scale }) |mode| {
        for ([_]qs.DType{ .bfloat16, .float16, .float32 }) |dt| {
            try verifyReduceModeCase(allocator, &ctx, &arena, mode, 17, 333, 3, dt, 0x2000 + @as(u64, @intFromEnum(mode)) * 16 + @as(u64, @intFromEnum(dt)));
        }
    }
    try verifyReduceModeCase(allocator, &ctx, &arena, .plain_f32, 1, 1, 16, .bfloat16, 0x2099);
    try verifyReduceModeCase(allocator, &ctx, &arena, .wrow_f32, 8, 256, 8, .float32, 0x209A);
    try verifyReduceModeCase(allocator, &ctx, &arena, .i32_scale, 32, 128, 4, .bfloat16, 0x209B);

    // 3. NaxW8A16Core B256F pre-rotated single (incl. served TSV L248 [32,4096]x[2048,4096], BM=8, edge N=1)
    try verifyW8A16B256Single(allocator, &ctx, &arena, 32, 2048, 4096, .bm16, .bn32_ks4, .bfloat16, 0x3001, false); // L248
    try verifyW8A16B256Single(allocator, &ctx, &arena, 1, 64, 512, .bm16, .bn64_ks2, .float32, 0x3002, true);
    try verifyW8A16B256Single(allocator, &ctx, &arena, 4, 1, 512, .bm16, .bn64_ks2, .float32, 0x3003, true); // edge N=1
    try verifyW8A16B256Single(allocator, &ctx, &arena, 20, 100, 1024, .bm16, .bn32_ks2, .float16, 0x3004, true);
    try verifyW8A16B256Single(allocator, &ctx, &arena, 7, 100, 2048, .bm8, .bn64_ks2, .bfloat16, 0x3005, true);
    try verifyW8A16B256Single(allocator, &ctx, &arena, 5, 100, 512, .bm8, .bn32_ks4, .float32, 0x3006, true);
    try verifyW8A16B256Single(allocator, &ctx, &arena, 8, 64, 512, .bm8, .bn32_ks2, .bfloat16, 0x3007, true);

    // 4. NaxW8A16Core B256F MULTI3
    try verifyW8A16B256Multi3(allocator, &ctx, &arena, 1, 192, 512, 64, 128, .bm16, .bn64_ks2, .bfloat16, 0x3101);
    try verifyW8A16B256Multi3(allocator, &ctx, &arena, 24, 192, 1024, 64, 128, .bm16, .bn32_ks4, .float32, 0x3102);
    try verifyW8A16B256Multi3(allocator, &ctx, &arena, 8, 192, 512, 32, 128, .bm16, .bn32_ks2, .float16, 0x3103);
    try verifyW8A16B256Multi3(allocator, &ctx, &arena, 5, 192, 512, 64, 128, .bm8, .bn64_ks2, .bfloat16, 0x3104);

    // 5. NaxW8A16Core B256F inline ROT_X (bf16 M<=4 & M=5..8, BM=16 & BM=8, f16, f32, edge N=1)
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 1, 64, 512, .bfloat16, .bfloat16, .bm16, .bn64_ks2, 0x3201);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 4, 100, 2048, .bfloat16, .bfloat16, .bm16, .bn32_ks4, 0x3202);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 7, 100, 512, .bfloat16, .bfloat16, .bm16, .bn32_ks2, 0x3203);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 8, 1, 512, .bfloat16, .float32, .bm16, .bn64_ks2, 0x3204);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 4, 100, 512, .bfloat16, .bfloat16, .bm8, .bn64_ks2, 0x3205);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 6, 100, 512, .bfloat16, .bfloat16, .bm8, .bn32_ks4, 0x3206);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 3, 64, 512, .float16, .float16, .bm16, .bn64_ks2, 0x3207);
    try verifyW8A16B256RotX(allocator, &ctx, &arena, 5, 100, 512, .float32, .float32, .bm16, .bn32_ks4, 0x3208);

    // 6. NaxW8A16Core HW RF (single + MULTI3, K=64/512, edge N=1)
    try verifyW8A16Hw(allocator, &ctx, &arena, 1, 64, 64, .bn64_ks2, .bfloat16, 0x3301, true);
    try verifyW8A16Hw(allocator, &ctx, &arena, 16, 100, 512, .bn32_ks4, .float32, 0x3302, true);
    try verifyW8A16Hw(allocator, &ctx, &arena, 4, 1, 256, .bn64_ks2, .float16, 0x3303, true);
    try verifyW8A16HwMulti3(allocator, &ctx, &arena, 8, 192, 512, 64, 128, .bn64_ks2, 0x3304);
    try verifyW8A16HwMulti3(allocator, &ctx, &arena, 16, 192, 256, 32, 128, .bn32_ks4, 0x3305);

    // 7. Compiled GPU kernel mutants
    try runMutantChecks(allocator, &ctx, &arena);
    std.debug.print("[splitk-w8a16-parity] ALL 0-ULP + f64 oracle + 4 GPU mutants PASS\n", .{});
}

test "gpu-splitk-w8a16-abba: paired speed gate against verbatim v1 Metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const b_l248: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_w8a16_b256_bm16_bn32_ks4_bf16_metal_math_mode,
    };
    const b_b256_m8: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_w8a16_b256_bm16_bn64_ks2_bf16_metal_math_mode,
    };
    const b_bm8: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_w8a16_b256_bm8_bn32_ks2_bf16_metal_math_mode,
    };
    const b_rotx: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16_metal_math_mode,
    };
    const b_hw: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_fn,
        .msl_source = fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_msl,
        .math_mode = fusion_gen.nax_int8_w8a16_hw_bn64_ks2_bf16_metal_math_mode,
    };
    const b_sp2: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_fn,
        .msl_source = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_msl,
        .math_mode = fusion_gen.dense_i8_fold_64x128_sg8_s3_2d_k4096_sp2_f32_metal_math_mode,
    };
    const b_sp4: qs.KernelBundle = .{
        .fn_name_z = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_fn,
        .msl_source = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_msl,
        .math_mode = fusion_gen.dense_i8_fold_128x64_sg8_s3_k4096_sp4_f32_metal_math_mode,
    };

    const rows = [_]SpeedRow{
        try measureW8A16B256Speed(allocator, &ctx, &arena, "L248_w8a16_b256_m32_n2048_k4096_bn32_ks4", 32, 2048, 4096, .bm16, .bn32_ks4, b_l248, true),
        try measureW8A16B256Speed(allocator, &ctx, &arena, "w8a16_b256_m8_n2048_k2048_bn64_ks2", 8, 2048, 2048, .bm16, .bn64_ks2, b_b256_m8, false),
        try measureW8A16B256Speed(allocator, &ctx, &arena, "w8a16_b256_bm8_m4_n2048_k2048_bn32_ks2", 4, 2048, 2048, .bm8, .bn32_ks2, b_bm8, false),
        try measureW8A16B256RotXSpeed(allocator, &ctx, &arena, "w8a16_rotx_m4_n2048_k2048_bn32_ks4", 4, 2048, 2048, .bm16, .bn32_ks4, b_rotx),
        try measureW8A16HwSpeed(allocator, &ctx, &arena, "w8a16_hw_m8_n2048_k2048_bn64_ks2", 8, 2048, 2048, .bn64_ks2, b_hw),
        try measureDenseSplitKSpeed(allocator, &ctx, &arena, "dense_fold_splitk2_m256_n2048_k4096", .m2_64x128_sg8_s3_2d, 256, 2048, 4096, 2, b_sp2),
        try measureDenseSplitKSpeed(allocator, &ctx, &arena, "dense_fold_splitk4_m128_n2048_k4096", .m2_128x64_sg8_s3, 128, 2048, 4096, 4, b_sp4),
    };

    var failures: usize = 0;
    var served_failures: usize = 0;
    for (rows) |row| {
        if (!std.math.isFinite(row.ratio) or row.ratio < SPEED_MIN_RATIO) {
            failures += 1;
            if (row.is_served) served_failures += 1;
            std.debug.print("[splitk-w8a16-abba] FAIL row={s} served={} v1={d:.2} us v2={d:.2} us ratio={d:.3}x (< {d:.2}x)\n", .{
                row.label, row.is_served, row.v1_us, row.v2_us, row.ratio, SPEED_MIN_RATIO,
            });
        }
    }
    std.debug.print("[splitk-w8a16-abba] SUMMARY: rows={d}/{d} failed={d} served_failed={d} min_ratio={d:.2}x\n", .{
        rows.len - failures, rows.len, failures, served_failures, SPEED_MIN_RATIO,
    });
    if (failures > 0) return error.SpeedRegression;
}
