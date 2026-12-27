// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, CPU Oracle, Kernel-Code Mutants & PairedGate Speed Gate for
//! `DenseInt8NarrowRfCore` (`src/w8a8/hint8_nax_narrow.metal`, `IS_BLOCK == 0`, `NARROW_OP == 1`).
//!
//! Covers the 2 Inkling 2 Mini served narrow-RF graphs (`16x64_sg4_bf16`, `32x64_sg4_bf16`)
//! with 0-ULP parity vs live v1 Metal source, exact CPU oracle, signed int8 extremes & edge
//! scales, 3 compiled GPU kernel mutants, and `microbench_core.PairedGate` timing.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const mb = @import("microbench_core");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");

const nrf = dense.narrow_rf_dispatch;
const v1_narrow_src = @embedFile("ref/v1/w8a8/hint8_nax_narrow.metal");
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
        .bfloat16 => std.mem.sliceAsBytes(t.hostSlice(u16).?),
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

fn checkCpuOracle(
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
    const got_s = got.hostSlice(u16).?;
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
            const exp = f32ToBf16Rne(val);
            const g = got_s[mi * n + ni];
            if (exp != g) {
                std.debug.print("FAIL oracle {s} ({d},{d}): exp=0x{x:0>4} got=0x{x:0>4}\n", .{ label, mi, ni, exp, g });
                return error.OracleMismatch;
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
    bm: u32,
    tag: []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define NARROW_OP 1\n#define IS_BLOCK 0\n#define BM {d}\n#define BN 64\n#define NSG 4\n",
        .{bm},
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_narrow_src });
    defer allocator.free(src_full);

    var name_buf: [128]u8 = undefined;
    const kern_name = try std.fmt.bufPrint(&name_buf, "v1_narrow_rf_bm{d}_bn64_sg4_{s}", .{ bm, tag });

    const in_names = [_][]const u8{ "xq", "wq", "xs", "ws" };
    const out_names = [_][]const u8{"y"};
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kern_name,
        .input_names = &in_names,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn findTableRow(bm: u32) ?usize {
    for (nrf.NARROW_RF_TABLE, 0..) |row, i| {
        if (row.bm == bm) return i;
    }
    return null;
}

const FillKind = enum { random, all_neg128, edge_scales };

fn runParityCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    seed: u64,
    fill: FillKind,
    check_oracle: bool,
) !usize {
    const bm = nrf.selectNarrowBm(m);
    const ridx = findTableRow(bm) orelse return error.RowNotFound;
    const bundle = nrf.NARROW_RF_TABLE[ridx].bundle;

    try arena.reset();
    const xq = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const xs = try arena.allocTensor(&.{@intCast(m)}, .float32);
    const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);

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
    var v1 = try compileV1NarrowRf(allocator, ctx, bm, "par", &ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = nrf.narrowRfGridTgs(m, n, bm);
    const grid_th: [3]u32 = .{ tgs * nrf.TG_THREADS, 1, 1 };
    const tg_th: [3]u32 = .{ nrf.TG_THREADS, 1, 1 };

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
        try checkCpuOracle(label, xq, wq, xs, ws, y2, m, n, k);
    }
    return ridx;
}

test "gpu-narrow-rf-parity: 2 served graphs 0-ULP + CPU oracle + boundary/extremes + 3 GPU mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    var covered: [nrf.NARROW_RF_TABLE.len]bool = @splat(false);

    // 1. Cover both served graphs with exact CPU oracle
    covered[try runParityCase(allocator, &ctx, &arena, "nrf_16x64_sg4_bf16_m11", 11, 320, 512, 0x9101, .random, true)] = true;
    covered[try runParityCase(allocator, &ctx, &arena, "nrf_32x64_sg4_bf16_m25", 25, 320, 512, 0x9102, .random, true)] = true;

    for (covered, 0..) |hit, i| {
        if (!hit) {
            std.debug.print("FAIL uncovered NARROW_RF_TABLE row {d} ({s})\n", .{
                i, dense.common.graphNameFromBundle(nrf.NARROW_RF_TABLE[i].bundle),
            });
            return error.UncoveredGraphRow;
        }
    }

    // 2. Real Inkling 2 Mini served shapes (trunk w6/q4/o + LM head), M=1..32 boundaries,
    //    K=65536 all-neg128 extremes, and edge scales (-0.0, tiny, huge, negative)
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m1_ink2_w6", 1, 8640, 2304, 0x9701, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m9_ink2_w6", 9, 8640, 2304, 0x9702, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m16_ink2_q4", 16, 6592, 2304, 0x9703, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m17_ink2_o", 17, 2304, 3072, 0x9704, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m32_ink2_w6", 32, 8640, 2304, 0x9705, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m16_ink2_lmhead", 16, 201024, 2304, 0x9706, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m32_ink2_lmhead", 32, 201024, 2304, 0x9707, .random, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m16_k65536_all_neg128", 16, 128, 65536, 0x9708, .all_neg128, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m32_k65536_all_neg128", 32, 128, 65536, 0x9709, .all_neg128, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m16_edge_scales", 16, 256, 512, 0x970A, .edge_scales, false);
    _ = try runParityCase(allocator, &ctx, &arena, "nrf_m32_edge_scales", 32, 256, 512, 0x970B, .edge_scales, false);

    // 3. Three compiled GPU kernel-code mutants (BM=16 scale, BM=16 SG-reduction, BM=32 full-tile store)
    {
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();
        const empty_fc: qs.FnConstants = .{};

        // Mutant 1 & 2: BM=16 scale bug + SG-reduction bug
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
        const sp16: nrf.DenseNarrowRfSpec = .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y_ok };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRf(ctx.dev, &ctx.pipelines, &enc, sp16);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const b16 = nrf.lookupBundle(16).?;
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
            \\                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, m0 + row_)) * Loader::read_ws(b, n0 + col_);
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
            \\                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, m0 + row_)) * Loader::read_ws(b, n0 + col_) + 1.0f;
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
            .site_class = .reduction,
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
        const sp32: nrf.DenseNarrowRfSpec = .{ .xq = xq32, .wq = wq32, .xs = xs32, .ws = ws32, .y = y32_ok };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nrf.encodeDenseNarrowRf(ctx.dev, &ctx.pipelines, &enc, sp32);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const b32 = nrf.lookupBundle(32).?;
        const pso_m3 = try harness.compileMutatedMslWithCache(allocator, ctx.dev, &mut_cache, b32.fn_name_z, b32.msl_source.?, b32.math_mode, &empty_fc, .{
            .name = "narrow_rf_bm32_full_store",
            .site_class = .sign_or_scale,
            .needle =
            \\                if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, m0 + row_)) * Loader::read_ws(b, n0 + col_));
            ,
            .replacement =
            \\                if (all_held) {
            \\#pragma clang loop unroll(full)
            \\                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
            \\                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, m0 + row_)) * Loader::read_ws(b, n0 + col_) + 1.0f);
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
    }

    std.debug.print("[NARROW-RF-PARITY] 2/2 graphs + CPU oracle + M=1..32 Inkling 2 shapes + K=65536 extremes + edge scales + 3/3 mutants PASS\n", .{});
}

test "gpu-narrow-rf-paired: 2 served Inkling 2 forms PairedGate speed gate" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const PairedCase = struct {
        label: []const u8,
        ctl_label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        seed: u64,
    };

    const cases = [_]PairedCase{
        .{ .label = "ink2_w6_16x8640x2304_16x64", .ctl_label = "ctl_16x8640x2304_16x64", .m = 16, .n = 8640, .k = 2304, .seed = 0xC101 },
        .{ .label = "ink2_w6_32x8640x2304_32x64", .ctl_label = "ctl_32x8640x2304_32x64", .m = 32, .n = 8640, .k = 2304, .seed = 0xC201 },
    };

    const cfg: mb.GateConfig = .{
        .rounds = 11,
        .min_cb_ns = 2_000_000.0,
        .max_noise_retries = 3,
    };

    var pg: mb.PairedGate = .{};

    for (cases) |tc| {
        const bm = nrf.selectNarrowBm(tc.m);
        const bundle = nrf.lookupBundle(bm) orelse return error.RowNotFound;

        try arena.reset();
        const xq = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.k) }, .int8);
        const wq = try arena.allocTensor(&.{ @intCast(tc.n), @intCast(tc.k) }, .int8);
        const xs = try arena.allocTensor(&.{@intCast(tc.m)}, .float32);
        const ws = try arena.allocTensor(&.{@intCast(tc.n)}, .float32);
        const y = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.n) }, .bfloat16);

        fillI8(xq, tc.seed);
        fillI8(wq, tc.seed + 1);
        fillF32Scales(xs, tc.seed + 2, false);
        fillF32Scales(ws, tc.seed + 3, false);

        const ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const outs = [_]qs.Tensor{y};

        // Two independently compiled v1 pipelines (for honest control A vs B) + v2 pipeline.
        var v1_a = try compileV1NarrowRf(allocator, &ctx, bm, "a", &ins, &outs);
        defer v1_a.deinit(allocator);
        var v1_b = try compileV1NarrowRf(allocator, &ctx, bm, "b", &ins, &outs);
        defer v1_b.deinit(allocator);
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);

        const tgs = nrf.narrowRfGridTgs(tc.m, tc.n, bm);
        const grid_th: [3]u32 = .{ tgs * nrf.TG_THREADS, 1, 1 };
        const tg_th: [3]u32 = .{ nrf.TG_THREADS, 1, 1 };
        const spec: nrf.DenseNarrowRfSpec = .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y };

        const Arm = struct {
            ctx: *qs.Context,
            v1_a: *const V1Compiled,
            v1_b: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [4]qs.Tensor,
            spec: nrf.DenseNarrowRfSpec,
            grid_th: [3]u32,
            tg_th: [3]u32,

            fn submitV1(a: *const @This(), v1: *const V1Compiled, batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                const a_outs = [_]qs.Tensor{a.spec.y};
                for (0..batch) |k| {
                    try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
                    if (k + 1 < batch) enc.memoryBarrierBuffers();
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            fn runOldA(a: *const @This(), batch: usize) anyerror!void {
                return a.submitV1(a.v1_a, batch);
            }

            fn runOldB(a: *const @This(), batch: usize) anyerror!void {
                return a.submitV1(a.v1_b, batch);
            }

            fn runNew(a: *const @This(), batch: usize) anyerror!void {
                var cb = try a.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..batch) |k| {
                    _ = try nrf.encodeDenseNarrowRfWithPso(a.ctx.dev, &enc, a.pso_v2, a.spec);
                    if (k + 1 < batch) enc.memoryBarrierBuffers();
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
        };

        const arm: Arm = .{
            .ctx = &ctx,
            .v1_a = &v1_a,
            .v1_b = &v1_b,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = grid_th,
            .tg_th = tg_th,
        };
        const pbufs = [_]mb.ParityBuffer{harness.parityBuffer("narrow_rf.y", y)};

        _ = try pg.time(allocator, .control, tc.ctl_label, &arm, Arm.runOldA, Arm.runOldB, &pbufs, cfg);
        _ = try pg.time(allocator, .pair, tc.label, &arm, Arm.runOldA, Arm.runNew, &pbufs, cfg);
    }

    try pg.finish(cases.len, "narrow_rf");
    try harness.doneSpeedGate();
    speed_done = true;
}
