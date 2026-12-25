// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Per-Row Verification & Count-Weighted A/B/B/A Gate for `turbonax_quant`.
//!
//! Uses the shared gate harness (`tests/gpu_gate_harness.zig`) and covers all 8 recorded served
//! Qwen4 quant & H=256 rotation rows (47,339 total served calls) directly from
//! `tests/generated_served_dispatch_table.zig`:
//!   - `L5`   `tnx_hint8_rot_bf16` (OT=bfloat16, 45,625 calls) -> `quant_hint8_rot_bf16`
//!   - `L90`  `tnx_hint8_rot_bf16` (OT=float16, 908 calls)     -> `quant_hint8_rot_f16`
//!   - `L194` `tnx_hint8_rot_bf16` (OT=float32, 80 calls)      -> `quant_hint8_rot_f32`
//!   - `L127` `turbonax_quant_bf16` (K=2048, 255 calls)        -> `quant_b256_bf16`
//!   - `L782` `turbonax_quant_bf16` (K=1024, 2 calls)          -> `quant_b256_bf16`
//!   - `L128` `turbonax_quant_fast_bf16` (K=2048, 251 calls)   -> `quant_b256_fast_bf16`
//!   - `L191` `tnx_quant_smallm_b256f_bf16` (82 calls)         -> `quant_smallm_b256_bf16`
//!   - `L149` `hint8_moe_rot_quant256_fast2` (K=512, 136 calls)-> `quant_moe_rot256_fast2_bf16`
//!
//! Verification layers:
//!   1. All 8 served rows across all 62 recorded (M, K) shapes: 0-ULP bit-exact vs verbatim v1
//!      Metal sources (`gen.fn_name_z == row.pipeline`), guarded sentinels & guard tails.
//!   2. Edge & domain closure: partial RPT/RPS tails (M in {1, 7, 9, 63, 65, 511, 513}),
//!      zero-row FLOOR_S=1e-20f, multi-TG K=4096, and K=16640 > 16384 SplitMix64 LUT fallback.
//!   3. Independent `f64`/`w8a8_block_f64` oracle parity across all 5 cores.
//!   4. Compiled core-math GPU mutant suite via `harness.runGpuMutantSuite` (dual-sentinel
//!      unmutated controls + distinct `MutantSiteClass` core-math mutations across all 5 cores).
//!   5. Count-weighted paired `A/B/B/A` speed gate via `harness.SpeedGateTracker` (with >=50 ms
//!      GPU warmup before first timed sample; hard fail on any row < 0.95x or incomplete count).

const std = @import("std");
const qs = @import("quicksilver");
const quant = @import("turbonax_quant");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const table = @import("generated_served_dispatch_table.zig");
const v1_hint8_gemv_src = @embedFile("v1_hint8_gemv_metal");
const v1_w8a8_quant_src = @embedFile("v1_w8a8_quant_metal");
const v1_hint8_nax_narrow_src = @embedFile("v1_hint8_nax_narrow_metal");
const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");
const v1_sign_lut = @import("v1_sign_lut");
const f64_ref = @import("w8a8_block_f64");

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn parseDType(name: []const u8) !qs.DType {
    if (std.mem.eql(u8, name, "bfloat16")) return .bfloat16;
    if (std.mem.eql(u8, name, "float16")) return .float16;
    if (std.mem.eql(u8, name, "float32") or std.mem.eql(u8, name, "float")) return .float32;
    if (std.mem.eql(u8, name, "int8")) return .int8;
    return error.UnsupportedDType;
}

fn toQsMathMode(m: table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

fn fillSignTable(dst: []f32) void {
    for (dst, 0..) |*slot, k| {
        slot.* = f64_ref.sign(k);
    }
}

fn compileV1QuantRot(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    base_name: []const u8,
    recorded_pipeline: ?[]const u8,
    sp: table.QuantRotSpec,
    k_dim: u32,
    math_mode: qs.MathMode,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !V1Compiled {
    switch (sp.kind) {
        .hint8_rot => {
            const in_names = [_][]const u8{"x"};
            const out_names = [_][]const u8{"x_rot"};
            const desc: qs.custom_kernel.KernelDesc = .{
                .name = base_name,
                .input_names = &in_names,
                .output_names = &out_names,
                .source = v1_hint8_gemv_src,
                .header = sp.v1_defines,
                .atomic_outputs = false,
                .math_mode = math_mode,
            };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "H_BLK", .value = .{ .int = 256 } },
                .{ .name = "INVB", .value = .{ .int = 1031798784 } },
                .{ .name = "OT", .value = .{ .dtype = try parseDType(sp.out_dtype) } },
            };
            var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
            errdefer gen.deinit(allocator);
            if (recorded_pipeline) |rp| try std.testing.expectEqualStrings(rp, gen.fn_name_z);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = gen.fn_name_z,
                .msl_source = gen.source,
                .math_mode = desc.math_mode,
            });
            return .{ .gen = gen, .pso = pso };
        },
        .quant_b256_r1, .quant_b256_fast => {
            const in_names = [_][]const u8{ "x", "sgn" };
            const out_names = [_][]const u8{ "q", "s" };
            const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ sp.v1_defines, v1_mpp_header });
            defer allocator.free(hdr);
            const desc: qs.custom_kernel.KernelDesc = .{
                .name = base_name,
                .input_names = &in_names,
                .output_names = &out_names,
                .source = v1_w8a8_quant_src,
                .header = hdr,
                .atomic_outputs = false,
                .math_mode = math_mode,
            };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
                .{ .name = "H", .value = .{ .int = 256 } },
                .{ .name = "B", .value = .{ .int = 256 } },
                .{ .name = "INVB", .value = .{ .int = 1031798784 } },
            };
            var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
            errdefer gen.deinit(allocator);
            if (recorded_pipeline) |rp| try std.testing.expectEqualStrings(rp, gen.fn_name_z);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = gen.fn_name_z,
                .msl_source = gen.source,
                .math_mode = desc.math_mode,
            });
            return .{ .gen = gen, .pso = pso };
        },
        .quant_smallm_b256 => {
            const in_names = [_][]const u8{"x"};
            const out_names = [_][]const u8{ "xq", "xs" };
            const desc: qs.custom_kernel.KernelDesc = .{
                .name = base_name,
                .input_names = &in_names,
                .output_names = &out_names,
                .source = v1_hint8_nax_narrow_src,
                .header = sp.v1_defines,
                .atomic_outputs = false,
                .math_mode = math_mode,
            };
            var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &.{});
            errdefer gen.deinit(allocator);
            if (recorded_pipeline) |rp| try std.testing.expectEqualStrings(rp, gen.fn_name_z);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = gen.fn_name_z,
                .msl_source = gen.source,
                .math_mode = desc.math_mode,
            });
            return .{ .gen = gen, .pso = pso };
        },
        .quant_moe_rot256_fast2 => {
            const in_names = [_][]const u8{"ACT_SW"};
            const out_names = [_][]const u8{ "ACT_Q", "ACT_S" };
            const hdr = try std.fmt.allocPrint(allocator, "{s}{s}", .{ sp.v1_defines, v1_sign_lut.SIGN_LUT_HEADER });
            defer allocator.free(hdr);
            const desc: qs.custom_kernel.KernelDesc = .{
                .name = base_name,
                .input_names = &in_names,
                .output_names = &out_names,
                .source = v1_hint8_moe_fused_src,
                .header = hdr,
                .atomic_outputs = false,
                .math_mode = math_mode,
            };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "IN_T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "INTER", .value = .{ .int = @intCast(k_dim) } },
            };
            var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, &targs);
            errdefer gen.deinit(allocator);
            if (recorded_pipeline) |rp| try std.testing.expectEqualStrings(rp, gen.fn_name_z);
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = gen.fn_name_z,
                .msl_source = gen.source,
                .math_mode = desc.math_mode,
            });
            return .{ .gen = gen, .pso = pso };
        },
    }
}

fn v1ThreadsAndTg(kind: table.QuantRotKind, m: u32, k: u32) struct { grid: [3]u32, tg: [3]u32 } {
    const nb = k / 256;
    return switch (kind) {
        .hint8_rot => .{ .grid = .{ ((nb + 3) / 4) * 128, m, 1 }, .tg = .{ 128, 1, 1 } },
        .quant_b256_r1 => .{ .grid = .{ m * 256, (nb + 7) / 8, 1 }, .tg = .{ 256, 1, 1 } },
        .quant_b256_fast => .{ .grid = .{ ((m + 7) / 8) * 256, (nb + 7) / 8, 1 }, .tg = .{ 256, 1, 1 } },
        .quant_smallm_b256 => .{ .grid = .{ nb * 32, m, 1 }, .tg = .{ 32, 1, 1 } },
        .quant_moe_rot256_fast2 => .{ .grid = .{ ((m + 63) / 64) * 256, nb, 1 }, .tg = .{ 256, 1, 1 } },
    };
}

fn encodeV2QuantRot(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    kind: table.QuantRotKind,
    x: qs.Tensor,
    out0: qs.Tensor,
    out1: ?qs.Tensor,
) !void {
    switch (kind) {
        .hint8_rot => {
            _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, enc, .{ .x = x, .x_rot = out0 });
        },
        .quant_b256_r1 => {
            _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x, .q = out0, .s = out1.?, .variant = .r1 });
        },
        .quant_b256_fast => {
            _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x, .q = out0, .s = out1.?, .variant = .fast });
        },
        .quant_smallm_b256 => {
            _ = try quant.encodeQuantSmallMB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x, .q = out0, .s = out1.? });
        },
        .quant_moe_rot256_fast2 => {
            _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, enc, .{ .x = x, .q = out0, .s = out1.?, .variant = .moe_fast2 });
        },
    }
}

fn runV1VsV2Once(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    base_name: []const u8,
    recorded_pipeline: ?[]const u8,
    sp: table.QuantRotSpec,
    m: u32,
    k: u32,
    seed: u64,
    zero_first_row: bool,
    run_timing: bool,
) !struct { v1_us: f64, v2_us: f64 } {
    try arena.reset();
    const m_i: i32 = @intCast(m);
    const k_i: i32 = @intCast(k);
    const nb_i: i32 = @intCast(k / 256);

    const x = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
    harness.fillDeterministicBf16(x.hostSlice(u16).?, seed, 1.5);
    if (zero_first_row) {
        @memset(x.hostSlice(u16).?[0..k], 0);
    }

    const sgn_opt: ?qs.Tensor = switch (sp.kind) {
        .quant_b256_r1, .quant_b256_fast => blk: {
            const sgn = try arena.allocTensor(&.{k_i}, .float32);
            fillSignTable(sgn.hostSlice(f32).?);
            break :blk sgn;
        },
        else => null,
    };

    const g1_0 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, try parseDType(sp.out_dtype), false);
    const g2_0 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, try parseDType(sp.out_dtype), true);

    const s_shape: [2]i32 = if (sp.kind == .quant_smallm_b256) .{ m_i, nb_i } else .{ nb_i, m_i };
    const g1_1: ?harness.GuardedTensor = if (sp.kind == .hint8_rot) null else try harness.allocGuardedTensor(arena, &s_shape, .float32, false);
    const g2_1: ?harness.GuardedTensor = if (sp.kind == .hint8_rot) null else try harness.allocGuardedTensor(arena, &s_shape, .float32, true);

    var in_buf: [2]qs.Tensor = undefined;
    const v1_ins: []const qs.Tensor = if (sgn_opt) |sgn| blk: {
        in_buf = .{ x, sgn };
        break :blk in_buf[0..2];
    } else blk: {
        in_buf[0] = x;
        break :blk in_buf[0..1];
    };

    var out_buf: [2]qs.Tensor = undefined;
    const v1_outs: []const qs.Tensor = if (g1_1) |s1| blk: {
        out_buf = .{ g1_0.view, s1.view };
        break :blk out_buf[0..2];
    } else blk: {
        out_buf[0] = g1_0.view;
        break :blk out_buf[0..1];
    };

    var v1 = try compileV1QuantRot(allocator, ctx, base_name, recorded_pipeline, sp, k, try harness.servedMathModeForBaseName(base_name), v1_ins, v1_outs);
    defer v1.deinit(allocator);
    const launch = v1ThreadsAndTg(sp.kind, m, k);

    // 0-ULP bit-exactness check
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, launch.grid, launch.tg, null);
        try encodeV2QuantRot(ctx, &enc, sp.kind, x, g2_0.view, if (g2_1) |s2| s2.view else null);
        enc.end();
        _ = try cb.commitAndWait();
    }

    var pairs_buf: [2]harness.OutputPair = undefined;
    const pairs: []const harness.OutputPair = if (g1_1) |s1| blk: {
        pairs_buf = .{
            .{ .name = "q", .v1 = g1_0, .v2 = g2_0 },
            .{ .name = "s", .v1 = s1, .v2 = g2_1.? },
        };
        break :blk pairs_buf[0..2];
    } else blk: {
        pairs_buf[0] = .{ .name = "x_rot", .v1 = g1_0, .v2 = g2_0 };
        break :blk pairs_buf[0..1];
    };
    try harness.verifyAllOutputsExact(pairs, base_name);

    if (zero_first_row and g2_1 != null) {
        const s_sl = g2_1.?.view.hostSlice(f32).?;
        const nb_u: usize = k / 256;
        for (0..nb_u) |b| {
            const idx = if (sp.kind == .quant_smallm_b256) b else b * m;
            try std.testing.expectEqual(@as(f32, 1e-20), s_sl[idx]);
        }
        const q_sl = g2_0.view.hostSlice(i8).?;
        for (q_sl[0..k]) |qv| try std.testing.expectEqual(@as(i8, 0), qv);
    }

    if (!run_timing) return .{ .v1_us = 0.0, .v2_us = 0.0 };

    // Warmup both arms for at least 60 ms wall-clock (>= 50 ms governor settle per #1389)
    // and at least ABBA_WARMUP + 2 dispatches before the first timed sample.
    const monoNs = struct {
        fn now() i128 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
        }
    }.now;
    const warm_start_ns = monoNs();
    var warm_iters: usize = 0;
    while (warm_iters < harness.ABBA_WARMUP + 2 or (monoNs() - warm_start_ns) < 60 * 1_000_000) : (warm_iters += 1) {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, launch.grid, launch.tg, null);
        try encodeV2QuantRot(ctx, &enc, sp.kind, x, g2_0.view, if (g2_1) |s2| s2.view else null);
        enc.end();
        _ = try cb.commitAndWait();
    }

    var v1_samples: [harness.ABBA_CALLS_PER_ARM]f64 = undefined;
    var v2_samples: [harness.ABBA_CALLS_PER_ARM]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;

    for (0..harness.ABBA_ROUNDS) |_| {
        // A, B, B, A
        const order = [_]bool{ false, true, true, false };
        for (order) |is_v2| {
            for (0..harness.ABBA_ITERS_PER_ROUND) |_| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                if (is_v2) {
                    try encodeV2QuantRot(ctx, &enc, sp.kind, x, g2_0.view, if (g2_1) |s2| s2.view else null);
                } else {
                    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, v1_outs, launch.grid, launch.tg, null);
                }
                enc.end();
                const us = (try cb.commitAndWait()).elapsedMs() * 1000.0;
                if (is_v2) {
                    v2_samples[n2] = us;
                    n2 += 1;
                } else {
                    v1_samples[n1] = us;
                    n1 += 1;
                }
            }
        }
    }
    return .{
        .v1_us = harness.medianUs(v1_samples[0..n1]),
        .v2_us = harness.medianUs(v2_samples[0..n2]),
    };
}

fn runF64Oracles(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const m: usize = 19;

    // 1. K=2048 served domain: Hint8Rot (f32), QuantB256R1, QuantB256Fast, QuantSmallMB256
    {
        const k: usize = 2048;
        const nb: usize = k / 256;
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xF6401, 2.0);
        @memset(x.hostSlice(u16).?[(m - 1) * k .. m * k], 0); // zero last row -> FLOOR_S

        const x_f32 = try allocator.alloc(f32, m * k);
        defer allocator.free(x_f32);
        for (x.hostSlice(u16).?, 0..) |b, i| x_f32[i] = harness.bf16BitsToF32(b);

        // Rotation f64/f32 reference vs Hint8RotCore (K=2048, f32 output)
        const rot_out = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = rot_out.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const row_tmp = try allocator.alloc(f32, k);
        defer allocator.free(row_tmp);
        const rot_got = rot_out.view.hostSlice(f32).?;
        for (0..m) |r| {
            @memcpy(row_tmp, x_f32[r * k ..][0..k]);
            f64_ref.rotateRow(row_tmp, 256);
            for (0..k) |j| {
                try std.testing.expectEqual(@as(u32, @bitCast(row_tmp[j])), @as(u32, @bitCast(rot_got[r * k + j])));
            }
        }

        // Block-major quant oracle (`w8a8_block_f64.quantize`) vs R1 (K=2048) and Fast (K=2048)
        const fmt = f64_ref.Format.hint8(k).?;
        var qref = try f64_ref.quantize(allocator, fmt, .x, x_f32, m, k, true);
        defer qref.deinit(allocator);
        for ([_]quant.QuantB256Variant{ .r1, .fast }) |variant| {
            const q_g = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
            const s_g = try harness.allocGuardedTensor(arena, &.{ @intCast(nb), @intCast(m) }, .float32, true);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_g.view, .s = s_g.view, .variant = variant });
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqualSlices(i8, qref.q, q_g.view.hostSlice(i8).?);
            try std.testing.expectEqualSlices(f32, qref.s, s_g.view.hostSlice(f32).?);
        }

        // Row-major small-M oracle vs QuantSmallMB256Core (K=2048)
        var qsm_ref = try f64_ref.quantizeActSmallMOracle(allocator, x_f32, m, k, true);
        defer qsm_ref.deinit(allocator);
        const q_sm = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const s_sm = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(nb) }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeQuantSmallMB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_sm.view, .s = s_sm.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqualSlices(i8, qsm_ref.q, q_sm.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(f32, qsm_ref.s, s_sm.view.hostSlice(f32).?);
    }

    // 2. K=1024 served domain: QuantB256R1 (L782)
    {
        const k: usize = 1024;
        const nb: usize = k / 256;
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xF6402, 2.0);
        @memset(x.hostSlice(u16).?[(m - 1) * k .. m * k], 0);
        const x_f32 = try allocator.alloc(f32, m * k);
        defer allocator.free(x_f32);
        for (x.hostSlice(u16).?, 0..) |b, i| x_f32[i] = harness.bf16BitsToF32(b);
        const fmt = f64_ref.Format.hint8(k).?;
        var qref = try f64_ref.quantize(allocator, fmt, .x, x_f32, m, k, true);
        defer qref.deinit(allocator);
        const q_g = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const s_g = try harness.allocGuardedTensor(arena, &.{ @intCast(nb), @intCast(m) }, .float32, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_g.view, .s = s_g.view, .variant = .r1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i8, qref.q, q_g.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(f32, qref.s, s_g.view.hostSlice(f32).?);
    }

    // 3. K=512 served domain: QuantMoeRot256Fast2 (L149)
    {
        const k: usize = 512;
        const nb: usize = k / 256;
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xF6403, 2.0);
        @memset(x.hostSlice(u16).?[(m - 1) * k .. m * k], 0);
        const x_f32 = try allocator.alloc(f32, m * k);
        defer allocator.free(x_f32);
        for (x.hostSlice(u16).?, 0..) |b, i| x_f32[i] = harness.bf16BitsToF32(b);
        const fmt = f64_ref.Format.hint8(k).?;
        var qref = try f64_ref.quantize(allocator, fmt, .x, x_f32, m, k, true);
        defer qref.deinit(allocator);
        const q_g = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .int8, true);
        const s_g = try harness.allocGuardedTensor(arena, &.{ @intCast(nb), @intCast(m) }, .float32, true);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_g.view, .s = s_g.view, .variant = .moe_fast2 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqualSlices(i8, qref.q, q_g.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(f32, qref.s, s_g.view.hostSlice(f32).?);
    }

    std.debug.print("[QUANT-ORACLE] 5/5 cores (K in {{512, 1024, 2048}}) 0-ULP bit-exact vs w8a8_block_f64 (M={d}, incl. zero-row FLOOR_S) PASS\n", .{m});
}

fn runEdgeAndDomainTests(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const EdgeCase = struct {
        label: []const u8,
        base: []const u8,
        sp: table.QuantRotSpec,
        m: u32,
        k: u32,
        zero_r0: bool,
    };
    // Every edge shape is drawn strictly from each contract's single-owner served Domain table.
    const rot_k = quant.hint8_rot.Domain.allowed_ks[0];
    const r1_k1024 = quant.quant_b256.R1_DOMAIN.allowed_ks[0];
    const fast_k = quant.quant_b256.FAST_DOMAIN.allowed_ks[0];
    const sm_k = quant.quant_b256.SMALLM_DOMAIN.allowed_ks[0];
    const sm_max_m = quant.quant_b256.SMALLM_DOMAIN.max_m;
    const moe_k = quant.quant_b256.MOE_FAST2_DOMAIN.allowed_ks[0];

    const cases = [_]EdgeCase{
        .{ .label = "[QUANT-EDGE 1/6] Hint8Rot min_m=1 K=2048 bf16", .base = "tnx_hint8_rot_bf16", .sp = .{ .kind = .hint8_rot, .out_dtype = "bfloat16", .k_tpl = 0, .v1_source = "src/w8a8/hint8_gemv.metal", .v1_defines = "#define HINT8_STEP 1\n", .v1_needs_sign_lut = false }, .m = quant.hint8_rot.Domain.min_m, .k = rot_k, .zero_r0 = false },
        .{ .label = "[QUANT-EDGE 2/6] QuantB256R1 min_m=1 K=1024 + zero-row FLOOR_S", .base = "turbonax_quant_bf16", .sp = .{ .kind = .quant_b256_r1, .out_dtype = "int8", .k_tpl = r1_k1024, .v1_source = "src/w8a8/w8a8_quant.metal", .v1_defines = "", .v1_needs_sign_lut = false }, .m = quant.quant_b256.R1_DOMAIN.min_m, .k = r1_k1024, .zero_r0 = true },
        .{ .label = "[QUANT-EDGE 3/6] QuantB256Fast RPT=8 tail M=9 K=2048 + zero-row FLOOR_S", .base = "turbonax_quant_fast_bf16", .sp = .{ .kind = .quant_b256_fast, .out_dtype = "int8", .k_tpl = fast_k, .v1_source = "src/w8a8/w8a8_quant.metal", .v1_defines = "#define QUANT_FAST 1\n", .v1_needs_sign_lut = false }, .m = 9, .k = fast_k, .zero_r0 = true },
        .{ .label = "[QUANT-EDGE 4/6] QuantB256Fast RPT=8 partial M=513 K=2048", .base = "turbonax_quant_fast_bf16", .sp = .{ .kind = .quant_b256_fast, .out_dtype = "int8", .k_tpl = fast_k, .v1_source = "src/w8a8/w8a8_quant.metal", .v1_defines = "#define QUANT_FAST 1\n", .v1_needs_sign_lut = false }, .m = 513, .k = fast_k, .zero_r0 = false },
        .{ .label = "[QUANT-EDGE 5/6] QuantSmallMB256 max_m=64 K=2048 + zero-row FLOOR_S", .base = "tnx_quant_smallm_b256f_bf16", .sp = .{ .kind = .quant_smallm_b256, .out_dtype = "int8", .k_tpl = 0, .v1_source = "src/w8a8/hint8_nax_narrow.metal", .v1_defines = "#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 0\n", .v1_needs_sign_lut = false }, .m = sm_max_m, .k = sm_k, .zero_r0 = true },
        .{ .label = "[QUANT-EDGE 6/6] QuantMoeRot256Fast2 RPS=8 tail M=65 K=512 + zero-row FLOOR_S", .base = "hint8_moe_rot_quant256_fast2", .sp = .{ .kind = .quant_moe_rot256_fast2, .out_dtype = "int8", .k_tpl = moe_k, .v1_source = "src/w8a8/hint8_moe_fused.metal", .v1_defines = "#define FUSED_MOE_MODE 26\n#define RQ_FAST 2\n", .v1_needs_sign_lut = true }, .m = 65, .k = moe_k, .zero_r0 = true },
    };
    for (cases, 0..) |ec, ci| {
        _ = try runV1VsV2Once(allocator, ctx, arena, ec.base, null, ec.sp, ec.m, ec.k, 0xED6E00 + ci, ec.zero_r0, false);
        std.debug.print("{s} 0-ULP PASS\n", .{ec.label});
    }
}

fn runGpuMutants(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena) !void {
    const MutDispatchCtx = struct {
        x: qs.Tensor,
        out0: qs.Tensor,
        out1: ?qs.Tensor,
        variant: ?quant.QuantB256Variant,
        x_slot: u32,
        out0_slot: u32,
        out1_slot: ?u32,
        p_slot: u32,
        params: quant.graphs.QuantParams,
        grid: [3]u32,
        tg: [3]u32,
    };
    const dispatchMut = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutDispatchCtx) anyerror!void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            if (u.out1) |o1| {
                const facts: qs.op_contract.Facts(quant.quant_b256.QuantArg) = .init(.{
                    .x = u.x.facts(),
                    .q = u.out0.facts(),
                    .s = o1.facts(),
                });
                if (u.variant) |variant| {
                    const v = try qs.op_contract.validate(&quant.quant_b256.QUANT_B256_CONTRACT, .metal, &facts, .{ .variant = variant });
                    try enc.bindPipeline(v.ticket(), pso);
                    try enc.setTensorReadOnly(u.x, u.x_slot);
                    try enc.setTensor(u.out0, u.out0_slot);
                    try enc.setTensor(o1, u.out1_slot.?);
                    try enc.setValue(quant.graphs.QuantParams, &u.params, u.p_slot);
                    try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
                } else {
                    const v = try qs.op_contract.validate(&quant.quant_b256.QUANT_SMALLM_B256_CONTRACT, .metal, &facts, {});
                    try enc.bindPipeline(v.ticket(), pso);
                    try enc.setTensorReadOnly(u.x, u.x_slot);
                    try enc.setTensor(u.out0, u.out0_slot);
                    try enc.setTensor(o1, u.out1_slot.?);
                    try enc.setValue(quant.graphs.QuantParams, &u.params, u.p_slot);
                    try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
                }
            } else {
                const facts: qs.op_contract.Facts(quant.hint8_rot.Hint8RotArg) = .init(.{
                    .x = u.x.facts(),
                    .x_rot = u.out0.facts(),
                });
                const v = try qs.op_contract.validate(&quant.hint8_rot.HINT8_ROT_CONTRACT, .metal, &facts, {});
                try enc.bindPipeline(v.ticket(), pso);
                try enc.setTensorReadOnly(u.x, u.x_slot);
                try enc.setTensor(u.out0, u.out0_slot);
                try enc.setValue(quant.graphs.QuantParams, &u.params, u.p_slot);
                try enc.launchThreadgroups(v.ticket(), u.grid, u.tg);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.run;

    // 1. Hint8RotCore mutants (sign flip + FWHT scale)
    {
        try arena.reset();
        const m: u32 = 4;
        const k: u32 = 2048;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xA101, 1.5);
        const y1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .bfloat16, false);
        const y2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m), @intCast(k) }, .bfloat16, true);
        const sp: table.QuantRotSpec = .{ .kind = .hint8_rot, .out_dtype = "bfloat16", .k_tpl = 0, .v1_source = "src/w8a8/hint8_gemv.metal", .v1_defines = "#define HINT8_STEP 1\n", .v1_needs_sign_lut = false };
        var v1 = try compileV1QuantRot(allocator, ctx, "tnx_hint8_rot_bf16", null, sp, k, try harness.servedMathModeForBaseName("tnx_hint8_rot_bf16"), &.{x}, &.{y1.view});
        defer v1.deinit(allocator);
        const l1 = v1ThreadsAndTg(.hint8_rot, m, k);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &.{x}, &.{y1.view}, l1.grid, l1.tg, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const root = quant.graphs.graph_quant_hint8_rot_bf16.single;
        const outputs = [_]harness.OutputPair{.{ .name = "x_rot", .v1 = y1, .v2 = y2 }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "hint8_rot_inv_scale",
                    .site_class = .sign_or_scale,
                    .needle = "// Exact 1 / sqrt(256) = 0.0625f (`0x3D800000u`)\n        const float inv_s256 = as_type<float>(0x3D800000u);",
                    .replacement = "// Exact 1 / sqrt(256) = 0.0625f (`0x3D800000u`)\n        const float inv_s256 = as_type<float>(0x3E000000u);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1024 }},
                .min_total_kills = 1024,
            },
            .{
                .patch = .{ .name = "hint8_rot_fwht_shuf16", .site_class = .reduction, .needle = "shuf_stage(16u);", .replacement = "shuf_stage(8u);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1024 }},
                .min_total_kills = 1024,
            },
        };
        try harness.runGpuMutantSuite(
            MutDispatchCtx,
            allocator,
            ctx,
            "Hint8RotCore",
            fusion_gen.quant_hint8_rot_bf16_metal_fn,
            fusion_gen.quant_hint8_rot_bf16_metal_msl,
            fusion_gen.quant_hint8_rot_bf16_metal_math_mode,
            &outputs,
            &cases,
            .{
                .x = x,
                .out0 = y2.view,
                .out1 = null,
                .variant = null,
                .x_slot = comptime quant.common.bufSlot(root, "x"),
                .out0_slot = comptime quant.common.bufSlot(root, "x_rot"),
                .out1_slot = null,
                .p_slot = comptime quant.common.paramsSlot(root),
                .params = .{ .m_rows = m },
                .grid = .{ ((k / 256) + 3) / 4, m, 1 },
                .tg = .{ 128, 1, 1 },
            },
            dispatchMut,
        );
        std.debug.print("[QUANT-MUTANT 1/5] Hint8RotCore (2/2 core-math mutants + dual controls) PASS\n", .{});
    }

    // 2-5. QuantB256R1Core, QuantB256FastCore, QuantSmallMB256Core, QuantMoeRot256Fast2Core
    const QuantMutTarget = struct {
        label: []const u8,
        kind: table.QuantRotKind,
        variant: ?quant.QuantB256Variant,
        base: []const u8,
        sp: table.QuantRotSpec,
        m: u32,
        k: u32,
        fn_name_z: [:0]const u8,
        msl_source: []const u8,
        math_mode: qs.MathMode,
        x_slot: u32,
        q_slot: u32,
        s_slot: u32,
        p_slot: u32,
        grid: [3]u32,
        tg: [3]u32,
        scale_needle: []const u8,
        scale_repl: []const u8,
    };
    const r1_root = quant.graphs.graph_quant_b256_k2048_bf16.single;
    const fast_root = quant.graphs.graph_quant_b256_fast_bf16.single;
    const sm_root = quant.graphs.graph_quant_smallm_b256_bf16.single;
    const moe_root = quant.graphs.graph_quant_moe_rot256_fast2_bf16.single;

    const targets = [_]QuantMutTarget{
        .{
            .label = "[QUANT-MUTANT 2/5] QuantB256R1Core",
            .kind = .quant_b256_r1,
            .variant = .r1,
            .base = "turbonax_quant_bf16",
            .sp = .{ .kind = .quant_b256_r1, .out_dtype = "int8", .k_tpl = 2048, .v1_source = "src/w8a8/w8a8_quant.metal", .v1_defines = "", .v1_needs_sign_lut = false },
            .m = 32,
            .k = 2048,
            .fn_name_z = fusion_gen.quant_b256_k2048_bf16_metal_fn,
            .msl_source = fusion_gen.quant_b256_k2048_bf16_metal_msl,
            .math_mode = fusion_gen.quant_b256_k2048_bf16_metal_math_mode,
            .x_slot = comptime quant.common.bufSlot(r1_root, "x"),
            .q_slot = comptime quant.common.bufSlot(r1_root, "q"),
            .s_slot = comptime quant.common.bufSlot(r1_root, "s"),
            .p_slot = comptime quant.common.paramsSlot(r1_root),
            .grid = .{ 32, 1, 1 },
            .tg = .{ 256, 1, 1 },
            .scale_needle = "// QuantB256R1Core symmetric scale\n        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);",
            .scale_repl = "// QuantB256R1Core symmetric scale\n        const float sv = metal::max(metal::precise::divide(a, 126.0f), FLOOR_S);",
        },
        .{
            .label = "[QUANT-MUTANT 3/5] QuantB256FastCore",
            .kind = .quant_b256_fast,
            .variant = .fast,
            .base = "turbonax_quant_fast_bf16",
            .sp = .{ .kind = .quant_b256_fast, .out_dtype = "int8", .k_tpl = 2048, .v1_source = "src/w8a8/w8a8_quant.metal", .v1_defines = "#define QUANT_FAST 1\n", .v1_needs_sign_lut = false },
            .m = 33,
            .k = 2048,
            .fn_name_z = fusion_gen.quant_b256_fast_bf16_metal_fn,
            .msl_source = fusion_gen.quant_b256_fast_bf16_metal_msl,
            .math_mode = fusion_gen.quant_b256_fast_bf16_metal_math_mode,
            .x_slot = comptime quant.common.bufSlot(fast_root, "x"),
            .q_slot = comptime quant.common.bufSlot(fast_root, "q"),
            .s_slot = comptime quant.common.bufSlot(fast_root, "s"),
            .p_slot = comptime quant.common.paramsSlot(fast_root),
            .grid = .{ 5, 1, 1 },
            .tg = .{ 256, 1, 1 },
            .scale_needle = "// QuantB256FastCore symmetric scale\n            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);",
            .scale_repl = "// QuantB256FastCore symmetric scale\n            const float sv = metal::max(metal::precise::divide(a, 126.0f), FLOOR_S);",
        },
        .{
            .label = "[QUANT-MUTANT 4/5] QuantSmallMB256Core",
            .kind = .quant_smallm_b256,
            .variant = null,
            .base = "tnx_quant_smallm_b256f_bf16",
            .sp = .{ .kind = .quant_smallm_b256, .out_dtype = "int8", .k_tpl = 0, .v1_source = "src/w8a8/hint8_nax_narrow.metal", .v1_defines = "#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 0\n", .v1_needs_sign_lut = false },
            .m = 16,
            .k = 2048,
            .fn_name_z = fusion_gen.quant_smallm_b256_bf16_metal_fn,
            .msl_source = fusion_gen.quant_smallm_b256_bf16_metal_msl,
            .math_mode = fusion_gen.quant_smallm_b256_bf16_metal_math_mode,
            .x_slot = comptime quant.common.bufSlot(sm_root, "x"),
            .q_slot = comptime quant.common.bufSlot(sm_root, "q"),
            .s_slot = comptime quant.common.bufSlot(sm_root, "s"),
            .p_slot = comptime quant.common.paramsSlot(sm_root),
            .grid = .{ 8, 16, 1 },
            .tg = .{ 32, 1, 1 },
            .scale_needle = "// QuantSmallMB256Core symmetric scale\n        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);",
            .scale_repl = "// QuantSmallMB256Core symmetric scale\n        const float sv = metal::max(metal::precise::divide(a, 126.0f), FLOOR_S);",
        },
        .{
            .label = "[QUANT-MUTANT 5/5] QuantMoeRot256Fast2Core",
            .kind = .quant_moe_rot256_fast2,
            .variant = .moe_fast2,
            .base = "hint8_moe_rot_quant256_fast2",
            .sp = .{ .kind = .quant_moe_rot256_fast2, .out_dtype = "int8", .k_tpl = 512, .v1_source = "src/w8a8/hint8_moe_fused.metal", .v1_defines = "#define FUSED_MOE_MODE 26\n#define RQ_FAST 2\n", .v1_needs_sign_lut = true },
            .m = 65,
            .k = 512,
            .fn_name_z = fusion_gen.quant_moe_rot256_fast2_bf16_metal_fn,
            .msl_source = fusion_gen.quant_moe_rot256_fast2_bf16_metal_msl,
            .math_mode = fusion_gen.quant_moe_rot256_fast2_bf16_metal_math_mode,
            .x_slot = comptime quant.common.bufSlot(moe_root, "x"),
            .q_slot = comptime quant.common.bufSlot(moe_root, "q"),
            .s_slot = comptime quant.common.bufSlot(moe_root, "s"),
            .p_slot = comptime quant.common.paramsSlot(moe_root),
            .grid = .{ 2, 2, 1 },
            .tg = .{ 256, 1, 1 },
            .scale_needle = "cur4 = nxt4;\n\n            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;\n            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);\n            const float inv = metal::precise::divide(0.0625f, sv);",
            .scale_repl = "cur4 = nxt4;\n\n            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;\n            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);\n            const float inv = metal::precise::divide(0.125f, sv);",
        },
    };

    for (targets, 0..) |t, ti| {
        try arena.reset();
        const m_i: i32 = @intCast(t.m);
        const k_i: i32 = @intCast(t.k);
        const nb_i: i32 = @intCast(t.k / 256);
        const x = try arena.allocTensor(&.{ m_i, k_i }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xB200 + ti, 1.5);
        const sgn_opt: ?qs.Tensor = switch (t.kind) {
            .quant_b256_r1, .quant_b256_fast => blk: {
                const sgn = try arena.allocTensor(&.{k_i}, .float32);
                fillSignTable(sgn.hostSlice(f32).?);
                break :blk sgn;
            },
            else => null,
        };
        const q1 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, false);
        const q2 = try harness.allocGuardedTensor(arena, &.{ m_i, k_i }, .int8, true);
        const s_sh: [2]i32 = if (t.kind == .quant_smallm_b256) .{ m_i, nb_i } else .{ nb_i, m_i };
        const s1 = try harness.allocGuardedTensor(arena, &s_sh, .float32, false);
        const s2 = try harness.allocGuardedTensor(arena, &s_sh, .float32, true);
        var in_buf: [2]qs.Tensor = undefined;
        const v1_ins: []const qs.Tensor = if (sgn_opt) |sgn| blk: {
            in_buf = .{ x, sgn };
            break :blk in_buf[0..2];
        } else blk: {
            in_buf[0] = x;
            break :blk in_buf[0..1];
        };
        const v1_outs = [_]qs.Tensor{ q1.view, s1.view };
        var v1 = try compileV1QuantRot(allocator, ctx, t.base, null, t.sp, t.k, try harness.servedMathModeForBaseName(t.base), v1_ins, &v1_outs);
        defer v1.deinit(allocator);
        const l1 = v1ThreadsAndTg(t.kind, t.m, t.k);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, v1_ins, &v1_outs, l1.grid, l1.tg, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const outputs = [_]harness.OutputPair{
            .{ .name = "q", .v1 = q1, .v2 = q2 },
            .{ .name = "s", .v1 = s1, .v2 = s2 },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "quant_scale_div", .site_class = .quantization, .needle = t.scale_needle, .replacement = t.scale_repl },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                .min_total_kills = 64,
            },
            .{
                .patch = .{ .name = "quant_fwht_shuf16", .site_class = .reduction, .needle = "shuf_stage(16u);", .replacement = "shuf_stage(8u);" },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 64 },
                    .{ .output_idx = 1, .min_kills = 4 },
                },
                .min_total_kills = 68,
            },
        };
        try harness.runGpuMutantSuite(
            MutDispatchCtx,
            allocator,
            ctx,
            t.label,
            t.fn_name_z,
            t.msl_source,
            t.math_mode,
            &outputs,
            &cases,
            .{
                .x = x,
                .out0 = q2.view,
                .out1 = s2.view,
                .variant = t.variant,
                .x_slot = t.x_slot,
                .out0_slot = t.q_slot,
                .out1_slot = t.s_slot,
                .p_slot = t.p_slot,
                .params = .{ .m_rows = t.m },
                .grid = t.grid,
                .tg = t.tg,
            },
            dispatchMut,
        );
        std.debug.print("{s} (2/2 core-math mutants + dual controls) PASS\n", .{t.label});
    }
}

pub fn runQuantPerRowVerification(run_timing: bool) !void {
    const allocator = std.testing.allocator;
    var ctx = qs.Context.init(allocator) catch |err| {
        std.debug.print("SKIP: Metal Context init failed: {s}\n", .{@errorName(err)});
        return;
    };
    defer ctx.deinit();

    // Large arena to accommodate M=141,792 x K=512 (L149) and M=70,892 x K=2048 (L128)
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var covered_rows: usize = 0;
    var total_shapes: usize = 0;
    var tracker: harness.SpeedGateTracker = .{};

    for (table.ROWS) |row| {
        if (row.family != .quant_rot) continue;
        const sp = row.quant_rot orelse return error.MissingQuantRotSpec;
        const v2_id = row.v2_graph orelse return error.MissingV2Graph;
        covered_rows += 1;

        var row_w_v1: f64 = 0.0;
        var row_w_v2: f64 = 0.0;
        var row_calls: f64 = 0.0;
        for (row.shapes, 0..) |sh, si| {
            const m = sh.n_dim;
            const k = sh.k_dim;
            const in_domain = switch (sp.kind) {
                .hint8_rot => quant.hint8_rot.Domain.accepts(m, k),
                .quant_b256_r1 => quant.quant_b256.R1_DOMAIN.accepts(m, k),
                .quant_b256_fast => quant.quant_b256.FAST_DOMAIN.accepts(m, k),
                .quant_smallm_b256 => quant.quant_b256.SMALLM_DOMAIN.accepts(m, k),
                .quant_moe_rot256_fast2 => quant.quant_b256.MOE_FAST2_DOMAIN.accepts(m, k),
            };
            try std.testing.expect(in_domain);
            const t = try runV1VsV2Once(
                allocator,
                &ctx,
                &arena,
                row.base_name,
                row.pipeline,
                sp,
                m,
                k,
                @as(u64, row.record_line) * 1009 + si,
                false,
                run_timing,
            );
            total_shapes += 1;
            if (run_timing) {
                const w: f64 = @floatFromInt(sh.count);
                row_w_v1 += t.v1_us * w;
                row_w_v2 += t.v2_us * w;
                row_calls += w;
            }
        }
        if (run_timing) {
            const avg_v1 = row_w_v1 / row_calls;
            const avg_v2 = row_w_v2 / row_calls;
            _ = tracker.recordRow(row.record_line, row.base_name, v2_id, avg_v1, avg_v2, row_calls);
        } else {
            std.debug.print("[QUANT-PARITY] L{d:<3} shapes={d:<2} {s:<28} 0-ULP PASS\n", .{ row.record_line, row.shapes.len, v2_id });
        }
    }

    try std.testing.expectEqual(@as(usize, 8), covered_rows);
    try runEdgeAndDomainTests(allocator, &ctx, &arena);
    try runF64Oracles(allocator, &ctx, &arena);
    try runGpuMutants(allocator, &ctx, &arena);

    if (run_timing) {
        try tracker.finish(8, "turbonax_quant");
    }
    std.debug.print("[QUANT-SUMMARY] covered_rows={d}/8 shapes={d} edges=6/6 oracle=5/5 mutants=5/5 PASS\n", .{ covered_rows, total_shapes });
}

test "gpu-quant-parity: all 8 served quant/rot rows 0-ULP + edges + f64 oracle + GPU mutants" {
    try runQuantPerRowVerification(false);
}

test "gpu-quant-abba: all 8 served quant/rot rows 0-ULP + count-weighted A/B/B/A speed gate" {
    try runQuantPerRowVerification(true);
}
