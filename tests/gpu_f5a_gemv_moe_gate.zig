// SPDX-License-Identifier: Apache-2.0
//! Package E F5a (`nax_int8` GEMV & MoE, 21 graphs) GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate.
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 `src/w8a8/{hint8_moe,hint8_gemv,hint8_decode}.metal`
//! across all 21 caller-backed F5a graphs (dual-sentinel outputs, exact v1 launch grids, column tails,
//! `FnConstants.none` fail-closed checks, and 8 compiled kernel-code mutants across every core), plus
//! 14 standard `-Dmicrobench` paired A/B/B/A speed rows at real Qwen4 / DeepSeek V4.1 / Inkling 2 shapes.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const fusion = @import("quickgroup_fusion");
const nax_int8 = @import("turbonax_nax_int8");
const sign_lut = @import("v1_sign_lut");

const v1_mpp = @embedFile("v1_mpp_metal");
const v1_hint8_moe = @embedFile("v1_hint8_moe_metal");
const v1_hint8_gemv = @embedFile("v1_hint8_gemv_metal");
const v1_hint8_decode = @embedFile("v1_hint8_decode_metal");

const CompiledV1 = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    header: []const u8,
    source: []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    targs: []const qmlx.custom_kernel.TemplateBinding,
) !CompiledV1 {
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var g = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer g.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileLang(ctx.dev, .msl, g.source, g.fn_name_z, .mlx_safe);
    return .{ .gen = g, .pso = pso };
}

fn dispatchV1(
    enc: *qs.Encoder,
    ctx: *qs.Context,
    compiled: CompiledV1,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) !void {
    try qmlx.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        enc,
        compiled.pso,
        compiled.gen.shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        null,
    );
}

fn runOne(ctx: *qs.Context, comptime f: anytype, args: anytype) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try @call(.auto, f, .{&enc} ++ args);
    enc.end();
    _ = try cb.commitAndWait();
}

fn fusionDtToQs(dt: fusion.contract.DType) qs.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        .int8 => .int8,
        .uint8 => .uint8,
        .int32 => .int32,
        .uint32 => .uint32,
        else => unreachable,
    };
}

fn v1InvSqrtBits(h_blk: u32) u32 {
    return switch (h_blk) {
        64 => @bitCast(@as(f32, 0.125)),
        128 => @bitCast(@as(f32, @floatCast(1.0 / @sqrt(@as(f64, 128.0))))),
        256 => @bitCast(@as(f32, 0.0625)),
        else => unreachable,
    };
}

fn allocZero(arena: *qs.Arena, shape: []const usize, dtype: qs.DType) !qs.Tensor {
    var dims: [qs.op_contract.MAX_DIMS]i32 = undefined;
    for (shape, 0..) |d, i| dims[i] = @intCast(d);
    const t = try arena.allocTensor(dims[0..shape.len], dtype);
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    @memset(p[0..t.nbytes()], 0);
    return t;
}

fn fillSentinel(t: qs.Tensor, byte: u8) void {
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    @memset(p[0..t.nbytes()], byte);
}

fn allocSentinel(arena: *qs.Arena, shape: []const usize, dtype: qs.DType, byte: u8) !qs.Tensor {
    const t = try allocZero(arena, shape, dtype);
    fillSentinel(t, byte);
    return t;
}

fn fillBf16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(f32).?) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

fn fillPosF32Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(f32).?) |*v| v.* = (0.1 + r.float(f32)) * scale;
}

fn fillFloatByDType(t: qs.Tensor, seed: u64, scale: f32) void {
    switch (t.dtype) {
        .bfloat16 => fillBf16Rand(t, seed, scale),
        .float32 => fillF32Rand(t, seed, scale),
        else => unreachable,
    }
}

fn fillI8Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -120, 120));
}

fn fillU32Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u32).?) |*v| v.* = r.int(u32);
}

fn fillExpertInds(t: qs.Tensor, num_experts: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u32).?) |*v| v.* = r.intRangeLessThan(u32, 0, num_experts);
}

fn expectBitExact(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    try std.testing.expectEqual(a.nbytes(), b.nbytes());
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    const sa = pa[0..a.nbytes()];
    const sb = pb[0..b.nbytes()];
    if (!std.mem.eql(u8, sa, sb)) {
        var first_diff: usize = 0;
        var diffs: usize = 0;
        for (sa, sb, 0..) |ba, bb, i| {
            if (ba != bb) {
                if (diffs == 0) first_diff = i;
                diffs += 1;
            }
        }
        std.debug.print("BIT-EXACT MISMATCH [{s}]: {d} differing bytes, first at byte {d} (v1=0x{x:0>2} v2=0x{x:0>2})\n", .{
            label, diffs, first_diff, sa[first_diff], sb[first_diff],
        });
        return error.ParityMismatch;
    }
}

fn expectNotEqualBytes(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    if (std.mem.eql(u8, pa[0..a.nbytes()], pb[0..b.nbytes()])) {
        std.debug.print("MUTANT SURVIVED [{s}]: output identical to unmutated baseline!\n", .{label});
        return error.MutantSurvived;
    }
}

fn expectFcNoneFailsClosed(ctx: *qs.Context, bundle: qs.KernelBundle) !void {
    const src = bundle.msl_source orelse return error.UnsupportedOperation;
    try std.testing.expectError(
        error.PipelineCompileFailed,
        ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, src, bundle.fn_name_z, bundle.math_mode, &.none),
    );
}

fn compileMutatedKernel(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    mut_cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.UnsupportedOperation;
    if (std.mem.count(u8, src, needle) == 0) {
        std.debug.print("MUTANT NEEDLE NOT FOUND in {s}: {s}\n", .{ bundle.fn_name_z, needle });
        return error.MutantNeedleNotFound;
    }
    const mutated = try std.mem.replaceOwned(u8, allocator, src, needle, replacement);
    defer allocator.free(mutated);
    return try mut_cache.getOrCompileStaticFc(dev, .msl, mutated, bundle.fn_name_z, bundle.math_mode, fc);
}

// =============================================================================
// Part 1: 0-ULP Bit-Exact Parity across ALL 21 F5a Graphs
// =============================================================================
test "gpu-f5a-parity: 1. hint8_moe modes 3 & 4 (all 3 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.f5a_dispatch;
    const pg = nax_int8.f5a_graphs;

    // Mode 3: ALL 2 graphs in MOE_COOP_TABLE (dir_bf16 & map_bf16) at FG=256 (v1 coopGemmB256 always passes FG=256)
    for (pg.MOE_COOP_TABLE, 0..) |entry, idx| {
        const fg: u32 = 256;
        {
            try arena.reset();
            const E: u32 = 3;
            const N: u32 = 128;
            const K: u32 = 512;
            const KG: u32 = K / fg;
            const TOTAL_PAIRS: u32 = 109; // 64 (full tile) + 45 (partial tile < 64)
            const MAX_TILES: u32 = 2;
            const XS_ROWS: u32 = if (entry.mapped) 128 else TOTAL_PAIRS;

            const xq = try allocZero(&arena, &.{ XS_ROWS, K }, .int8);
            const xs = try allocZero(&arena, &.{ KG, XS_ROWS }, .float32);
            const w = try allocZero(&arena, &.{ E, N, K }, .int8);
            const ws = try allocZero(&arena, &.{ E, N, KG }, .float32);
            const tiles = try allocZero(&arena, &.{ MAX_TILES, 4 }, .uint32);
            const tcount = try allocZero(&arena, &.{1}, .uint32);
            const rmap = try allocZero(&arena, &.{TOTAL_PAIRS}, .uint32);
            const y1 = try allocSentinel(&arena, &.{ TOTAL_PAIRS, N }, .bfloat16, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ TOTAL_PAIRS, N }, .bfloat16, 0x5A);

            fillI8Rand(xq, 5100 + idx * 20 + fg);
            fillPosF32Rand(xs, 5101 + idx * 20 + fg, 0.03);
            fillI8Rand(w, 5102 + idx * 20 + fg);
            fillPosF32Rand(ws, 5103 + idx * 20 + fg, 0.03);
            const ts = tiles.hostSlice(u32).?;
            ts[0] = 0; ts[1] = 0; ts[2] = 64; ts[3] = 0;
            ts[4] = 64; ts[5] = 2; ts[6] = 45; ts[7] = 0;
            tcount.hostSlice(u32).?[0] = 2;
            for (rmap.hostSlice(u32).?, 0..) |*rv, i| rv.* = @intCast((i * 7 + 5) % XS_ROWS);

            const hdr = try std.fmt.allocPrint(alloc, "#define KERNEL_MODE 3\n{s}", .{v1_mpp});
            defer alloc.free(hdr);
            const v1_ins = [_]qs.Tensor{ xq, w, xs, ws, tiles, tcount, rmap };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "K", .value = .{ .int = @intCast(K) } },
                .{ .name = "N", .value = .{ .int = @intCast(N) } },
                .{ .name = "FG", .value = .{ .int = @intCast(fg) } },
                .{ .name = "MAP", .value = .{ .int = @intFromBool(entry.mapped) } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "moe_coop_{d}_fg{d}", .{ idx, fg });
            var c1 = try compileV1(alloc, &ctx, name, &.{ "XQ", "W", "XS", "WS", "TILES", "TCOUNT", "RMAP" }, &.{"Y"}, hdr, v1_hint8_moe, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ (N / 128) * 256, MAX_TILES, 1 }, [3]u32{ 256, 1, 1 } });

            const sp: pd.MoeCoopSpec = .{ .fg = fg, .mapped = entry.mapped, .n = N, .k = K, .max_tiles = MAX_TILES, .xs_rows = XS_ROWS };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: ?qs.Tensor, a7: qs.Tensor) !void {
                    _ = try pd.encodeMoeCoop(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }.go, .{ &ctx, sp, xq, xs, w, ws, tiles, tcount, if (entry.mapped) rmap else null, y2 });
            try expectBitExact(name, y1, y2);
        }
    }

    // Mode 4: MOE_GEMV_TABLE (bf16) x is_stage1 in {true, false}, N=20 column tail
    for ([_]bool{ true, false }) |is_s1| {
        try arena.reset();
        const E: u32 = 4;
        const K: u32 = 512;
        const N: u32 = 20;
        const M_TOK: u32 = 2;
        const TOPK: u32 = 3;
        const PAIRS: u32 = M_TOK * TOPK;
        const x_rows: u32 = if (is_s1) M_TOK else PAIRS;

        const x_rot = try allocZero(&arena, &.{ x_rows, K }, .float32);
        const w = try allocZero(&arena, &.{ E, N, K }, .int8);
        const ws = try allocZero(&arena, &.{ E, N, K / 256 }, .float32);
        const inds = try allocZero(&arena, &.{PAIRS}, .uint32);
        const y1 = try allocSentinel(&arena, &.{ PAIRS, N }, .bfloat16, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ PAIRS, N }, .bfloat16, 0x5A);
        fillF32Rand(x_rot, 5200 + @as(usize, @intFromBool(is_s1)), 1.0);
        fillI8Rand(w, 5201);
        fillPosF32Rand(ws, 5202, 0.03);
        fillExpertInds(inds, E, 5203);

        const v1_ins = [_]qs.Tensor{ x_rot, w, ws, inds };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "IS_STAGE1", .value = .{ .int = @intFromBool(is_s1) } },
        };
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "moe_gemv_bf16_s1{d}", .{@intFromBool(is_s1)});
        var c1 = try compileV1(alloc, &ctx, name, &.{ "X_ROT", "W", "WS", "INDS" }, &.{"Y"}, "#define KERNEL_MODE 4\n", v1_hint8_moe, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 7) / 8) * 256, PAIRS, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.MoeGemvSpec = .{ .total_pairs = PAIRS, .n = N, .k = K, .topk = TOPK, .is_stage1 = is_s1 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeGemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeMoeGemv(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ &ctx, sp, x_rot, w, ws, inds, y2 });
        try expectBitExact(name, y1, y2);
    }
}

test "gpu-f5a-parity: 2. hint8_gemv STEP 2, SMEM_X, STEP 5 Multi3 (all 12 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.f5a_dispatch;
    const pg = nax_int8.f5a_graphs;

    // 1. ALL 8 graphs in GEMV_STEP2_TABLE (4 bm1 + 4 bm16), covering plain/RPT2/PAIR1, NSG 2/4/8, row/blk, B_BLK 64/128/256
    for (pg.GEMV_STEP2_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 4;
        const N: u32 = if (idx % 2 == 1) 203 else 200;
        const is_row: bool = (idx & 1) != 0;
        // Choose K so v1/v2 `f5a_rules.resolveRowBBlk(M, K, is_row)` exercises all B_BLK in {64, 128, 256}:
        //   K=192 -> h=64, K=384 -> h=128, K=512 (M=1) -> 256, K=4096 (M>=4 row) -> 128.
        const K: u32 = if (!is_row) 512 else switch (idx % 3) {
            0 => 192,
            1 => 384,
            else => if (M >= 4) 4096 else 512,
        };
        const b_blk: u32 = nax_int8.f5a_rules.resolveRowBBlk(M, K, is_row).?;
        const fast_mode: u8 = @intCast(idx % 3); // 0=plain, 1=RPT2, 2=PAIR1
        const nsg: u32 = if (fast_mode == 2) 4 else if (fast_mode == 1) (if ((idx & 1) != 0) @as(u32, 8) else @as(u32, 4)) else if ((idx % 4) == 0) @as(u32, 2) else @as(u32, 4);

        const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, out_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, out_dt, 0x5A);
        fillFloatByDType(x_rot, 5300 + idx * 5, 1.0);
        fillI8Rand(wq, 5301 + idx * 5);
        fillPosF32Rand(ws, 5302 + idx * 5, 0.03);

        const rpt: u32 = if (fast_mode == 1) 2 else 1;
        const pair_v: u32 = if (fast_mode == 2) 1 else 0;
        const lpr: u32 = b_blk / 16;
        const bn: u32 = nsg * (32 / lpr) * rpt;
        const tg_x: u32 = nsg * 32;
        const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 2\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n#define GEMV_RPT {d}\n#define GEMV_PAIR {d}\n#define GEMV_SMEM_X 0\n", .{
            @intFromBool(is_row), nsg, rpt, pair_v,
        });
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
            .{ .name = "XT", .value = .{ .dtype = x_dt } },
            .{ .name = "TY", .value = .{ .dtype = out_dt } },
        };
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "gemv_s2_{d}", .{idx});
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

        const sp: pd.GemvStep2Spec = .{ .nsg = nsg, .fast_mode = fast_mode };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }

    // Dedicated parity row for row mode at M>=4, K=4096 (verifies resolveRowBBlk switches B_BLK 256 -> 128)
    {
        try arena.reset();
        const M: u32 = 5;
        const N: u32 = 203;
        const K: u32 = 4096;
        const b_blk: u32 = nax_int8.f5a_rules.resolveRowBBlk(M, K, true).?;
        try std.testing.expectEqual(@as(u32, 128), b_blk);
        const x_rot = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{N}, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0x5A);
        fillBf16Rand(x_rot, 5390, 1.0);
        fillI8Rand(wq, 5391);
        fillPosF32Rand(ws, 5392, 0.03);
        const bn: u32 = 4 * (32 / (b_blk / 16));
        const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "gemv_s2_row_m5_k4096_b128", &.{ "x_rot", "wq", "ws" }, &.{"y"}, "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 0\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });
        const sp: pd.GemvStep2Spec = .{ .nsg = 4, .fast_mode = 0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
        try expectBitExact("gemv_s2_row_m5_k4096_b128", y1, y2);
    }

    // 2. ALL 2 graphs in GEMV_SMEMX_TABLE (bf16 -> f32, bm1 & bm8) across derived B_BLK in {64, 128, 256} + M=10 fallback
    for (pg.GEMV_SMEMX_TABLE, 0..) |entry, idx| {
        for ([_]struct { k: u32, is_row: bool }{
            .{ .k = 512, .is_row = false },
            .{ .k = 384, .is_row = true },
            .{ .k = 192, .is_row = true },
        }) |cfg| {
            try arena.reset();
            const M: u32 = if (entry.max_m == 1) 1 else 8;
            const N: u32 = 203;
            const K: u32 = cfg.k;
            const b_blk: u32 = nax_int8.f5a_rules.resolveRowBBlk(M, K, cfg.is_row).?;

            const x_rot = try allocZero(&arena, &.{ M, K }, .bfloat16);
            const wq = try allocZero(&arena, &.{ N, K }, .int8);
            const ws = if (cfg.is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
            const y1 = try allocSentinel(&arena, &.{ M, N }, .float32, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ M, N }, .float32, 0x5A);
            fillBf16Rand(x_rot, 5400 + idx * 10 + b_blk, 1.0);
            fillI8Rand(wq, 5401 + idx * 10 + b_blk);
            fillPosF32Rand(ws, 5402 + idx * 10 + b_blk, 0.03);

            const lpr: u32 = b_blk / 16;
            const bn: u32 = 4 * (32 / lpr);
            const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 2\n#define IS_ROW_MODE {d}\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 1\n", .{
                @intFromBool(cfg.is_row),
            });
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
                .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "TY", .value = .{ .dtype = .float32 } },
            };
            var lbl: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "gemv_smemx_{d}_b{d}", .{ idx, b_blk });
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

            const sp: pd.GemvStep2Spec = .{ .nsg = 4, .fast_mode = 3 };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                    _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
                }
            }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
            try expectBitExact(name, y1, y2);
        }
    }
    // SMEM_X at M=10 (>8) falls back to plain GEMV matching v1 `hint8_gemv.zig`
    {
        try arena.reset();
        const M: u32 = 10;
        const N: u32 = 203;
        const K: u32 = 512;
        const x_rot = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, .float32, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, .float32, 0x5A);
        fillBf16Rand(x_rot, 5490, 1.0);
        fillI8Rand(wq, 5491);
        fillPosF32Rand(ws, 5492, 0.03);
        const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .float32 } },
        };
        var c1 = try compileV1(alloc, &ctx, "gemv_smemx_m10_fallback_plain", &.{ "x_rot", "wq", "ws" }, &.{"y"}, "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 0\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 7) / 8) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });
        const sp: pd.GemvStep2Spec = .{ .nsg = 4, .fast_mode = 3 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
        try expectBitExact("gemv_smemx_m10_fallback_plain", y1, y2);
    }

    // 3. ALL 2 graphs in GEMV_MULTI3_TABLE (bf16 -> bf16, bm1 & bm16)
    for (pg.GEMV_MULTI3_TABLE, 0..) |entry, idx| {
        for ([_]bool{ false, true }) |is_row| {
            try arena.reset();
            const M: u32 = if (entry.max_m == 1) 1 else 16;
            const N: u32 = 203;
            const N0: u32 = 64;
            const N01: u32 = 136;
            const b_blk: u32 = if (is_row and M >= 4) 128 else 256;
            const nsg: u32 = if (is_row) 2 else 4;
            const K: u32 = 512;

            const x0 = try allocZero(&arena, &.{ M, K }, .bfloat16);
            const x1 = try allocZero(&arena, &.{ M, K }, .bfloat16);
            const x2 = try allocZero(&arena, &.{ M, K }, .bfloat16);
            const wq = try allocZero(&arena, &.{ N, K }, .int8);
            const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
            const y1 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0x5A);
            fillBf16Rand(x0, 5500 + idx * 10 + @as(usize, @intFromBool(is_row)), 1.0);
            fillBf16Rand(x1, 5501 + idx * 10 + @as(usize, @intFromBool(is_row)), 1.0);
            fillBf16Rand(x2, 5502 + idx * 10 + @as(usize, @intFromBool(is_row)), 1.0);
            fillI8Rand(wq, 5503 + idx * 10);
            fillPosF32Rand(ws, 5504 + idx * 10, 0.03);

            const lpr: u32 = b_blk / 16;
            const bn: u32 = nsg * (32 / lpr);
            const tg_x: u32 = nsg * 32;
            const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 5\n#define IS_ROW_MODE {d}\n#define GEMV_NSG {d}\n", .{
                @intFromBool(is_row), nsg,
            });
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ x0, x1, x2, wq, ws };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
                .{ .name = "N0", .value = .{ .int = @intCast(N0) } },
                .{ .name = "N01", .value = .{ .int = @intCast(N01) } },
                .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            };
            var lbl: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "gemv_m3_{d}_r{d}", .{ idx, @intFromBool(is_row) });
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

            const sp: pd.GemvMulti3Spec = .{ .nsg = nsg, .n0 = N0, .n01 = N01 };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvMulti3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                    _ = try pd.encodeGemvMulti3(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
                }
            }.go, .{ &ctx, sp, x0, x1, x2, wq, ws, y2 });
            try expectBitExact(name, y1, y2);
        }
    }
}

test "gpu-f5a-parity: 3. hint8_decode STEP 3, 8, 11, 18 (all 6 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.f5a_dispatch;
    const pg = nax_int8.f5a_graphs;

    // 1. STEP 3: ALL 2 graphs (bm1 & bm16) across ALL 3 derived H_BLK in {64, 128, 256} (exercises RR in {2, 4, 8}!)
    for (pg.FUSED_ROT_S3_TABLE, 0..) |entry, idx| {
        for ([_]struct { k: u32, is_row: bool }{
            .{ .k = 192, .is_row = true },
            .{ .k = 384, .is_row = true },
            .{ .k = 512, .is_row = false },
        }) |cfg| {
            try arena.reset();
            const M: u32 = if (entry.max_m == 1) 1 else 16;
            const N: u32 = 203;
            const K: u32 = cfg.k;
            const is_row: bool = cfg.is_row;
            const b_blk: u32 = nax_int8.f5a_rules.resolveHint8FormatDims(K).?.h_blk;

            const x = try allocZero(&arena, &.{ M, K }, .bfloat16);
            const wq = try allocZero(&arena, &.{ N, K }, .int8);
            const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
            const y1 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0x5A);
            fillBf16Rand(x, 5600 + idx * 10 + b_blk, 1.0);
            fillI8Rand(wq, 5601 + idx * 10 + b_blk);
            fillPosF32Rand(ws, 5602 + idx * 10 + b_blk, 0.03);

            const lpr: u32 = b_blk / 16;
            const bn: u32 = 4 * (32 / lpr);
            const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 3\n#define IS_ROW_MODE {d}\n", .{
                sign_lut.SIGN_LUT_HEADER, @intFromBool(is_row),
            });
            defer alloc.free(hdr);
            const v1_ins = [_]qs.Tensor{ x, wq, ws };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
                .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(v1InvSqrtBits(b_blk))) } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            };
            var lbl: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "s3_frot_{d}_b{d}", .{ idx, b_blk });
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "wq", "ws" }, &.{"y"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

            const sp: pd.FusedRotS3Spec = .{};
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.FusedRotS3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                    _ = try pd.encodeFusedRotS3(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
                }
            }.go, .{ &ctx, sp, x, wq, ws, y2 });
            try expectBitExact(name, y1, y2);
        }
    }

    // 2. STEP 8: ALL 2 graphs (bm1 & bm16) across NSG in {2, 4}
    for (pg.I8_SMALLM_S8_TABLE, 0..) |entry, idx| {
        for ([_]u32{ 4, 2 }) |nsg| {
            try arena.reset();
            const M: u32 = if (entry.max_m == 1) 1 else if (nsg == 4) 16 else 5;
            const N: u32 = 203;
            const K: u32 = 512;

            const xq = try allocZero(&arena, &.{ M, K }, .int8);
            const xs = try allocZero(&arena, &.{ M, K / 256 }, .float32);
            const wq = try allocZero(&arena, &.{ N, K }, .int8);
            const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
            const y1 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0x5A);
            fillI8Rand(xq, 5700 + idx * 10 + nsg);
            fillPosF32Rand(xs, 5701 + idx * 10 + nsg, 0.03);
            fillI8Rand(wq, 5702 + idx * 10 + nsg);
            fillPosF32Rand(ws, 5703 + idx * 10 + nsg, 0.03);

            const bn: u32 = nsg * 2;
            const tg_x: u32 = nsg * 32;
            const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n#define GEMV_NSG {d}\n", .{nsg});
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq, wq, xs, ws };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            };
            var lbl: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "s8_i8sm_{d}_sg{d}", .{ idx, nsg });
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, defs, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

            const sp: pd.I8SmallMS8Spec = .{ .nsg = nsg };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.I8SmallMS8Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                    _ = try pd.encodeI8SmallMS8(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
                }
            }.go, .{ &ctx, sp, xq, xs, wq, ws, y2 });
            try expectBitExact(name, y1, y2);
        }
    }

    // 3. STEP 11: SWIGLU_ROT_S11_TABLE (bf16_bf16) at M=1 and M=4
    for ([_]u32{ 1, 4 }) |M| {
        try arena.reset();
        const N: u32 = 203;
        const x_gu = try allocZero(&arena, &.{ M, 1024 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, N }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, .bfloat16, 0x5A);
        fillBf16Rand(x_gu, 5800 + M, 1.5);
        fillI8Rand(wq, 5801 + M);
        fillPosF32Rand(ws, 5802 + M, 0.03);

        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 11\n#define IS_ROW_MODE 0\n", .{sign_lut.SIGN_LUT_HEADER});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x_gu, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "K", .value = .{ .int = 512 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "s11_swrot_m{d}", .{M});
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_gu", "wq", "ws" }, &.{"y"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 7) / 8) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeSwigluRotS11(c.dev, &c.pipelines, enc, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, x_gu, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }

    // 4. STEP 18: Q4_AFFINE_S18_TABLE (`stg_bf16_bf16_bf16`) across BOTH v1-derived mode 2 (SUM64_TG=1) and mode 1 (SUM64_TG=0)
    for ([_]struct { m: u32, k: u32, n: u32, expect_mode: u8 }{
        .{ .m = 2, .k = 512, .n = 203, .expect_mode = 2 },
        .{ .m = 4, .k = 2048, .n = 64, .expect_mode = 1 }, // x_bytes=16384, x+sum=16896 -> v1 picks mode 1
        .{ .m = 2, .k = 4096, .n = 32, .expect_mode = 1 },
    }) |cfg| {
        try arena.reset();
        const mode_idx = nax_int8.f5a_rules.resolveQ4G64Mode(cfg.m, cfg.k, false);
        try std.testing.expectEqual(cfg.expect_mode, mode_idx);
        const sum64 = (mode_idx == 2);
        const x_rot = try allocZero(&arena, &.{ cfg.m, cfg.k }, .bfloat16);
        const w = try allocZero(&arena, &.{ cfg.n, cfg.k / 8 }, .uint32);
        const scales = try allocZero(&arena, &.{ cfg.n, cfg.k / 64 }, .bfloat16);
        const biases = try allocZero(&arena, &.{ cfg.n, cfg.k / 64 }, .bfloat16);
        const y1 = try allocSentinel(&arena, &.{ cfg.m, cfg.n }, .bfloat16, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ cfg.m, cfg.n }, .bfloat16, 0x5A);
        fillBf16Rand(x_rot, 5900 + cfg.k + cfg.m, 1.0);
        fillU32Rand(w, 5901 + cfg.k + cfg.m);
        fillBf16Rand(scales, 5902 + cfg.k + cfg.m, 0.05);
        fillBf16Rand(biases, 5903 + cfg.k + cfg.m, 0.05);

        const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG {d}\n", .{@intFromBool(sum64)});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x_rot, w, scales, biases };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(cfg.m) } },
            .{ .name = "K_DIM", .value = .{ .int = @intCast(cfg.k) } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "BT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "s18_q4aff_m{d}_k{d}_mode{d}", .{ cfg.m, cfg.k, mode_idx });
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "w", "scales", "biases" }, &.{"y"}, defs, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((cfg.n + 15) / 16) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: pd.Q4AffineS18Spec = .{};
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.Q4AffineS18Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeQ4AffineS18(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ &ctx, sp, x_rot, w, scales, biases, y2 });
        try expectBitExact(name, y1, y2);
    }
}

// =============================================================================
// Part 2: Fail-Closed FnConstants.none + 8 Compiled Kernel-Code Mutants
// =============================================================================
test "gpu-f5a-parity: 4. FnConstants.none fail-closed & 8 real compiled kernel-code mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.f5a_dispatch;
    var mut_cache = qs.PipelineCache.init(alloc);
    defer mut_cache.deinit();

    // Fail-closed FnConstants.none check on every F5a core family
    try expectFcNoneFailsClosed(&ctx, pd.MOE_COOP_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.MOE_GEMV_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.GEMV_S2_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.GEMV_SMEMX_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.GEMV_M3_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.S3_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.S8_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.S11_BUNDLES[0]);
    try expectFcNoneFailsClosed(&ctx, pd.S18_BUNDLES[0]);

    // Mutant 1: MOE_COOP (`NaxInt8MoeCore::run_v1_coop_fg`) negate scale product
    {
        try arena.reset();
        const xq = try allocZero(&arena, &.{ 16, 256 }, .int8);
        const xs = try allocZero(&arena, &.{ 1, 16 }, .float32);
        const w = try allocZero(&arena, &.{ 1, 128, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 128, 1 }, .float32);
        const tiles = try allocZero(&arena, &.{ 1, 4 }, .uint32);
        const tcount = try allocZero(&arena, &.{1}, .uint32);
        const rmap = try allocZero(&arena, &.{16}, .uint32);
        const y_ok = try allocSentinel(&arena, &.{ 16, 128 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 16, 128 }, .bfloat16, 0x5A);
        fillI8Rand(xq, 6800);
        fillPosF32Rand(xs, 6801, 0.04);
        fillI8Rand(w, 6802);
        fillPosF32Rand(ws, 6803, 0.04);
        const ts = tiles.hostSlice(u32).?;
        ts[0] = 0; ts[1] = 0; ts[2] = 16; ts[3] = 0;
        tcount.hostSlice(u32).?[0] = 1;
        for (rmap.hostSlice(u32).?, 0..) |*rv, i| rv.* = @intCast(i);
        const sp: pd.MoeCoopSpec = .{ .fg = 256, .mapped = true, .n = 128, .k = 256, .max_tiles = 1, .xs_rows = 16 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor) !void {
                _ = try pd.encodeMoeCoop(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }.go, .{ &ctx, sp, xq, xs, w, ws, tiles, tcount, rmap, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(200, 128);
        try fc.putUint32(201, 256);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.MOE_COOP_BUNDLES[0], &fc,
            "xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g]",
            "-xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g]",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor) !void {
                _ = try pd.encodeMoeCoopWithPso(enc, pso, s, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }.go, .{ pso_mut, sp, xq, xs, w, ws, tiles, tcount, rmap, y_mut });
        try expectNotEqualBytes("moe_coop_code_mutant", y_ok, y_mut);
    }

    // Mutant 2: MOE_GEMV (`Hint8MoeV1GemvCore`) negate dot_val
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 2, 512 }, .float32);
        const w = try allocZero(&arena, &.{ 2, 16, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 16, 2 }, .float32);
        const inds = try allocZero(&arena, &.{4}, .uint32);
        const y_ok = try allocSentinel(&arena, &.{ 4, 16 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 4, 16 }, .bfloat16, 0x5A);
        fillF32Rand(x_rot, 6810, 1.0);
        fillI8Rand(w, 6811);
        fillPosF32Rand(ws, 6812, 0.04);
        fillExpertInds(inds, 2, 6813);
        const sp: pd.MoeGemvSpec = .{ .total_pairs = 4, .n = 16, .k = 512, .topk = 2, .is_stage1 = true };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeGemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeMoeGemv(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ &ctx, sp, x_rot, w, ws, inds, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(200, 16);
        try fc.putUint32(201, 512);
        try fc.putUint32(203, 2);
        try fc.putUint32(204, 1);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.MOE_GEMV_BUNDLES[0], &fc,
            "acc = metal::fma(dot_val, ws_row[g], acc);",
            "acc = metal::fma(-dot_val, ws_row[g], acc);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.MoeGemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeMoeGemvWithPso(enc, pso, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ pso_mut, sp, x_rot, w, ws, inds, y_mut });
        try expectNotEqualBytes("moe_gemv_code_mutant", y_ok, y_mut);
    }

    // Mutant 3: GEMV_S2 (`NaxInt8GemvCore`) negate dot fold
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillBf16Rand(x_rot, 6820, 1.0);
        fillI8Rand(wq, 6821);
        fillPosF32Rand(ws, 6822, 0.04);
        const sp: pd.GemvStep2Spec = .{ .nsg = 4, .fast_mode = 0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(208, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(210, 4);
        try fc.putUint32(211, 0);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.GEMV_S2_BUNDLES[0], &fc,
            "*a = is_row ? (*a + d) : metal::fma(d, ws, *a);",
            "*a = is_row ? (*a - d) : metal::fma(-d, ws, *a);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, y_mut });
        try expectNotEqualBytes("gemv_s2_code_mutant", y_ok, y_mut);
    }

    // Mutant 4: GEMV_SMEMX (`NaxInt8GenericGemvCore`) negate dot fold
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .float32, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .float32, 0x5A);
        fillBf16Rand(x_rot, 6830, 1.0);
        fillI8Rand(wq, 6831);
        fillPosF32Rand(ws, 6832, 0.04);
        const sp: pd.GemvStep2Spec = .{ .nsg = 4, .fast_mode = 3 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(208, 256);
        try fc.putUint32(209, 0);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.GEMV_SMEMX_BUNDLES[0], &fc,
            "*a = is_row ? (*a + d) : metal::fma(d, ws, *a);",
            "*a = is_row ? (*a - d) : metal::fma(-d, ws, *a);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, y_mut });
        try expectNotEqualBytes("gemv_smemx_code_mutant", y_ok, y_mut);
    }

    // Mutant 5: FUSED_ROT_S3 (`Hint8FusedRotGemvCore`) negate rotated activation lane 0
    {
        try arena.reset();
        const x = try allocZero(&arena, &.{ 1, 512 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillBf16Rand(x, 6840, 1.0);
        fillI8Rand(wq, 6841);
        fillPosF32Rand(ws, 6842, 0.04);
        const sp: pd.FusedRotS3Spec = .{};
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.FusedRotS3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeFusedRotS3(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x, wq, ws, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(208, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(214, v1InvSqrtBits(256));
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.S3_BUNDLES[0], &fc,
            "xs_rot[tg_off + 0] = v0 * c;",
            "xs_rot[tg_off + 0] = -v0 * c;",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.FusedRotS3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeFusedRotS3WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x, wq, ws, y_mut });
        try expectNotEqualBytes("s3_frot_code_mutant", y_ok, y_mut);
    }

    // Mutant 6: I8_SMALLM_S8 (`Hint8I8SmallMGemvCore`) negate integer dot
    {
        try arena.reset();
        const xq = try allocZero(&arena, &.{ 1, 512 }, .int8);
        const xs = try allocZero(&arena, &.{ 1, 2 }, .float32);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillI8Rand(xq, 6850);
        fillPosF32Rand(xs, 6851, 0.04);
        fillI8Rand(wq, 6852);
        fillPosF32Rand(ws, 6853, 0.04);
        const sp: pd.I8SmallMS8Spec = .{ .nsg = 4 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.I8SmallMS8Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeI8SmallMS8(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ &ctx, sp, xq, xs, wq, ws, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(210, 4);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.S8_BUNDLES[0], &fc,
            "*a = metal::fma(float(d), xs_v * w_scale, *a);",
            "*a = metal::fma(-float(d), xs_v * w_scale, *a);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.I8SmallMS8Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeI8SmallMS8WithPso(enc, pso, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ pso_mut, sp, xq, xs, wq, ws, y_mut });
        try expectNotEqualBytes("s8_i8sm_code_mutant", y_ok, y_mut);
    }

    // Mutant 7: SWIGLU_ROT_S11 (`Hint8SwigluRotGemvCore`) negate FMA
    {
        try arena.reset();
        const x_gu = try allocZero(&arena, &.{ 1, 1024 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillBf16Rand(x_gu, 6860, 1.5);
        fillI8Rand(wq, 6861);
        fillPosF32Rand(ws, 6862, 0.04);
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeSwigluRotS11(c.dev, &c.pipelines, enc, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, x_gu, wq, ws, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(207, 1);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.S11_BUNDLES[0], &fc,
            "float v0 = (g0f / (1.0f + metal::exp(-g0f))) * float(u0[0]);",
            "float v0 = -(g0f / (1.0f + metal::exp(-g0f))) * float(u0[0]);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeSwigluRotS11WithPso(enc, pso, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, x_gu, wq, ws, y_mut });
        try expectNotEqualBytes("s11_swrot_code_mutant", y_ok, y_mut);
    }

    // Mutant 8: Q4_AFFINE_S18 (`Hint8Q4G64AffineGemvCore`) negate dot FMA
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .bfloat16);
        const w = try allocZero(&arena, &.{ 64, 64 }, .uint32);
        const scales = try allocZero(&arena, &.{ 64, 8 }, .bfloat16);
        const biases = try allocZero(&arena, &.{ 64, 8 }, .bfloat16);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillBf16Rand(x_rot, 6870, 1.0);
        fillU32Rand(w, 6871);
        fillBf16Rand(scales, 6872, 0.05);
        fillBf16Rand(biases, 6873, 0.05);
        const sp: pd.Q4AffineS18Spec = .{};
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.Q4AffineS18Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeQ4AffineS18(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ &ctx, sp, x_rot, w, scales, biases, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(207, 1);
        try fc.putUint32(215, 1);
        try fc.putUint32(216, 1);
        const pso_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, pd.S18_BUNDLES[0], &fc,
            "acc[m] = metal::fma(d, ws_cur, acc[m]);",
            "acc[m] = metal::fma(-d, ws_cur, acc[m]);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.Q4AffineS18Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                _ = try pd.encodeQ4AffineS18WithPso(enc, pso, s, a0, a1, a2, a3, a4);
            }
        }.go, .{ pso_mut, sp, x_rot, w, scales, biases, y_mut });
        try expectNotEqualBytes("s18_q4aff_code_mutant", y_ok, y_mut);
    }
}

// =============================================================================
// Part 3: Standard `-Dmicrobench` Paired Speed Gate (14 Real Caller Shapes)
// =============================================================================
test "gpu-f5a-abba: standard -Dmicrobench paired speed gate (14 served/model rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.f5a_dispatch;
    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};

    // Row 1: MOE_COOP (`map` S2 K=512 N=2048) — Qwen4 MoE prefill shape (dir retired)
    for ([_]struct { label: []const u8, mapped: bool, k: u32, n: u32, seed: u64 }{
        .{ .label = "02_moe_coop_map_s2_k512_n2048_bf16", .mapped = true, .k = 512, .n = 2048, .seed = 9120 },
    }) |row| {
        try arena.reset();
        const E: u32 = 16;
        const TILES: u32 = 16;
        const PAIRS: u32 = TILES * 64;
        const KG: u32 = row.k / 256;
        const xq = try allocZero(&arena, &.{ PAIRS, row.k }, .int8);
        const xs = try allocZero(&arena, &.{ KG, PAIRS }, .float32);
        const w = try allocZero(&arena, &.{ E, row.n, row.k }, .int8);
        const ws = try allocZero(&arena, &.{ E, row.n, KG }, .float32);
        const tiles = try allocZero(&arena, &.{ TILES, 4 }, .uint32);
        const tcount = try allocZero(&arena, &.{1}, .uint32);
        const rmap = try allocZero(&arena, &.{PAIRS}, .uint32);
        const y = try allocZero(&arena, &.{ PAIRS, row.n }, .bfloat16);
        fillI8Rand(xq, row.seed);
        fillPosF32Rand(xs, row.seed + 1, 0.03);
        fillI8Rand(w, row.seed + 2);
        fillPosF32Rand(ws, row.seed + 3, 0.03);
        const ts = tiles.hostSlice(u32).?;
        for (0..TILES) |t| {
            ts[t * 4 + 0] = @intCast(t * 64);
            ts[t * 4 + 1] = @intCast(t % E);
            ts[t * 4 + 2] = 64;
            ts[t * 4 + 3] = 0;
        }
        tcount.hostSlice(u32).?[0] = TILES;
        for (rmap.hostSlice(u32).?, 0..) |*rv, i| rv.* = @intCast((i * 13 + 7) % PAIRS);

        const hdr = try std.fmt.allocPrint(alloc, "#define KERNEL_MODE 3\n{s}", .{v1_mpp});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ xq, w, xs, ws, tiles, tcount, rmap };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = @intCast(row.k) } },
            .{ .name = "N", .value = .{ .int = @intCast(row.n) } },
            .{ .name = "FG", .value = .{ .int = 256 } },
            .{ .name = "MAP", .value = .{ .int = @intFromBool(row.mapped) } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "XQ", "W", "XS", "WS", "TILES", "TCOUNT", "RMAP" }, &.{"Y"}, hdr, v1_hint8_moe, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.MoeCoopSpec = .{ .fg = 256, .mapped = row.mapped, .n = row.n, .k = row.k, .max_tiles = TILES, .xs_rows = PAIRS };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.MoeCoopSpec, xq: qs.Tensor, xs: qs.Tensor, w: qs.Tensor, ws: qs.Tensor, tiles: qs.Tensor, tc: qs.Tensor, rm: ?qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ (row.n / 128) * 256, TILES, 1 }, .sp = sp, .xq = xq, .xs = xs, .w = w, .ws = ws, .tiles = tiles, .tc = tcount, .rm = if (row.mapped) rmap else null, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeMoeCoop(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xq, a.xs, a.w, a.ws, a.tiles, a.tc, a.rm, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Rows 3-4: MOE_GEMV (`S1 K=2048 N=1024`, `S2 K=512 N=2048`, pairs=8, topk=8) — Qwen4 MoE decode
    for ([_]struct { label: []const u8, s1: bool, k: u32, n: u32, seed: u64 }{
        .{ .label = "03_moe_gemv_s1_k2048_n1024_bf16", .s1 = true, .k = 2048, .n = 1024, .seed = 9200 },
        .{ .label = "04_moe_gemv_s2_k512_n2048_bf16", .s1 = false, .k = 512, .n = 2048, .seed = 9220 },
    }) |row| {
        try arena.reset();
        const E: u32 = 16;
        const TOPK: u32 = 8;
        const PAIRS: u32 = 8;
        const x_rows: u32 = if (row.s1) 1 else PAIRS;
        const x_rot = try allocZero(&arena, &.{ x_rows, row.k }, .float32);
        const w = try allocZero(&arena, &.{ E, row.n, row.k }, .int8);
        const ws = try allocZero(&arena, &.{ E, row.n, row.k / 256 }, .float32);
        const inds = try allocZero(&arena, &.{PAIRS}, .uint32);
        const y = try allocZero(&arena, &.{ PAIRS, row.n }, .bfloat16);
        fillF32Rand(x_rot, row.seed, 1.0);
        fillI8Rand(w, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);
        fillExpertInds(inds, E, row.seed + 3);

        const v1_ins = [_]qs.Tensor{ x_rot, w, ws, inds };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = @intCast(row.k) } },
            .{ .name = "N", .value = .{ .int = @intCast(row.n) } },
            .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "IS_STAGE1", .value = .{ .int = @intFromBool(row.s1) } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "X_ROT", "W", "WS", "INDS" }, &.{"Y"}, "#define KERNEL_MODE 4\n", v1_hint8_moe, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.MoeGemvSpec = .{ .total_pairs = PAIRS, .n = row.n, .k = row.k, .topk = TOPK, .is_stage1 = row.s1 };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.MoeGemvSpec, xr: qs.Tensor, w: qs.Tensor, ws: qs.Tensor, inds: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((row.n + 7) / 8) * 256, PAIRS, 1 }, .sp = sp, .xr = x_rot, .w = w, .ws = ws, .inds = inds, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeMoeGemv(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.w, a.ws, a.inds, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Rows 5-8: GEMV_STEP2 & GEMV_SMEMX (DeepSeek V4.1 + Qwen4/Inkling2 real shapes)
    for ([_]struct { label: []const u8, m: u32, n: u32, k: u32, x_dt: qs.DType, out_dt: qs.DType, fm: u8, nsg: u32, seed: u64 }{
        .{ .label = "05_gemv_s2_m1_k5120_n65536_bf16_f32_fast1", .m = 1, .n = 65536, .k = 5120, .x_dt = .bfloat16, .out_dt = .float32, .fm = 1, .nsg = 4, .seed = 9300 },
        .{ .label = "06_gemv_s2_m4_k2048_n4096_bf16_bf16_nsg4", .m = 4, .n = 4096, .k = 2048, .x_dt = .bfloat16, .out_dt = .bfloat16, .fm = 0, .nsg = 4, .seed = 9320 },
        .{ .label = "07_gemv_s2_m1_k2048_n4096_f32_bf16_pair1", .m = 1, .n = 4096, .k = 2048, .x_dt = .float32, .out_dt = .bfloat16, .fm = 2, .nsg = 4, .seed = 9340 },
        .{ .label = "08_gemv_smemx_m4_k5120_n4096_bf16_f32", .m = 4, .n = 4096, .k = 5120, .x_dt = .bfloat16, .out_dt = .float32, .fm = 3, .nsg = 4, .seed = 9360 },
    }) |row| {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ row.m, row.k }, row.x_dt);
        const wq = try allocZero(&arena, &.{ row.n, row.k }, .int8);
        const ws = try allocZero(&arena, &.{ row.k / 256, row.n }, .float32);
        const y = try allocZero(&arena, &.{ row.m, row.n }, row.out_dt);
        fillFloatByDType(x_rot, row.seed, 1.0);
        fillI8Rand(wq, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);

        const rpt: u32 = if (row.fm == 1) 2 else 1;
        const pair_v: u32 = if (row.fm == 2) 1 else 0;
        const smem_v: u32 = if (row.fm == 3) 1 else 0;
        const bn: u32 = row.nsg * 2 * rpt;
        const tg_x: u32 = row.nsg * 32;
        const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG {d}\n#define GEMV_RPT {d}\n#define GEMV_PAIR {d}\n#define GEMV_SMEM_X {d}\n", .{
            row.nsg, rpt, pair_v, smem_v,
        });
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(row.m) } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "XT", .value = .{ .dtype = row.x_dt } },
            .{ .name = "TY", .value = .{ .dtype = row.out_dt } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.GemvStep2Spec = .{ .nsg = row.nsg, .fast_mode = row.fm };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, tg: [3]u32, sp: pd.GemvStep2Spec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((row.n + bn - 1) / bn) * tg_x, 1, 1 }, .tg = .{ tg_x, 1, 1 }, .sp = sp, .xr = x_rot, .wq = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, a.tg);
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeGemvStep2(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.wq, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 9: GEMV_MULTI3 (`M=1, K=2048, N=6144`, Inkling2 fused QKV)
    {
        try arena.reset();
        const M: u32 = 1;
        const K: u32 = 2048;
        const N: u32 = 6144;
        const x0 = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const x1 = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const x2 = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillBf16Rand(x0, 9400, 1.0);
        fillBf16Rand(x1, 9401, 1.0);
        fillBf16Rand(x2, 9402, 1.0);
        fillI8Rand(wq, 9403);
        fillPosF32Rand(ws, 9404, 0.03);
        const v1_ins = [_]qs.Tensor{ x0, x1, x2, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "N0", .value = .{ .int = 2048 } },
            .{ .name = "N01", .value = .{ .int = 4096 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "09_gemv_m3_m1_k2048_n6144_bf16_bf16", &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, "#define HINT8_STEP 5\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.GemvMulti3Spec = .{ .nsg = 4, .n0 = 2048, .n01 = 4096 };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.GemvMulti3Spec, x0: qs.Tensor, x1: qs.Tensor, x2: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((N + 7) / 8) * 128, 1, 1 }, .sp = sp, .x0 = x0, .x1 = x1, .x2 = x2, .wq = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "09_gemv_m3_m1_k2048_n6144_bf16_bf16", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeGemvMulti3(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.x0, a.x1, a.x2, a.wq, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Rows 10-11: FUSED_ROT_S3 (`M=1` and `M=4`, `K=2048, N=4096` Qwen4 fused rotate + GEMV)
    for ([_]struct { label: []const u8, m: u32, seed: u64 }{
        .{ .label = "10_s3_frot_m1_k2048_n4096_bf16_bf16", .m = 1, .seed = 9500 },
        .{ .label = "11_s3_frot_m4_k2048_n4096_bf16_bf16", .m = 4, .seed = 9520 },
    }) |row| {
        try arena.reset();
        const K: u32 = 2048;
        const N: u32 = 4096;
        const x = try allocZero(&arena, &.{ row.m, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y = try allocZero(&arena, &.{ row.m, N }, .bfloat16);
        fillBf16Rand(x, row.seed, 1.0);
        fillI8Rand(wq, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);
        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 3\n#define IS_ROW_MODE 0\n", .{sign_lut.SIGN_LUT_HEADER});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(row.m) } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(v1InvSqrtBits(256))) } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "x", "wq", "ws" }, &.{"y"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.FusedRotS3Spec = .{};
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.FusedRotS3Spec, x: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((N + 7) / 8) * 128, 1, 1 }, .sp = sp, .x = x, .wq = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeFusedRotS3(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.x, a.wq, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 12: I8_SMALLM_S8 (`M=4, K=2048, N=4096`, Qwen4 small-M W8A8 SIMD GEMV)
    {
        try arena.reset();
        const M: u32 = 4;
        const K: u32 = 2048;
        const N: u32 = 4096;
        const xq = try allocZero(&arena, &.{ M, K }, .int8);
        const xs = try allocZero(&arena, &.{ M, K / 256 }, .float32);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillI8Rand(xq, 9600);
        fillPosF32Rand(xs, 9601, 0.03);
        fillI8Rand(wq, 9602);
        fillPosF32Rand(ws, 9603, 0.03);
        const v1_ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 4 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "12_s8_i8sm_m4_k2048_n4096_bf16", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.I8SmallMS8Spec = .{ .nsg = 4 };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.I8SmallMS8Spec, xq: qs.Tensor, xs: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((N + 7) / 8) * 128, 1, 1 }, .sp = sp, .xq = xq, .xs = xs, .wq = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "12_s8_i8sm_m4_k2048_n4096_bf16", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeI8SmallMS8(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xq, a.xs, a.wq, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 13: SWIGLU_ROT_S11 (`M=1, K=512, N=2048`, Qwen4 MoE down)
    {
        try arena.reset();
        const M: u32 = 1;
        const N: u32 = 2048;
        const x_gu = try allocZero(&arena, &.{ M, 1024 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, N }, .float32);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillBf16Rand(x_gu, 9700, 1.5);
        fillI8Rand(wq, 9701);
        fillPosF32Rand(ws, 9702, 0.03);
        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 11\n#define IS_ROW_MODE 0\n", .{sign_lut.SIGN_LUT_HEADER});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x_gu, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "K", .value = .{ .int = 512 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "13_s11_swiglu_m1_k512_n2048_bf16", &.{ "x_gu", "wq", "ws" }, &.{"y"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, xg: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((N + 7) / 8) * 128, 1, 1 }, .xg = x_gu, .wq = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "13_s11_swiglu_m1_k512_n2048_bf16", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeSwigluRotS11(a.ctx.dev, &a.ctx.pipelines, enc, a.xg, a.wq, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 14: Q4_AFFINE_S18 (`M=1, K=2048, N=4096, stage_x=1, sum64=1`, Qwen4 affine Q4-G64 GEMV)
    {
        try arena.reset();
        const M: u32 = 1;
        const K: u32 = 2048;
        const N: u32 = 4096;
        const x_rot = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const w = try allocZero(&arena, &.{ N, K / 8 }, .uint32);
        const scales = try allocZero(&arena, &.{ N, K / 64 }, .bfloat16);
        const biases = try allocZero(&arena, &.{ N, K / 64 }, .bfloat16);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillBf16Rand(x_rot, 9800, 1.0);
        fillU32Rand(w, 9801);
        fillBf16Rand(scales, 9802, 0.05);
        fillBf16Rand(biases, 9803, 0.05);
        const v1_ins = [_]qs.Tensor{ x_rot, w, scales, biases };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "K_DIM", .value = .{ .int = @intCast(K) } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "BT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "14_s18_q4aff_m1_k2048_n4096_stg_sum64_bf16", &.{ "x_rot", "w", "scales", "biases" }, &.{"y"}, "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 1\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.Q4AffineS18Spec = .{};
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.Q4AffineS18Spec, xr: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = .{ ((N + 15) / 16) * 128, 1, 1 }, .sp = sp, .xr = x_rot, .w = w, .sc = scales, .bi = biases, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "14_s18_q4aff_m1_k2048_n4096_stg_sum64_bf16", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeQ4AffineS18(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.w, a.sc, a.bi, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    try gate.finish(14, "gpu-f5a-gemv-moe");
    try harness.doneSpeedGate();
}
