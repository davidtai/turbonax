// SPDX-License-Identifier: Apache-2.0
//! Package E F5b (`nax_int8` LM Head, 23 caller-backed graphs) GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate.
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 `src/w8a8/hint8_decode.metal` across all 23 F5b
//! graphs (STEP 6, STEP 7, STEP 9, STEP 10, STEP 12, STEP 13, STEP 15 NAX/GEMV/WideGemv, STEP 16, STEP 17),
//! using dual non-zero sentinels, exact v1 launch grids/macros, non-aligned vocab tails, `has_mask`/`softcap`,
//! STEP 17 `>8` candidates/thread (`K_LOC=8`), `FnConstants` fail-closed checks, and 7 compiled GPU mutants
//! (one per core), plus 14 standard `-Dmicrobench` paired A/B/B/A speed rows at real Qwen4 LM-head shapes.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const nax_int8 = @import("turbonax_nax_int8");
const pd = nax_int8.f5b_dispatch;
const rules = nax_int8.f5a_rules;

const v1_mpp = @embedFile("v1_mpp_metal");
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

fn fillF16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u16).?) |*v| v.* = @bitCast(@as(f16, @floatCast((r.float(f32) * 2.0 - 1.0) * scale)));
}

fn fillPosF16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u16).?) |*v| v.* = @bitCast(@as(f16, @floatCast((0.1 + r.float(f32)) * scale)));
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

fn fillI8Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(i8).?) |*v| v.* = @intCast(r.intRangeAtMost(i32, -120, 120));
}

fn fillU8Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    for (p[0..t.nbytes()]) |*v| v.* = r.int(u8);
}

fn fillMaskSparse(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const p: [*]u8 = @ptrCast(t.hostPtr().?);
    for (p[0..t.nbytes()]) |*v| v.* = if (r.intRangeLessThan(u32, 0, 8) == 0) 1 else 0;
}

fn expectBytesExact(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    try std.testing.expectEqual(a.nbytes(), b.nbytes());
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    for (pa[0..a.nbytes()], pb[0..b.nbytes()], 0..) |va, vb, i| {
        if (va != vb) {
            std.debug.print("[FAIL] {s}: byte {d} v1=0x{x:0>2} v2=0x{x:0>2}\n", .{ label, i, va, vb });
            return error.ParityMismatch;
        }
    }
}

fn bytesDiffer(a: qs.Tensor, b: qs.Tensor) bool {
    if (a.nbytes() != b.nbytes()) return true;
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    return !std.mem.eql(u8, pa[0..a.nbytes()], pb[0..b.nbytes()]);
}

fn outDtToQs(dt: pd.OutLogitDType) qs.DType {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
    };
}

fn softcapBits(softcap: f32) struct { cap: i32, inv: i32 } {
    if (softcap > 0.0) {
        return .{
            .cap = @bitCast(softcap),
            .inv = @bitCast(@as(f32, 1.0) / softcap),
        };
    }
    return .{ .cap = 0, .inv = 0 };
}

fn compileMutated(
    alloc: std.mem.Allocator,
    dev: qs.Device,
    mut_cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    needle: []const u8,
    repl: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.UnsupportedOperation;
    if (std.mem.count(u8, src, needle) != 1) return error.MutantNeedleNotUnique;
    const idx = std.mem.indexOf(u8, src, needle).?;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(alloc);
    try buf.appendSlice(alloc, src[0..idx]);
    try buf.appendSlice(alloc, repl);
    try buf.appendSlice(alloc, src[idx + needle.len ..]);
    return mut_cache.getOrCompileStaticFc(dev, .msl, buf.items, bundle.fn_name_z, bundle.math_mode, fc);
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// =============================================================================
// Test 1: STEP 6 (`Hint8BlockArgmaxCore`, 2 graphs) + STEP 7 (`Hint8BlockArgmaxReduceCore`, 1 graph)
// =============================================================================
test "gpu-f5b-parity: 1. STEP 6 & STEP 7 HINT8 block argmax & shard reduce (3 graphs, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const Case = struct {
        label: []const u8,
        m: u32,
        n: u32,
        vocab: u32,
        k: u32,
        b_blk: u32,
        fast_mode: u8,
        is_row: bool,
        has_mask: bool,
        out_dt: pd.OutLogitDType,
        softcap: f32,
        shards: u32,
        seed: u64,
    };
    const cases = [_]Case{
        .{ .label = "s6_m1_blk_f0_mask_cap", .m = 1, .n = 256, .vocab = 247, .k = 512, .b_blk = 256, .fast_mode = 0, .is_row = false, .has_mask = true, .out_dt = .bfloat16, .softcap = 30.0, .shards = 4, .seed = 100 },
        .{ .label = "s6_m1_blk_f1", .m = 1, .n = 256, .vocab = 247, .k = 512, .b_blk = 256, .fast_mode = 1, .is_row = false, .has_mask = false, .out_dt = .bfloat16, .softcap = 0.0, .shards = 2, .seed = 110 },
        .{ .label = "s6_m1_row_f2_b128", .m = 1, .n = 256, .vocab = 247, .k = 384, .b_blk = 128, .fast_mode = 2, .is_row = true, .has_mask = true, .out_dt = .float16, .softcap = 0.0, .shards = 4, .seed = 120 },
        .{ .label = "s6_m1_row_f3_b64", .m = 1, .n = 256, .vocab = 247, .k = 320, .b_blk = 64, .fast_mode = 3, .is_row = true, .has_mask = false, .out_dt = .float32, .softcap = 20.0, .shards = 1, .seed = 130 },
        .{ .label = "s6_m5_blk_f0", .m = 5, .n = 256, .vocab = 247, .k = 512, .b_blk = 256, .fast_mode = 0, .is_row = false, .has_mask = true, .out_dt = .bfloat16, .softcap = 30.0, .shards = 4, .seed = 140 },
        .{ .label = "s6_m4_row_k512_b128", .m = 4, .n = 256, .vocab = 247, .k = 512, .b_blk = 128, .fast_mode = 0, .is_row = true, .has_mask = false, .out_dt = .float32, .softcap = 0.0, .shards = 3, .seed = 150 },
    };

    for (cases) |c| {
        try arena.reset();
        const settings: rules.LmhSettings = .{ .argmax_m1_fast = c.fast_mode };
        const plan = rules.resolveS6ArgmaxPlan(c.m, c.k, c.vocab, c.is_row, settings).?;
        try std.testing.expectEqual(c.b_blk, plan.b_blk);
        const nsg = plan.nsg;
        const rpt = plan.rpt;
        const num_tgs = plan.num_tgs;

        const x_rot = try allocZero(&arena, &.{ c.m, c.k }, .float16);
        const wq = try allocZero(&arena, &.{ c.n, c.k }, .int8);
        const ws = if (c.is_row)
            try allocZero(&arena, &.{c.n}, .float32)
        else
            try allocZero(&arena, &.{ c.k / 256, c.n }, .float32);
        const mask = try allocZero(&arena, &.{c.vocab}, .uint8);
        const v1_ov = try allocSentinel(&arena, &.{ c.m, num_tgs }, .float32, 0xA5);
        const v1_oi = try allocSentinel(&arena, &.{ c.m, num_tgs }, .int32, 0xA5);
        const v2_ov = try allocSentinel(&arena, &.{ c.m, num_tgs }, .float32, 0x5A);
        const v2_oi = try allocSentinel(&arena, &.{ c.m, num_tgs }, .int32, 0x5A);
        const v1_pm = try allocSentinel(&arena, &.{ c.m, c.shards, 4 }, .float32, 0xA5);
        const v2_pm = try allocSentinel(&arena, &.{ c.m, c.shards, 4 }, .float32, 0x5A);

        fillF16Rand(x_rot, c.seed, 1.0);
        fillI8Rand(wq, c.seed + 1);
        fillPosF32Rand(ws, c.seed + 2, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 3);

        const pair: u32 = if (c.fast_mode == 3) 1 else 0;
        const hdr6 = try std.fmt.allocPrint(
            alloc,
            "#define HINT8_STEP 6\n#define IS_ROW_MODE {d}\n#define BMAX_NSG {d}\n#define BMAX_RPT {d}\n#define BMAX_PAIR {d}\n",
            .{ @intFromBool(c.is_row), nsg, rpt, pair },
        );
        defer alloc.free(hdr6);
        const sc = softcapBits(c.softcap);
        const v1_ins6 = [_]qs.Tensor{ x_rot, wq, ws, mask };
        const v1_outs6 = [_]qs.Tensor{ v1_ov, v1_oi };
        const targs6 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(c.m) } },
            .{ .name = "B_BLK", .value = .{ .int = @intCast(c.b_blk) } },
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(c.has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(c.vocab) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(num_tgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } },
        };
        var c6 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq", "ws", "mask" }, &.{ "out_v", "out_i" }, hdr6, v1_hint8_decode, &v1_ins6, &v1_outs6, &targs6);
        defer c6.deinit(alloc);
        const tg_x = nsg * 32;
        try runOne(&ctx, dispatchV1, .{ &ctx, c6, &v1_ins6, &v1_outs6, [3]u32{ num_tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

        const sp6: pd.LmhS6Spec = .{
            .vocab = c.vocab,
            .has_mask = c.has_mask,
            .out_dt = c.out_dt,
            .softcap = c.softcap,
            .settings = settings,
        };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, sp: pd.LmhS6Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS6(cx.dev, &cx.pipelines, enc, sp, xr, wq_, ws_, mk, ov, oi);
            }
        }.f, .{ &ctx, sp6, x_rot, wq, ws, mask, v2_ov, v2_oi });

        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);

        // Chain STEP 7 shard reduce
        const v1_ins7 = [_]qs.Tensor{ v1_ov, v1_oi };
        const v1_outs7 = [_]qs.Tensor{v1_pm};
        const targs7 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(c.vocab) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(num_tgs) } },
            .{ .name = "SHARDS", .value = .{ .int = @intCast(c.shards) } },
        };
        var c7 = try compileV1(alloc, &ctx, "s7_reduce", &.{ "out_v", "out_i" }, &.{"pmass"}, "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins7, &v1_outs7, &targs7);
        defer c7.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c7, &v1_ins7, &v1_outs7, [3]u32{ c.shards * 256, c.m, 1 }, [3]u32{ 256, 1, 1 } });

        const sp7: pd.LmhS7Spec = .{ .vocab = c.vocab, .shards = c.shards };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, sp: pd.LmhS7Spec, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor) !void {
                _ = try pd.encodeLmhS7(cx.dev, &cx.pipelines, enc, sp, ov, oi, pm);
            }
        }.f, .{ &ctx, sp7, v2_ov, v2_oi, v2_pm });
        try expectBytesExact(c.label, v1_pm, v2_pm);
    }
}

// =============================================================================
// Test 2: STEP 9 (1 graph) + STEP 10 (2 graphs) + STEP 12 (2 graphs) + STEP 13 (1 graph)
// =============================================================================
test "gpu-f5b-parity: 2. STEP 9/10/12/13 Q4-G64 quant, argmax & top-K LSE (6 graphs, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // STEP 9: HINT8 -> Q4-G64
    {
        try arena.reset();
        const N: u32 = 256;
        const K: u32 = 512;
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const v1_q = try allocSentinel(&arena, &.{ N, K / 2 }, .uint8, 0xA5);
        const v1_s = try allocSentinel(&arena, &.{ N, K / 64 }, .float16, 0xA5);
        const v2_q = try allocSentinel(&arena, &.{ N, K / 2 }, .uint8, 0x5A);
        const v2_s = try allocSentinel(&arena, &.{ N, K / 64 }, .float16, 0x5A);
        fillI8Rand(wq, 200);
        fillPosF32Rand(ws, 201, 0.05);
        // Zero out one 64-group to exercise max_abs == 0 branch
        const wqp = wq.hostSlice(i8).?;
        @memset(wqp[0..64], 0);

        const v1_ins = [_]qs.Tensor{ wq, ws };
        const v1_outs = [_]qs.Tensor{ v1_q, v1_s };
        var c9 = try compileV1(alloc, &ctx, "s9_h8_to_q4", &.{ "wq", "ws" }, &.{ "wq_q4", "ws_q4" }, "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &.{});
        defer c9.deinit(alloc);
        const total_g = N * (K / 64);
        const gx = ceilDiv(total_g, 256) * 256;
        try runOne(&ctx, dispatchV1, .{ &ctx, c9, &v1_ins, &v1_outs, [3]u32{ gx, 1, 1 }, [3]u32{ 256, 1, 1 } });

        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, wq_: qs.Tensor, ws_: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor) !void {
                _ = try pd.encodeLmhS9(cx.dev, &cx.pipelines, enc, wq_, ws_, q4, s4);
            }
        }.f, .{ &ctx, wq, ws, v2_q, v2_s });
        try expectBytesExact("s9_wq_q4", v1_q, v2_q);
        try expectBytesExact("s9_ws_q4", v1_s, v2_s);
    }

    // STEP 10: Q4-G64 block argmax (`f16_bm1` + `f16_bm16`)
    for ([_]struct { label: []const u8, m: u32, has_mask: bool, softcap: f32, out_dt: pd.OutLogitDType, seed: u64 }{
        .{ .label = "s10_bm1_mask_cap", .m = 1, .has_mask = true, .softcap = 30.0, .out_dt = .bfloat16, .seed = 210 },
        .{ .label = "s10_bm16_m5_f16", .m = 5, .has_mask = false, .softcap = 0.0, .out_dt = .float16, .seed = 220 },
    }) |c| {
        try arena.reset();
        const N: u32 = 256;
        const V: u32 = 247;
        const K: u32 = 512;
        const ntgs = ceilDiv(V, 32);
        const x_rot = try allocZero(&arena, &.{ c.m, K }, .float16);
        const wq4 = try allocZero(&arena, &.{ N, K / 2 }, .uint8);
        const ws4 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{V}, .uint8);
        const v1_ov = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0xA5);
        const v1_oi = try allocSentinel(&arena, &.{ c.m, ntgs }, .int32, 0xA5);
        const v2_ov = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0x5A);
        const v2_oi = try allocSentinel(&arena, &.{ c.m, ntgs }, .int32, 0x5A);
        fillF16Rand(x_rot, c.seed, 1.0);
        fillU8Rand(wq4, c.seed + 1);
        fillPosF16Rand(ws4, c.seed + 2, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 3);

        const sc = softcapBits(c.softcap);
        const v1_ins = [_]qs.Tensor{ x_rot, wq4, ws4, mask };
        const v1_outs = [_]qs.Tensor{ v1_ov, v1_oi };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(c.m) } },
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(c.has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } },
        };
        var c10 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i" }, "#define HINT8_STEP 10\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c10.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c10, &v1_ins, &v1_outs, [3]u32{ ntgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp10: pd.LmhS10Spec = .{ .vocab = V, .has_mask = c.has_mask, .out_dt = c.out_dt, .softcap = c.softcap };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, sp: pd.LmhS10Spec, xr: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS10(cx.dev, &cx.pipelines, enc, sp, xr, q4, s4, mk, ov, oi);
            }
        }.f, .{ &ctx, sp10, x_rot, wq4, ws4, mask, v2_ov, v2_oi });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
    }

    // STEP 12 (`f16_bm1` + `f16_bm16`) + STEP 13 (`s13_q4_topk_p2`)
    for ([_]struct { label: []const u8, m: u32, tk: u32, has_mask: bool, seed: u64 }{
        .{ .label = "s12_s13_bm1_tk4", .m = 1, .tk = 4, .has_mask = false, .seed = 230 },
        .{ .label = "s12_s13_bm16_m5_tk8_mask", .m = 5, .tk = 8, .has_mask = true, .seed = 240 },
    }) |c| {
        try arena.reset();
        const N: u32 = 320;
        const V: u32 = 311;
        const K: u32 = 512;
        const ntgs = ceilDiv(V, 32);
        const x_rot = try allocZero(&arena, &.{ c.m, K }, .float16);
        const wq4 = try allocZero(&arena, &.{ N, K / 2 }, .uint8);
        const ws4 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{V}, .uint8);
        const v1_ov = try allocSentinel(&arena, &.{ c.m, ntgs, c.tk }, .float32, 0xA5);
        const v1_oi = try allocSentinel(&arena, &.{ c.m, ntgs, c.tk }, .int32, 0xA5);
        const v1_om = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0xA5);
        const v1_os = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0xA5);
        const v2_ov = try allocSentinel(&arena, &.{ c.m, ntgs, c.tk }, .float32, 0x5A);
        const v2_oi = try allocSentinel(&arena, &.{ c.m, ntgs, c.tk }, .int32, 0x5A);
        const v2_om = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0x5A);
        const v2_os = try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0x5A);
        const v1_ids = try allocSentinel(&arena, &.{ c.m, c.tk }, .int32, 0xA5);
        const v1_lps = try allocSentinel(&arena, &.{ c.m, c.tk }, .float32, 0xA5);
        const v2_ids = try allocSentinel(&arena, &.{ c.m, c.tk }, .int32, 0x5A);
        const v2_lps = try allocSentinel(&arena, &.{ c.m, c.tk }, .float32, 0x5A);

        fillF16Rand(x_rot, c.seed, 1.0);
        fillU8Rand(wq4, c.seed + 1);
        fillPosF16Rand(ws4, c.seed + 2, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 3);

        const v1_ins12 = [_]qs.Tensor{ x_rot, wq4, ws4, mask };
        const v1_outs12 = [_]qs.Tensor{ v1_ov, v1_oi, v1_om, v1_os };
        const targs12 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(c.m) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(c.tk) } },
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(c.has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c12 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, "#define HINT8_STEP 12\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins12, &v1_outs12, &targs12);
        defer c12.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c12, &v1_ins12, &v1_outs12, [3]u32{ ntgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp12: pd.LmhS12Spec = .{ .vocab = V, .top_k = c.tk, .has_mask = c.has_mask };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, sp: pd.LmhS12Spec, xr: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor) !void {
                _ = try pd.encodeLmhS12(cx.dev, &cx.pipelines, enc, sp, xr, q4, s4, mk, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp12, x_rot, wq4, ws4, mask, v2_ov, v2_oi, v2_om, v2_os });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
        try expectBytesExact(c.label, v1_om, v2_om);
        try expectBytesExact(c.label, v1_os, v2_os);

        // STEP 13
        const v1_ins13 = [_]qs.Tensor{ v1_ov, v1_oi, v1_om, v1_os };
        const v1_outs13 = [_]qs.Tensor{ v1_ids, v1_lps };
        const targs13 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "TOPK", .value = .{ .int = @intCast(c.tk) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
        };
        var c13 = try compileV1(alloc, &ctx, "s13_topk_p2", &.{ "out_v", "out_i", "out_max", "out_sum" }, &.{ "top_ids", "top_lps" }, "#define HINT8_STEP 13\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins13, &v1_outs13, &targs13);
        defer c13.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c13, &v1_ins13, &v1_outs13, [3]u32{ 256, c.m, 1 }, [3]u32{ 256, 1, 1 } });

        const sp13: pd.LmhS13Spec = .{ .vocab = V, .top_k = c.tk };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, sp: pd.LmhS13Spec, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS13(cx.dev, &cx.pipelines, enc, sp, ov, oi, om, os, ids, lps);
            }
        }.f, .{ &ctx, sp13, v2_ov, v2_oi, v2_om, v2_os, v2_ids, v2_lps });
        try expectBytesExact(c.label, v1_ids, v2_ids);
        try expectBytesExact(c.label, v1_lps, v2_lps);
    }
}

// =============================================================================
// Test 3: STEP 15 (12 graphs: 6 NAX incl. M128_BN64 M=65..128 + 6 SIMT/WideGemv) + STEP 16 (1) + STEP 17 (3)
// =============================================================================
test "gpu-f5b-parity: 3. STEP 15/16/17 Q2-G64 Pass1 NAX/GEMV/WideGemv, FastMerge & Rerank (16 graphs, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // 3a. STEP 15 NAX (all 6 graphs: smallm_bn64, m128_bn64 at M=65/97/128, bn128 x nolse/lse)
    const NaxCase = struct {
        label: []const u8,
        m: u32,
        tk_p1: u32,
        need_lse: bool,
        has_mask: bool,
        softcap: f32 = 0.0,
        settings: rules.LmhSettings,
        v1_macro: []const u8,
        want_route: rules.Q2Pass1Route,
        seed: u64,
    };
    for ([_]NaxCase{
        .{ .label = "s15_nax64_nolse_tk1", .m = 8, .tk_p1 = 1, .need_lse = false, .has_mask = false, .settings = .{ .q2_wide_nax_smallm = 1 }, .v1_macro = "Q2_WIDE_NAX_SMALLM", .want_route = .nax_smallm_bn64, .seed = 300 },
        .{ .label = "s15_nax64_lse_mask", .m = 8, .tk_p1 = 4, .need_lse = true, .has_mask = true, .settings = .{ .q2_wide_nax_smallm = 1 }, .v1_macro = "Q2_WIDE_NAX_SMALLM", .want_route = .nax_smallm_bn64, .seed = 310 },
        .{ .label = "s15_nax_m128_bn64_m65_tk1", .m = 65, .tk_p1 = 1, .need_lse = false, .has_mask = false, .settings = .{ .q2_wide_nax_m128_bn64 = true }, .v1_macro = "Q2_WIDE_NAX_M128_BN64", .want_route = .nax_m128_bn64, .seed = 312 },
        .{ .label = "s15_nax_m128_bn64_m97_mask", .m = 97, .tk_p1 = 4, .need_lse = false, .has_mask = true, .softcap = 30.0, .settings = .{ .q2_wide_nax_m128_bn64 = true }, .v1_macro = "Q2_WIDE_NAX_M128_BN64", .want_route = .nax_m128_bn64, .seed = 314 },
        .{ .label = "s15_nax_m128_bn64_m128_lse", .m = 128, .tk_p1 = 4, .need_lse = true, .has_mask = true, .settings = .{ .q2_wide_nax_m128_bn64 = true }, .v1_macro = "Q2_WIDE_NAX_M128_BN64", .want_route = .nax_m128_bn64, .seed = 316 },
        .{ .label = "s15_nax128_nolse_m20", .m = 20, .tk_p1 = 4, .need_lse = false, .has_mask = false, .settings = .{ .q2_wide_nax = true }, .v1_macro = "Q2_WIDE_NAX", .want_route = .nax_bn128, .seed = 320 },
        .{ .label = "s15_nax128_lse_m20_mask", .m = 20, .tk_p1 = 8, .need_lse = true, .has_mask = true, .settings = .{ .q2_wide_nax = true }, .v1_macro = "Q2_WIDE_NAX", .want_route = .nax_bn128, .seed = 330 },
    }) |c| {
        try arena.reset();
        const N: u32 = 320;
        const V: u32 = 307;
        const K: u32 = 512;
        const plan = rules.resolveQ2Pass1Plan(c.m, K, V, c.tk_p1, c.settings).?;
        try std.testing.expectEqual(c.want_route, plan.route);
        const ntgs = plan.num_tgs;
        const topk1 = (c.tk_p1 == 1 and !c.need_lse);
        const x_rot = try allocZero(&arena, &.{ c.m, K }, .float16);
        const wq2 = try allocZero(&arena, &.{ N, K / 4 }, .uint8);
        const ws2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const wb2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{V}, .uint8);
        const ov_sh2 = [_]usize{ c.m, ntgs };
        const ov_sh3 = [_]usize{ c.m, ntgs, c.tk_p1 };
        const ov_sh: []const usize = if (topk1) &ov_sh2 else &ov_sh3;
        const v1_ov = try allocSentinel(&arena, ov_sh, .float32, 0xA5);
        const v1_oi = try allocSentinel(&arena, ov_sh, .int32, 0xA5);
        const v2_ov = try allocSentinel(&arena, ov_sh, .float32, 0x5A);
        const v2_oi = try allocSentinel(&arena, ov_sh, .int32, 0x5A);
        const v1_om: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0xA5) else null;
        const v1_os: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0xA5) else null;
        const v2_om: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0x5A) else null;
        const v2_os: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0x5A) else null;

        fillF16Rand(x_rot, c.seed, 1.0);
        fillU8Rand(wq2, c.seed + 1);
        fillPosF16Rand(ws2, c.seed + 2, 0.05);
        fillF16Rand(wb2, c.seed + 3, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 4);

        const hdr = try std.fmt.allocPrint(
            alloc,
            "{s}\n#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define {s} 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n",
            .{ v1_mpp, c.v1_macro, @intFromBool(c.need_lse), @intFromBool(topk1) },
        );
        defer alloc.free(hdr);
        const sc = softcapBits(c.softcap);
        const v1_ins = [_]qs.Tensor{ x_rot, wq2, ws2, wb2, mask };
        const outs2 = [_]qs.Tensor{ v1_ov, v1_oi };
        const outs4 = [_]qs.Tensor{ v1_ov, v1_oi, v1_om orelse v1_ov, v1_os orelse v1_ov };
        const v1_outs: []const qs.Tensor = if (c.need_lse) &outs4 else &outs2;
        const onames2 = [_][]const u8{ "out_v", "out_i" };
        const onames4 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(c.has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(c.tk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (c.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &v1_ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, v1_outs, [3]u32{ ntgs * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = c.tk_p1, .need_lse = c.need_lse, .has_mask = c.has_mask, .softcap = c.softcap, .settings = c.settings };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, xr, q2, s2, b2, mk, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi, v2_om, v2_os });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
        if (c.need_lse) {
            try expectBytesExact(c.label, v1_om.?, v2_om.?);
            try expectBytesExact(c.label, v1_os.?, v2_os.?);
        }
    }

    // 3b. STEP 15 SIMT GEMV & WideGemv (all 6 graphs) + STEP 16 FastMerge (1 graph)
    const GemvCase = struct {
        label: []const u8,
        m: u32,
        k: u32,
        tk_p1: u32,
        need_lse: bool,
        has_mask: bool,
        want_route: rules.Q2Pass1Route,
        run_s16: bool = false,
        seed: u64,
    };
    for ([_]GemvCase{
        .{ .label = "s15_tm1_nolse_tk1_s16", .m = 1, .k = 512, .tk_p1 = 1, .need_lse = false, .has_mask = false, .want_route = .simt_tm1, .run_s16 = true, .seed = 340 },
        .{ .label = "s15_tm1_lse_tk32_k2304", .m = 1, .k = 2304, .tk_p1 = 32, .need_lse = true, .has_mask = true, .want_route = .simt_tm1, .seed = 350 },
        .{ .label = "s15_tm8_nolse_m5_tk1_s16", .m = 5, .k = 512, .tk_p1 = 1, .need_lse = false, .has_mask = false, .want_route = .simt_tm8, .run_s16 = true, .seed = 360 },
        .{ .label = "s15_tm8_nolse_m20_k2304", .m = 20, .k = 2304, .tk_p1 = 4, .need_lse = false, .has_mask = false, .want_route = .simt_tm8, .seed = 370 },
        .{ .label = "s15_tm8_lse_m5_mask", .m = 5, .k = 512, .tk_p1 = 8, .need_lse = true, .has_mask = true, .want_route = .simt_tm8, .seed = 380 },
        .{ .label = "s15_widereg_nolse_m20", .m = 20, .k = 512, .tk_p1 = 4, .need_lse = false, .has_mask = false, .want_route = .simt_widereg, .seed = 390 },
        .{ .label = "s15_widereg_lse_m20_mask", .m = 20, .k = 512, .tk_p1 = 8, .need_lse = true, .has_mask = true, .want_route = .simt_widereg, .seed = 400 },
    }) |c| {
        try arena.reset();
        const N: u32 = 384;
        const V: u32 = 371;
        const simt_cfg: rules.LmhSettings = .{ .nax_available = false };
        const plan = rules.resolveQ2Pass1Plan(c.m, c.k, V, c.tk_p1, simt_cfg).?;
        try std.testing.expectEqual(c.want_route, plan.route);
        const ntgs = plan.num_tgs;
        const topk1 = (c.tk_p1 == 1 and !c.need_lse);
        const is_wide = (c.m > 16);
        const x_rot = try allocZero(&arena, &.{ c.m, c.k }, .float16);
        const wq2 = try allocZero(&arena, &.{ N, c.k / 4 }, .uint8);
        const ws2 = try allocZero(&arena, &.{ N, c.k / 64 }, .float16);
        const wb2 = try allocZero(&arena, &.{ N, c.k / 64 }, .float16);
        const mask = try allocZero(&arena, &.{V}, .uint8);
        const ov_sh2 = [_]usize{ c.m, ntgs };
        const ov_sh3 = [_]usize{ c.m, ntgs, c.tk_p1 };
        const ov_sh: []const usize = if (topk1) &ov_sh2 else &ov_sh3;
        const v1_ov = try allocSentinel(&arena, ov_sh, .float32, 0xA5);
        const v1_oi = try allocSentinel(&arena, ov_sh, .int32, 0xA5);
        const v2_ov = try allocSentinel(&arena, ov_sh, .float32, 0x5A);
        const v2_oi = try allocSentinel(&arena, ov_sh, .int32, 0x5A);
        const v1_om: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0xA5) else null;
        const v1_os: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0xA5) else null;
        const v2_om: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0x5A) else null;
        const v2_os: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &ov_sh2, .float32, 0x5A) else null;

        fillF16Rand(x_rot, c.seed, 1.0);
        fillU8Rand(wq2, c.seed + 1);
        fillPosF16Rand(ws2, c.seed + 2, 0.05);
        fillF16Rand(wb2, c.seed + 3, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 4);

        const hdr = if (is_wide)
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 1\n#define WIDE_REG_W {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{ @intFromBool(plan.wide_reg_w), @intFromBool(c.need_lse), @intFromBool(topk1), @intFromBool(plan.sum64_tg) })
        else
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{ @intFromBool(c.need_lse), @intFromBool(topk1), @intFromBool(plan.sum64_tg) });
        defer alloc.free(hdr);

        const v1_ins = [_]qs.Tensor{ x_rot, wq2, ws2, wb2, mask };
        const outs2 = [_]qs.Tensor{ v1_ov, v1_oi };
        const outs4 = [_]qs.Tensor{ v1_ov, v1_oi, v1_om orelse v1_ov, v1_os orelse v1_ov };
        const v1_outs: []const qs.Tensor = if (c.need_lse) &outs4 else &outs2;
        const onames2 = [_][]const u8{ "out_v", "out_i" };
        const onames4 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };

        var targs_buf: [9]qmlx.custom_kernel.TemplateBinding = undefined;
        var tn: usize = 0;
        if (!is_wide) {
            targs_buf[tn] = .{ .name = "BM", .value = .{ .int = @intCast(c.m) } };
            tn += 1;
        } else if (plan.wide_reg_w) {
            targs_buf[tn] = .{ .name = "WIDE_CAP", .value = .{ .int = if (c.m <= 80) 80 else 128 } };
            tn += 1;
        }
        targs_buf[tn] = .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(c.has_mask) } };
        tn += 1;
        targs_buf[tn] = .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } };
        tn += 1;
        targs_buf[tn] = .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } };
        tn += 1;
        targs_buf[tn] = .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(c.tk_p1) } };
        tn += 1;
        targs_buf[tn] = .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } };
        tn += 1;
        targs_buf[tn] = .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } };
        tn += 1;
        targs_buf[tn] = .{ .name = "XT", .value = .{ .dtype = .float16 } };
        tn += 1;
        targs_buf[tn] = .{ .name = "TY", .value = .{ .dtype = .bfloat16 } };
        tn += 1;

        var c1 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (c.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &v1_ins, v1_outs, targs_buf[0..tn]);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, v1_outs, [3]u32{ ntgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS15Spec = .{
            .vocab = V,
            .top_k_p1 = c.tk_p1,
            .need_lse = c.need_lse,
            .has_mask = c.has_mask,
            .settings = simt_cfg,
        };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, xr, q2, s2, b2, mk, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi, v2_om, v2_os });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
        if (c.need_lse) {
            try expectBytesExact(c.label, v1_om.?, v2_om.?);
            try expectBytesExact(c.label, v1_os.?, v2_os.?);
        }

        if (c.run_s16) {
            const v1_ids = try allocSentinel(&arena, &.{c.m}, .int32, 0xA5);
            const v2_ids = try allocSentinel(&arena, &.{c.m}, .int32, 0x5A);
            const v1_ins16 = [_]qs.Tensor{ v1_ov, v1_oi };
            const v1_outs16 = [_]qs.Tensor{v1_ids};
            const targs16 = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            };
            var c16 = try compileV1(alloc, &ctx, "s16_fast_merge", &.{ "out_v", "out_i" }, &.{"top_ids"}, "#define HINT8_STEP 16\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins16, &v1_outs16, &targs16);
            defer c16.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c16, &v1_ins16, &v1_outs16, [3]u32{ 256, c.m, 1 }, [3]u32{ 256, 1, 1 } });

            try runOne(&ctx, struct {
                fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS16Spec, ov: qs.Tensor, oi: qs.Tensor, ids: qs.Tensor) !void {
                    _ = try pd.encodeLmhS16(cx.dev, &cx.pipelines, enc, s, ov, oi, ids);
                }
            }.f, .{ &ctx, pd.LmhS16Spec{ .vocab = V }, v2_ov, v2_oi, v2_ids });
            try expectBytesExact(c.label, v1_ids, v2_ids);
        }
    }

    // 3c. STEP 17 Rerank (all 3 f16 graphs: greedy, topk_nolse, topk_lse; num_tgs*top_k_p1 = 600*4 = 2400 > 256*8 so K_LOC=8 eviction runs!)
    const RkCase = struct {
        label: []const u8,
        m: u32,
        tk: u32,
        need_lse: bool,
        ret_tk: bool,
        rerank_k: u32,
        is_row: bool,
        seed: u64,
    };
    for ([_]RkCase{
        .{ .label = "s17_greedy_k32_blk", .m = 2, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 32, .is_row = false, .seed = 410 },
        .{ .label = "s17_greedy_k16_row", .m = 2, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 16, .is_row = true, .seed = 420 },
        .{ .label = "s17_topk_nolse_row", .m = 2, .tk = 8, .need_lse = false, .ret_tk = true, .rerank_k = 32, .is_row = true, .seed = 430 },
        .{ .label = "s17_topk_lse_blk", .m = 2, .tk = 8, .need_lse = true, .ret_tk = true, .rerank_k = 32, .is_row = false, .seed = 440 },
    }) |c| {
        try arena.reset();
        const N: u32 = 1024;
        const V: u32 = 1003;
        const K: u32 = 512;
        const ntgs: u32 = 600; // 600 * 4 = 2400 candidates across 256 threads => 9..10 per thread (> K_LOC=8!)
        const tk_p1: u32 = 4;
        const eff_tk = c.need_lse or c.ret_tk;

        const x_rot = try allocZero(&arena, &.{ c.m, K }, .float16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (c.is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / 256, N }, .float32);
        const out_v = try allocZero(&arena, &.{ c.m, ntgs, tk_p1 }, .float32);
        const out_i = try allocZero(&arena, &.{ c.m, ntgs, tk_p1 }, .int32);
        const out_max: ?qs.Tensor = if (c.need_lse) try allocZero(&arena, &.{ c.m, ntgs }, .float32) else null;
        const out_sum: ?qs.Tensor = if (c.need_lse) try allocZero(&arena, &.{ c.m, ntgs }, .float32) else null;

        fillF16Rand(x_rot, c.seed, 1.0);
        fillI8Rand(wq, c.seed + 1);
        fillPosF32Rand(ws, c.seed + 2, 0.05);
        fillF32Rand(out_v, c.seed + 3, 5.0);
        {
            var prng = std.Random.DefaultPrng.init(c.seed + 4);
            const r = prng.random();
            for (out_i.hostSlice(i32).?) |*v| v.* = @intCast(r.intRangeLessThan(u32, 0, V));
        }
        if (c.need_lse) {
            fillF32Rand(out_max.?, c.seed + 5, 4.0);
            fillPosF32Rand(out_sum.?, c.seed + 6, 3.0);
        }

        const id_sh1 = [_]usize{c.m};
        const id_sh2 = [_]usize{ c.m, c.tk };
        const id_sh: []const usize = if (eff_tk) &id_sh2 else &id_sh1;
        const v1_ids = try allocSentinel(&arena, id_sh, .int32, 0xA5);
        const v2_ids = try allocSentinel(&arena, id_sh, .int32, 0x5A);
        const v1_lps: ?qs.Tensor = if (eff_tk) try allocSentinel(&arena, &id_sh2, .float32, 0xA5) else null;
        const v2_lps: ?qs.Tensor = if (eff_tk) try allocSentinel(&arena, &id_sh2, .float32, 0x5A) else null;

        const hdr = try std.fmt.allocPrint(
            alloc,
            "#define HINT8_STEP 17\n#define IS_ROW_MODE {d}\n#define NEED_LSE {d}\n#define RETURN_TOPK {d}\n#define RERANK_K {d}\n",
            .{ @intFromBool(c.is_row), @intFromBool(c.need_lse), @intFromBool(c.ret_tk), c.rerank_k },
        );
        defer alloc.free(hdr);

        const ins5 = [_]qs.Tensor{ x_rot, wq, ws, out_v, out_i };
        const ins7 = [_]qs.Tensor{ x_rot, wq, ws, out_v, out_i, out_max orelse out_v, out_sum orelse out_v };
        const inames5 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
        const inames7 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
        const outs1 = [_]qs.Tensor{v1_ids};
        const outs2 = [_]qs.Tensor{ v1_ids, v1_lps orelse v1_ids };
        const onames1 = [_][]const u8{"top_ids"};
        const onames2 = [_][]const u8{ "top_ids", "top_lps" };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(c.tk) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        const v1_ins: []const qs.Tensor = if (c.need_lse) &ins7 else &ins5;
        const v1_outs: []const qs.Tensor = if (eff_tk) &outs2 else &outs1;
        var c17 = try compileV1(alloc, &ctx, c.label, if (c.need_lse) &inames7 else &inames5, if (eff_tk) &onames2 else &onames1, hdr, v1_hint8_decode, v1_ins, v1_outs, &targs);
        defer c17.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c17, v1_ins, v1_outs, [3]u32{ 256, c.m, 1 }, [3]u32{ 256, 1, 1 } });

        const sp17: pd.LmhS17Spec = .{
            .vocab = V,
            .top_k_p1 = tk_p1,
            .top_k = c.tk,
            .need_lse = c.need_lse,
            .return_topk = c.ret_tk,
            .settings = .{ .q2_pass2_greedy_k = @intCast(c.rerank_k) },
        };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, ids: qs.Tensor, lps: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s, xr, wq_, ws_, ov, oi, om, os, ids, lps);
            }
        }.f, .{ &ctx, sp17, x_rot, wq, ws, out_v, out_i, out_max, out_sum, v2_ids, v2_lps });
        try expectBytesExact(c.label, v1_ids, v2_ids);
        if (eff_tk) try expectBytesExact(c.label, v1_lps.?, v2_lps.?);
    }
}

// =============================================================================
// Test 4: Compiled GPU Mutants (1 per core, 7 mutants) + Fail-Closed FnConstants Check
// =============================================================================
test "gpu-f5b-parity: 4. Compiled GPU mutants (7/7 killed) + fail-closed FnConstants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();
    var mut_cache = qs.PipelineCache.init(alloc);
    defer mut_cache.deinit();

    // Fail-closed FnConstants mismatch check on STEP 7
    {
        try arena.reset();
        const ov = try allocZero(&arena, &.{ 1, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ 1, 4 }, .int32);
        const pm = try allocZero(&arena, &.{ 1, 2, 4 }, .float32);
        var bad_fc: qs.FnConstants = .none;
        try bad_fc.putUint32(217, 128);
        try bad_fc.putUint32(218, 4);
        try bad_fc.putUint32(219, 1); // wrong shards (spec has 2)
        const bad_pso = try ctx.pipelines.getOrCompileStaticFc(
            ctx.dev,
            .msl,
            pd.LMH_S7_BUNDLE.msl_source.?,
            pd.LMH_S7_BUNDLE.fn_name_z,
            pd.LMH_S7_BUNDLE.math_mode,
            &bad_fc,
        );
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.FnConstParamMismatch,
            pd.encodeLmhS7WithPso(&enc, bad_pso, .{ .vocab = 128, .shards = 2 }, ov, oi, pm),
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Mutant 1: STEP 6 (`Hint8BlockArgmaxCore`) flip `cval > *bv` -> `cval < *bv`
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .float16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const mk = try allocZero(&arena, &.{64}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        fillF16Rand(x_rot, 500, 1.0);
        fillI8Rand(wq, 501);
        fillPosF32Rand(ws, 502, 0.05);
        const sp: pd.LmhS6Spec = .{ .vocab = 64 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS6Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS6(cx.dev, &cx.pipelines, enc, s, xr, wq_, ws_, m, ov, oi);
            }
        }.f, .{ &ctx, sp, x_rot, wq, ws, mk, good_v, good_i });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 512);
        try fc.putUint32(208, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(211, 0);
        try fc.putUint32(217, 64);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S6_BUNDLES[0], &fc, "if (cval > *bv || (cval == *bv && n_row0 < *bi))", "if (cval < *bv || (cval == *bv && n_row0 < *bi))");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS6Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS6WithPso(enc, pso, s, xr, wq_, ws_, m, ov, oi);
            }
        }.f, .{ mpso, sp, x_rot, wq, ws, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 2: STEP 7 (`Hint8BlockArgmaxReduceCore`) flip `v > bv` -> `v < bv`
    {
        try arena.reset();
        const ov = try allocZero(&arena, &.{ 1, 16 }, .float32);
        const oi = try allocZero(&arena, &.{ 1, 16 }, .int32);
        const good_pm = try allocSentinel(&arena, &.{ 1, 2, 4 }, .float32, 0xA5);
        const mut_pm = try allocSentinel(&arena, &.{ 1, 2, 4 }, .float32, 0xA5);
        fillF32Rand(ov, 510, 4.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 4);
        const sp: pd.LmhS7Spec = .{ .vocab = 128, .shards = 2 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS7Spec, a: qs.Tensor, b: qs.Tensor, pm: qs.Tensor) !void {
                _ = try pd.encodeLmhS7(cx.dev, &cx.pipelines, enc, s, a, b, pm);
            }
        }.f, .{ &ctx, sp, ov, oi, good_pm });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(217, 128);
        try fc.putUint32(218, 16);
        try fc.putUint32(219, 2);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S7_BUNDLE, &fc, "if (v > bv || (v == bv && id < bi))", "if (v < bv || (v == bv && id < bi))");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS7Spec, a: qs.Tensor, b: qs.Tensor, pm: qs.Tensor) !void {
                _ = try pd.encodeLmhS7WithPso(enc, pso, s, a, b, pm);
            }
        }.f, .{ mpso, sp, ov, oi, mut_pm });
        try std.testing.expect(bytesDiffer(good_pm, mut_pm));
    }

    // Mutant 3: STEP 9 (`Hint8ToQ4G64Core`) corrupt nibble bias `+ 8` -> `+ 7`
    {
        try arena.reset();
        const wq = try allocZero(&arena, &.{ 64, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 64 }, .float32);
        const good_q = try allocSentinel(&arena, &.{ 64, 128 }, .uint8, 0xA5);
        const good_s = try allocSentinel(&arena, &.{ 64, 4 }, .float16, 0xA5);
        const mut_q = try allocSentinel(&arena, &.{ 64, 128 }, .uint8, 0xA5);
        const mut_s = try allocSentinel(&arena, &.{ 64, 4 }, .float16, 0xA5);
        fillI8Rand(wq, 520);
        fillPosF32Rand(ws, 521, 0.05);
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, a: qs.Tensor, b: qs.Tensor, q: qs.Tensor, s: qs.Tensor) !void {
                _ = try pd.encodeLmhS9(cx.dev, &cx.pipelines, enc, a, b, q, s);
            }
        }.f, .{ &ctx, wq, ws, good_q, good_s });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 64);
        try fc.putUint32(206, 256);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S9_BUNDLE, &fc, "float(ca.x) * inv_s)), -7, 7) + 8)", "float(ca.x) * inv_s)), -7, 7) + 7)");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, a: qs.Tensor, b: qs.Tensor, q: qs.Tensor, s: qs.Tensor) !void {
                _ = try pd.encodeLmhS9WithPso(enc, pso, a, b, q, s);
            }
        }.f, .{ mpso, wq, ws, mut_q, mut_s });
        try std.testing.expect(bytesDiffer(good_q, mut_q));
    }

    // Mutant 4: STEP 10 (`Q4G64BlockArgmaxCore` / `tnx_q4_g64_gemv_acc`) negate FMA sign
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 1, 256 }, .float16);
        const q4 = try allocZero(&arena, &.{ 64, 128 }, .uint8);
        const s4 = try allocZero(&arena, &.{ 64, 4 }, .float16);
        const mk = try allocZero(&arena, &.{64}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 1, 2 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 1, 2 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 1, 2 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 1, 2 }, .int32, 0xA5);
        fillF16Rand(xr, 530, 1.0);
        fillU8Rand(q4, 531);
        fillPosF16Rand(s4, 532, 0.05);
        const sp: pd.LmhS10Spec = .{ .vocab = 64 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS10Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS10(cx.dev, &cx.pipelines, enc, s, a, b, c, m, ov, oi);
            }
        }.f, .{ &ctx, sp, xr, q4, s4, mk, good_v, good_i });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 256);
        try fc.putUint32(217, 64);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S10_BUNDLES[0], &fc, "*a = metal::fma(d, ws_cur, *a);", "*a = metal::fma(-d, ws_cur, *a);");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS10Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS10WithPso(enc, pso, s, a, b, c, m, ov, oi);
            }
        }.f, .{ mpso, sp, xr, q4, s4, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 5: STEP 13 (`Q4G64TopKPass2Core`) flip `best - lse` -> `best + lse`
    {
        try arena.reset();
        const ov = try allocZero(&arena, &.{ 1, 8, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ 1, 8, 4 }, .int32);
        const om = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const os = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const good_id = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        const good_lp = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        const mut_id = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        const mut_lp = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        fillF32Rand(ov, 540, 3.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 3);
        fillF32Rand(om, 541, 3.0);
        fillPosF32Rand(os, 542, 4.0);
        const sp: pd.LmhS13Spec = .{ .vocab = 256, .top_k = 4 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS13Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS13(cx.dev, &cx.pipelines, enc, s, a, b, c, d, ids, lps);
            }
        }.f, .{ &ctx, sp, ov, oi, om, os, good_id, good_lp });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 8);
        try fc.putUint32(222, 4);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S13_BUNDLE, &fc, "(best - lse)", "(best + lse)");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS13Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS13WithPso(enc, pso, s, a, b, c, d, ids, lps);
            }
        }.f, .{ mpso, sp, ov, oi, om, os, mut_id, mut_lp });
        try std.testing.expect(bytesDiffer(good_lp, mut_lp));
    }

    // Mutant 6: STEP 16 (`Q2G64FastMergeCore`) flip `fv > bv` -> `fv < bv`
    {
        try arena.reset();
        const ov = try allocZero(&arena, &.{ 2, 512 }, .float32);
        const oi = try allocZero(&arena, &.{ 2, 512 }, .int32);
        const good_id = try allocSentinel(&arena, &.{2}, .int32, 0xA5);
        const mut_id = try allocSentinel(&arena, &.{2}, .int32, 0xA5);
        fillF32Rand(ov, 550, 4.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast((i % 512) + 1);
        const sp: pd.LmhS16Spec = .{ .vocab = 1024 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS16Spec, a: qs.Tensor, b: qs.Tensor, ids: qs.Tensor) !void {
                _ = try pd.encodeLmhS16(cx.dev, &cx.pipelines, enc, s, a, b, ids);
            }
        }.f, .{ &ctx, sp, ov, oi, good_id });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(217, 1024);
        try fc.putUint32(218, 512);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S16_BUNDLE, &fc, "if (fv > bv || (fv == bv && iv < bi))", "if (fv < bv || (fv == bv && iv < bi))");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS16Spec, a: qs.Tensor, b: qs.Tensor, ids: qs.Tensor) !void {
                _ = try pd.encodeLmhS16WithPso(enc, pso, s, a, b, ids);
            }
        }.f, .{ mpso, sp, ov, oi, mut_id });
        try std.testing.expect(bytesDiffer(good_id, mut_id));
    }

    // Mutant 7: STEP 17 (`Q2Top32RerankBlkCore` ext) flip `best - lse` -> `best + lse`
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 1, 256 }, .float16);
        const wq = try allocZero(&arena, &.{ 128, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 128 }, .float32);
        const ov = try allocZero(&arena, &.{ 1, 8, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ 1, 8, 4 }, .int32);
        const om = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const os = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const good_id = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        const good_lp = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        const mut_id = try allocSentinel(&arena, &.{ 1, 4 }, .int32, 0xA5);
        const mut_lp = try allocSentinel(&arena, &.{ 1, 4 }, .float32, 0xA5);
        fillF16Rand(xr, 560, 1.0);
        fillI8Rand(wq, 561);
        fillPosF32Rand(ws, 562, 0.05);
        fillF32Rand(ov, 563, 4.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 3);
        fillF32Rand(om, 564, 3.0);
        fillPosF32Rand(os, 565, 4.0);
        const sp: pd.LmhS17Spec = .{ .vocab = 128, .top_k_p1 = 4, .top_k = 4, .need_lse = true, .return_topk = true };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, e: qs.Tensor, om_: qs.Tensor, os_: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s, a, b, c, d, e, om_, os_, ids, lps);
            }
        }.f, .{ &ctx, sp, xr, wq, ws, ov, oi, om, os, good_id, good_lp });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 128);
        try fc.putUint32(206, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(217, 128);
        try fc.putUint32(218, 8);
        try fc.putUint32(221, 0);
        try fc.putUint32(222, 4);
        try fc.putUint32(223, 4);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S17_BUNDLES[2], &fc, "b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best - lse) : -INFINITY;", "b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best + lse) : -INFINITY;");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS17Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, e: qs.Tensor, om_: qs.Tensor, os_: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS17WithPso(enc, pso, s, a, b, c, d, e, om_, os_, ids, lps);
            }
        }.f, .{ mpso, sp, xr, wq, ws, ov, oi, om, os, mut_id, mut_lp });
        try std.testing.expect(bytesDiffer(good_lp, mut_lp));
    }
}

// =============================================================================
// Test 5: Standard `-Dmicrobench` Speed Gate (15 caller-backed Qwen4 LM-head shapes)
// =============================================================================
test "gpu-f5b-abba: 5. Speed gate vs v1 (-Dmicrobench, 15 real Qwen4 LM-head rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};
    const V: u32 = 248320;
    const K: u32 = 2048;

    // Row 1: STEP 6 HINT8 block argmax (`M=1, K=2048, V=248320, fast_mode=2`, Qwen4 LM head)
    {
        try arena.reset();
        const ntgs = ceilDiv(V, 32);
        const xr = try allocZero(&arena, &.{ 1, K }, .float16);
        const wq = try allocZero(&arena, &.{ V, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, V }, .float32);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const oi = try allocZero(&arena, &.{ 1, ntgs }, .int32);
        fillF16Rand(xr, 9000, 1.0);
        fillI8Rand(wq, 9001);
        fillPosF32Rand(ws, 9002, 0.03);
        const ins = [_]qs.Tensor{ xr, wq, ws, mk };
        const outs = [_]qs.Tensor{ ov, oi };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "01_s6_h8_argmax_m1_k2048_v248320_f2", &.{ "x_rot", "wq", "ws", "mask" }, &.{ "out_v", "out_i" }, "#define HINT8_STEP 6\n#define IS_ROW_MODE 0\n#define BMAX_NSG 8\n#define BMAX_RPT 2\n#define BMAX_PAIR 0\n", v1_hint8_decode, &ins, &outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS6Spec = .{ .vocab = V, .settings = .{ .argmax_m1_fast = 2 } };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS6Spec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp, .xr = xr, .wq = wq, .ws = ws, .mk = mk, .ov = ov, .oi = oi };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "01_s6_h8_argmax_m1_k2048_v248320_f2", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS6(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.wq, a.ws, a.mk, a.ov, a.oi);
            }
        }.f, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, cfg);
    }

    // Row 2: STEP 7 shard reduce (`M=1, num_tgs=7760, shards=16`)
    {
        try arena.reset();
        const ntgs: u32 = 7760;
        const shards: u32 = 16;
        const ov = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const oi = try allocZero(&arena, &.{ 1, ntgs }, .int32);
        const pm = try allocZero(&arena, &.{ 1, shards, 4 }, .float32);
        fillF32Rand(ov, 9010, 5.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 32);
        const ins = [_]qs.Tensor{ ov, oi };
        const outs = [_]qs.Tensor{pm};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SHARDS", .value = .{ .int = @intCast(shards) } },
        };
        var c1 = try compileV1(alloc, &ctx, "02_s7_h8_reduce_m1_tgs7760_sh16", &.{ "out_v", "out_i" }, &.{"pmass"}, "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins, &outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS7Spec = .{ .vocab = V, .shards = shards };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS7Spec, ov: qs.Tensor, oi: qs.Tensor, pm: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ shards * 256, 1, 1 }, .sp = sp, .ov = ov, .oi = oi, .pm = pm };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "02_s7_h8_reduce_m1_tgs7760_sh16", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS7(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.ov, a.oi, a.pm);
            }
        }.f, &.{harness.parityBuffer("pm", pm)}, cfg);
    }

    // Row 3: STEP 9 HINT8 -> Q4-G64 quant (`N=65536, K=2048`)
    {
        try arena.reset();
        const N: u32 = 65536;
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const q4 = try allocZero(&arena, &.{ N, K / 2 }, .uint8);
        const s4 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        fillI8Rand(wq, 9020);
        fillPosF32Rand(ws, 9021, 0.03);
        const ins = [_]qs.Tensor{ wq, ws };
        const outs = [_]qs.Tensor{ q4, s4 };
        var c1 = try compileV1(alloc, &ctx, "03_s9_h8_to_q4_n65536_k2048", &.{ "wq", "ws" }, &.{ "wq_q4", "ws_q4" }, "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins, &outs, &.{});
        defer c1.deinit(alloc);
        const gx = ceilDiv(N * (K / 64), 256) * 256;
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, wq: qs.Tensor, ws: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ gx, 1, 1 }, .wq = wq, .ws = ws, .q4 = q4, .s4 = s4 };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "03_s9_h8_to_q4_n65536_k2048", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS9(a.ctx.dev, &a.ctx.pipelines, enc, a.wq, a.ws, a.q4, a.s4);
            }
        }.f, &.{ harness.parityBuffer("q4", q4), harness.parityBuffer("s4", s4) }, cfg);
    }

    // Row 4: STEP 10 Q4-G64 block argmax (`M=1, K=2048, V=248320`)
    {
        try arena.reset();
        const ntgs = ceilDiv(V, 32);
        const xr = try allocZero(&arena, &.{ 1, K }, .float16);
        const q4 = try allocZero(&arena, &.{ V, K / 2 }, .uint8);
        const s4 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const oi = try allocZero(&arena, &.{ 1, ntgs }, .int32);
        fillF16Rand(xr, 9030, 1.0);
        fillU8Rand(q4, 9031);
        fillPosF16Rand(s4, 9032, 0.03);
        const ins = [_]qs.Tensor{ xr, q4, s4, mk };
        const outs = [_]qs.Tensor{ ov, oi };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c1 = try compileV1(alloc, &ctx, "04_s10_q4_argmax_m1_k2048_v248320", &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i" }, "#define HINT8_STEP 10\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins, &outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS10Spec = .{ .vocab = V };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS10Spec, xr: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp, .xr = xr, .q4 = q4, .s4 = s4, .mk = mk, .ov = ov, .oi = oi };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "04_s10_q4_argmax_m1_k2048_v248320", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS10(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.q4, a.s4, a.mk, a.ov, a.oi);
            }
        }.f, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, cfg);
    }

    // Rows 5-6: STEP 12 Q4-G64 top-8 Pass 1 & STEP 13 Pass 2 (`M=1, K=2048, V=248320, top_k=8`)
    {
        try arena.reset();
        const ntgs = ceilDiv(V, 32);
        const tk: u32 = 8;
        const xr = try allocZero(&arena, &.{ 1, K }, .float16);
        const q4 = try allocZero(&arena, &.{ V, K / 2 }, .uint8);
        const s4 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ 1, ntgs, tk }, .float32);
        const oi = try allocZero(&arena, &.{ 1, ntgs, tk }, .int32);
        const om = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const os = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const ids = try allocZero(&arena, &.{ 1, tk }, .int32);
        const lps = try allocZero(&arena, &.{ 1, tk }, .float32);
        fillF16Rand(xr, 9040, 1.0);
        fillU8Rand(q4, 9041);
        fillPosF16Rand(s4, 9042, 0.03);
        const ins12 = [_]qs.Tensor{ xr, q4, s4, mk };
        const outs12 = [_]qs.Tensor{ ov, oi, om, os };
        const targs12 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(tk) } },
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c12 = try compileV1(alloc, &ctx, "05_s12_q4_topk_p1_m1_k2048_v248320_tk8", &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, "#define HINT8_STEP 12\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins12, &outs12, &targs12);
        defer c12.deinit(alloc);
        const sp12: pd.LmhS12Spec = .{ .vocab = V, .top_k = tk };
        const Ctx12 = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS12Spec, xr: qs.Tensor, q4: qs.Tensor, s4: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor };
        const rctx12 = Ctx12{ .ctx = &ctx, .c1 = c12, .ins = &ins12, .outs = &outs12, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp12, .xr = xr, .q4 = q4, .s4 = s4, .mk = mk, .ov = ov, .oi = oi, .om = om, .os = os };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "05_s12_q4_topk_p1_m1_k2048_v248320_tk8", rctx12, struct {
            fn f(a: Ctx12, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx12, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS12(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.q4, a.s4, a.mk, a.ov, a.oi, a.om, a.os);
            }
        }.f, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi), harness.parityBuffer("om", om), harness.parityBuffer("os", os) }, cfg);

        const ins13 = [_]qs.Tensor{ ov, oi, om, os };
        const outs13 = [_]qs.Tensor{ ids, lps };
        const targs13 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "TOPK", .value = .{ .int = @intCast(tk) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
        };
        var c13 = try compileV1(alloc, &ctx, "06_s13_q4_topk_p2_m1_tgs7760_tk8", &.{ "out_v", "out_i", "out_max", "out_sum" }, &.{ "top_ids", "top_lps" }, "#define HINT8_STEP 13\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins13, &outs13, &targs13);
        defer c13.deinit(alloc);
        const sp13: pd.LmhS13Spec = .{ .vocab = V, .top_k = tk };
        const Ctx13 = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.LmhS13Spec, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor };
        const rctx13 = Ctx13{ .ctx = &ctx, .c1 = c13, .ins = &ins13, .outs = &outs13, .sp = sp13, .ov = ov, .oi = oi, .om = om, .os = os, .ids = ids, .lps = lps };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "06_s13_q4_topk_p2_m1_tgs7760_tk8", rctx13, struct {
            fn f(a: Ctx13, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, .{ 256, 1, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx13, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS13(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.ov, a.oi, a.om, a.os, a.ids, a.lps);
            }
        }.f, &.{ harness.parityBuffer("ids", ids), harness.parityBuffer("lps", lps) }, cfg);
    }

    // Rows 7-9: STEP 15 SIMT GEMV (`M=1` nolse, `M=4` lse) + WideGemv (`M=32` nolse)
    for ([_]struct { label: []const u8, m: u32, need_lse: bool, wide_reg_w: bool, seed: u64 }{
        .{ .label = "07_s15_q2_gemv_m1_k2048_v248320_tk4_nolse", .m = 1, .need_lse = false, .wide_reg_w = false, .seed = 9050 },
        .{ .label = "08_s15_q2_gemv_m4_k2048_v248320_tk4_lse", .m = 4, .need_lse = true, .wide_reg_w = false, .seed = 9060 },
        .{ .label = "09_s15_q2_wide_m32_k2048_v248320_tk4_nolse", .m = 32, .need_lse = false, .wide_reg_w = true, .seed = 9070 },
    }) |row| {
        try arena.reset();
        const ntgs = ceilDiv(V, 128);
        const tk_p1: u32 = 4;
        const xr = try allocZero(&arena, &.{ row.m, K }, .float16);
        const q2 = try allocZero(&arena, &.{ V, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const om: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        fillF16Rand(xr, row.seed, 1.0);
        fillU8Rand(q2, row.seed + 1);
        fillPosF16Rand(s2, row.seed + 2, 0.03);
        fillF16Rand(b2, row.seed + 3, 0.03);

        const hdr = if (row.wide_reg_w)
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 1\n#define WIDE_REG_W 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n#define STAGE_X 0\n#define SUM64_TG 1\n", .{@intFromBool(row.need_lse)})
        else
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n#define STAGE_X 0\n#define SUM64_TG 1\n", .{@intFromBool(row.need_lse)});
        defer alloc.free(hdr);

        const ins = [_]qs.Tensor{ xr, q2, s2, b2, mk };
        const outs2 = [_]qs.Tensor{ ov, oi };
        const outs4 = [_]qs.Tensor{ ov, oi, om orelse ov, os orelse ov };
        const onames2 = [_][]const u8{ "out_v", "out_i" };
        const onames4 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            if (row.wide_reg_w) .{ .name = "WIDE_CAP", .value = .{ .int = 80 } } else .{ .name = "BM", .value = .{ .int = @intCast(row.m) } },
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        const v1_outs: []const qs.Tensor = if (row.need_lse) &outs4 else &outs2;
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (row.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = tk_p1, .need_lse = row.need_lse, .settings = .{ .nax_available = false } };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = v1_outs, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp, .xr = xr, .q2 = q2, .s2 = s2, .b2 = b2, .mk = mk, .ov = ov, .oi = oi, .om = om, .os = os };
        const pbufs2 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) };
        const pbufs4 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi), harness.parityBuffer("om", om orelse ov), harness.parityBuffer("os", os orelse ov) };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.q2, a.s2, a.b2, a.mk, a.ov, a.oi, a.om, a.os);
            }
        }.f, if (row.need_lse) &pbufs4 else &pbufs2, cfg);
    }

    // Rows 10-12: STEP 15 NAX (`smallm BN=64 M=8` lse, `BN=128 M=64` nolse, `M128_BN64 M=128` nolse)
    for ([_]struct { label: []const u8, m: u32, bn: u32, need_lse: bool, macro: []const u8, settings: rules.LmhSettings, seed: u64 }{
        .{ .label = "10_s15_q2_nax64_m8_k2048_v248320_tk4_lse", .m = 8, .bn = 64, .need_lse = true, .macro = "Q2_WIDE_NAX_SMALLM", .settings = .{ .q2_wide_nax_smallm = 1 }, .seed = 9080 },
        .{ .label = "11_s15_q2_nax128_m64_k2048_v248320_tk4_nolse", .m = 64, .bn = 128, .need_lse = false, .macro = "Q2_WIDE_NAX", .settings = .{ .q2_wide_nax = true }, .seed = 9090 },
        .{ .label = "12_s15_q2_nax_m128_bn64_m128_k2048_v248320_tk4_nolse", .m = 128, .bn = 64, .need_lse = false, .macro = "Q2_WIDE_NAX_M128_BN64", .settings = .{ .q2_wide_nax_m128_bn64 = true }, .seed = 9095 },
    }) |row| {
        try arena.reset();
        const ntgs = ceilDiv(V, row.bn);
        const tk_p1: u32 = 4;
        const xr = try allocZero(&arena, &.{ row.m, K }, .float16);
        const q2 = try allocZero(&arena, &.{ V, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ V, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const om: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        fillF16Rand(xr, row.seed, 1.0);
        fillU8Rand(q2, row.seed + 1);
        fillPosF16Rand(s2, row.seed + 2, 0.03);
        fillF16Rand(b2, row.seed + 3, 0.03);

        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define {s} 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n", .{ v1_mpp, row.macro, @intFromBool(row.need_lse) });
        defer alloc.free(hdr);

        const ins = [_]qs.Tensor{ xr, q2, s2, b2, mk };
        const outs2 = [_]qs.Tensor{ ov, oi };
        const outs4 = [_]qs.Tensor{ ov, oi, om orelse ov, os orelse ov };
        const onames2 = [_][]const u8{ "out_v", "out_i" };
        const onames4 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        const v1_outs: []const qs.Tensor = if (row.need_lse) &outs4 else &outs2;
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (row.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = tk_p1, .need_lse = row.need_lse, .settings = row.settings };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = v1_outs, .grid = .{ ntgs * 128, 1, 1 }, .sp = sp, .xr = xr, .q2 = q2, .s2 = s2, .b2 = b2, .mk = mk, .ov = ov, .oi = oi, .om = om, .os = os };
        const pbufs2 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) };
        const pbufs4 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi), harness.parityBuffer("om", om orelse ov), harness.parityBuffer("os", os orelse ov) };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.q2, a.s2, a.b2, a.mk, a.ov, a.oi, a.om, a.os);
            }
        }.f, if (row.need_lse) &pbufs4 else &pbufs2, cfg);
    }

    // Row 13: STEP 16 fast merge (`M=1, num_tgs=1940`)
    {
        try arena.reset();
        const ntgs = ceilDiv(V, 128);
        const ov = try allocZero(&arena, &.{ 1, ntgs }, .float32);
        const oi = try allocZero(&arena, &.{ 1, ntgs }, .int32);
        const ids = try allocZero(&arena, &.{1}, .int32);
        fillF32Rand(ov, 9100, 5.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 128);
        const ins = [_]qs.Tensor{ ov, oi };
        const outs = [_]qs.Tensor{ids};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
        };
        var c1 = try compileV1(alloc, &ctx, "13_s16_q2_fast_merge_m1_tgs1940", &.{ "out_v", "out_i" }, &.{"top_ids"}, "#define HINT8_STEP 16\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &ins, &outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS16Spec = .{ .vocab = V };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.LmhS16Spec, ov: qs.Tensor, oi: qs.Tensor, ids: qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = &ins, .outs = &outs, .sp = sp, .ov = ov, .oi = oi, .ids = ids };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "13_s16_q2_fast_merge_m1_tgs1940", rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, .{ 256, 1, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS16(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.ov, a.oi, a.ids);
            }
        }.f, &.{harness.parityBuffer("ids", ids)}, cfg);
    }

    // Rows 14-15: STEP 17 f16 rerank (`M=1 greedy` and `M=4 top-8 LSE`, `V=248320, K=2048`)
    for ([_]struct { label: []const u8, m: u32, tk: u32, need_lse: bool, ret_tk: bool, seed: u64 }{
        .{ .label = "14_s17_q2_rerank_m1_k2048_v248320_greedy", .m = 1, .tk = 1, .need_lse = false, .ret_tk = false, .seed = 9110 },
        .{ .label = "15_s17_q2_rerank_m4_k2048_v248320_tk8_lse", .m = 4, .tk = 8, .need_lse = true, .ret_tk = true, .seed = 9120 },
    }) |row| {
        try arena.reset();
        const ntgs = ceilDiv(V, 128);
        const tk_p1: u32 = 4;
        const eff_tk = row.need_lse or row.ret_tk;
        const xr = try allocZero(&arena, &.{ row.m, K }, .float16);
        const wq = try allocZero(&arena, &.{ V, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, V }, .float32);
        const ov = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(&arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const om: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (row.need_lse) try allocZero(&arena, &.{ row.m, ntgs }, .float32) else null;
        const id_sh1 = [_]usize{row.m};
        const id_sh2 = [_]usize{ row.m, row.tk };
        const ids = try allocZero(&arena, if (eff_tk) &id_sh2 else &id_sh1, .int32);
        const lps: ?qs.Tensor = if (eff_tk) try allocZero(&arena, &id_sh2, .float32) else null;
        fillF16Rand(xr, row.seed, 1.0);
        fillI8Rand(wq, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);
        fillF32Rand(ov, row.seed + 3, 5.0);
        {
            var prng = std.Random.DefaultPrng.init(row.seed + 4);
            const r = prng.random();
            for (oi.hostSlice(i32).?) |*v| v.* = @intCast(r.intRangeLessThan(u32, 0, V));
        }
        if (row.need_lse) {
            fillF32Rand(om.?, row.seed + 5, 4.0);
            fillPosF32Rand(os.?, row.seed + 6, 3.0);
        }

        const hdr = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE {d}\n#define RETURN_TOPK {d}\n#define RERANK_K 32\n", .{ @intFromBool(row.need_lse), @intFromBool(row.ret_tk) });
        defer alloc.free(hdr);
        const ins5 = [_]qs.Tensor{ xr, wq, ws, ov, oi };
        const ins7 = [_]qs.Tensor{ xr, wq, ws, ov, oi, om orelse ov, os orelse ov };
        const inames5 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
        const inames7 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
        const outs1 = [_]qs.Tensor{ids};
        const outs2 = [_]qs.Tensor{ ids, lps orelse ids };
        const onames1 = [_][]const u8{"top_ids"};
        const onames2 = [_][]const u8{ "top_ids", "top_lps" };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(row.tk) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        const v1_ins: []const qs.Tensor = if (row.need_lse) &ins7 else &ins5;
        const v1_outs: []const qs.Tensor = if (eff_tk) &outs2 else &outs1;
        var c1 = try compileV1(alloc, &ctx, row.label, if (row.need_lse) &inames7 else &inames5, if (eff_tk) &onames2 else &onames1, hdr, v1_hint8_decode, v1_ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS17Spec = .{ .vocab = V, .top_k_p1 = tk_p1, .top_k = row.tk, .need_lse = row.need_lse, .return_topk = row.ret_tk };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS17Spec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, ids: qs.Tensor, lps: ?qs.Tensor };
        const rctx = Ctx{ .ctx = &ctx, .c1 = c1, .ins = v1_ins, .outs = v1_outs, .grid = .{ 256, row.m, 1 }, .sp = sp, .xr = xr, .wq = wq, .ws = ws, .ov = ov, .oi = oi, .om = om, .os = os, .ids = ids, .lps = lps };
        const pbufs1 = [_]harness.ParityBuffer{harness.parityBuffer("ids", ids)};
        const pbufs2 = [_]harness.ParityBuffer{ harness.parityBuffer("ids", ids), harness.parityBuffer("lps", lps orelse ids) };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS17(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.wq, a.ws, a.ov, a.oi, a.om, a.os, a.ids, a.lps);
            }
        }.f, if (eff_tk) &pbufs2 else &pbufs1, cfg);
    }

    try gate.finish(15, "gpu-f5b-lmhead");
    try harness.doneSpeedGate();
}
