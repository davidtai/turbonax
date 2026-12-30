// SPDX-License-Identifier: Apache-2.0
//! Package E F5b (`nax_int8` DeepSeek Q2-G64 LM Head, 10 graphs) GPU 0-ULP Parity,
//! Mutant & `-Dmicrobench` Speed Gate.
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 `src/w8a8/hint8_decode.metal` across all
//! 10 DeepSeek-reachable F5b graphs (STEP 15 SIMT `bm1..bm8_nolse` + `wide_nolse`, and STEP 17
//! `f16_greedy_k32`), using dual non-zero sentinels, exact v1 launch grids/macros, non-aligned
//! vocab tails, `has_mask`/`softcap`, DeepSeek V4.1 `K=5120` (`sum64_tg=0, out_dt=f32`), STEP 17
//! `K_LOC=8` eviction, `FnConstants` fail-closed checks, `#131` non-finite propagation, and 4
//! compiled GPU mutants across `bm1`, `bm3`, `wide`, and `s17_greedy_k32`, plus `-Dmicrobench`
//! speed gate rows at DeepSeek V4.1 (`V=129280, K=5120`) LM-head shapes.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const nax_int8 = @import("turbonax_nax_int8");
const pd = nax_int8.f5b_dispatch;
const rules = nax_int8.f5a_rules;

const v1_hint8_decode = @embedFile("ref/v1/w8a8/hint8_decode.metal");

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
    const pso = try harness.compileRuntimeMsl(ctx, g.source, g.fn_name_z, .mlx_safe);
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
    return harness.compileRuntimeMslWithCache(dev, mut_cache, buf.items, bundle.fn_name_z, bundle.math_mode, fc);
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// =============================================================================
// Test 1: STEP 15 DeepSeek SIMT GEMV (all 9 nolse graphs: bm1..bm8 + wide, 0-ULP)
// =============================================================================
test "gpu-f5b-parity: 1. STEP 15 Q2-G64 Pass1 SIMT GEMV (all 9 DeepSeek nolse graphs incl. K=5120 f32, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const GemvCase = struct {
        label: []const u8,
        m: u32,
        k: u32,
        tk_p1: u32,
        has_mask: bool,
        out_dt: pd.OutLogitDType = .bfloat16,
        softcap: f32 = 0.0,
        seed: u64,
    };
    for ([_]GemvCase{
        .{ .label = "s15_bm1_nolse_tk1", .m = 1, .k = 512, .tk_p1 = 1, .has_mask = false, .seed = 340 },
        .{ .label = "s15_bm1_ds41_k5120_f32", .m = 1, .k = 5120, .tk_p1 = 4, .has_mask = true, .out_dt = .float32, .seed = 355 },
        .{ .label = "s15_bm2_nolse_m2_k512", .m = 2, .k = 512, .tk_p1 = 4, .has_mask = false, .seed = 356 },
        .{ .label = "s15_bm3_nolse_m3_k2048", .m = 3, .k = 2048, .tk_p1 = 4, .has_mask = false, .seed = 358 },
        .{ .label = "s15_bm4_nolse_m4_cap", .m = 4, .k = 512, .tk_p1 = 4, .has_mask = true, .softcap = 30.0, .seed = 359 },
        .{ .label = "s15_bm5_nolse_m5_tk1", .m = 5, .k = 512, .tk_p1 = 1, .has_mask = false, .seed = 360 },
        .{ .label = "s15_bm6_ds41_m6_k5120_f32", .m = 6, .k = 5120, .tk_p1 = 4, .has_mask = true, .out_dt = .float32, .seed = 362 },
        .{ .label = "s15_bm7_ds41_m7_k5120_f32", .m = 7, .k = 5120, .tk_p1 = 4, .has_mask = false, .out_dt = .float32, .seed = 364 },
        .{ .label = "s15_bm8_ds41_m8_k5120_f32", .m = 8, .k = 5120, .tk_p1 = 4, .has_mask = false, .out_dt = .float32, .seed = 365 },
        .{ .label = "s15_wide_ds41_m20_k5120_f32", .m = 20, .k = 5120, .tk_p1 = 4, .has_mask = false, .out_dt = .float32, .seed = 370 },
    }) |c| {
        try arena.reset();
        const N: u32 = 384;
        const V: u32 = 371;
        const plan = rules.resolveQ2Pass1Plan(c.m, c.k, V, c.tk_p1, .{ .nax_available = false }).?;
        const ntgs = plan.num_tgs;
        const topk1 = (c.tk_p1 == 1);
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

        fillF16Rand(x_rot, c.seed, 1.0);
        fillU8Rand(wq2, c.seed + 1);
        fillPosF16Rand(ws2, c.seed + 2, 0.05);
        fillF16Rand(wb2, c.seed + 3, 0.05);
        if (c.has_mask) fillMaskSparse(mask, c.seed + 4);

        const hdr = if (is_wide)
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 1\n#define WIDE_REG_W 0\n#define NEED_LSE 0\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{ @intFromBool(topk1), @intFromBool(plan.sum64_tg) })
        else
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{ @intFromBool(topk1), @intFromBool(plan.sum64_tg) });
        defer alloc.free(hdr);

        const sc = softcapBits(c.softcap);
        const v1_ins = [_]qs.Tensor{ x_rot, wq2, ws2, wb2, mask };
        const v1_outs = [_]qs.Tensor{ v1_ov, v1_oi };
        const onames = [_][]const u8{ "out_v", "out_i" };

        var targs_buf: [9]qmlx.custom_kernel.TemplateBinding = undefined;
        var tn: usize = 0;
        if (!is_wide) {
            targs_buf[tn] = .{ .name = "BM", .value = .{ .int = @intCast(c.m) } };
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
        targs_buf[tn] = .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } };
        tn += 1;
        targs_buf[tn] = .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } };
        tn += 1;
        targs_buf[tn] = .{ .name = "XT", .value = .{ .dtype = .float16 } };
        tn += 1;
        targs_buf[tn] = .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } };
        tn += 1;

        var c1 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &onames, hdr, v1_hint8_decode, &v1_ins, &v1_outs, targs_buf[0..tn]);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ntgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS15Spec = .{
            .vocab = V,
            .top_k_p1 = c.tk_p1,
            .has_mask = c.has_mask,
            .out_dt = c.out_dt,
            .softcap = c.softcap,
        };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, xr, q2, s2, b2, mk, ov, oi);
            }
        }.f, .{ &ctx, sp, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
    }
}

// =============================================================================
// Test 2: STEP 17 DeepSeek Greedy K32 Rerank (blk/row, K_LOC=8, K=5120 f32, softcap, 0-ULP)
// =============================================================================
test "gpu-f5b-parity: 2. STEP 17 Q2-G64 Pass2 Greedy K32 Rerank (K_LOC=8 & DeepSeek K=5120 f32, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const RkCase = struct {
        label: []const u8,
        m: u32,
        k: u32,
        is_row: bool,
        out_dt: pd.OutLogitDType = .bfloat16,
        softcap: f32 = 0.0,
        seed: u64,
    };
    for ([_]RkCase{
        .{ .label = "s17_greedy_k32_blk", .m = 2, .k = 512, .is_row = false, .seed = 410 },
        .{ .label = "s17_greedy_k32_row_cap", .m = 2, .k = 512, .is_row = true, .softcap = 30.0, .seed = 420 },
        .{ .label = "s17_greedy_ds41_k5120_f32", .m = 6, .k = 5120, .is_row = false, .out_dt = .float32, .seed = 425 },
    }) |c| {
        try arena.reset();
        const N: u32 = 1024;
        const V: u32 = 1003;
        const ntgs: u32 = 600; // 600 * 4 = 2400 candidates across 256 threads => 9..10 per thread (> K_LOC=8!)
        const tk_p1: u32 = 4;

        const x_rot = try allocZero(&arena, &.{ c.m, c.k }, .float16);
        const wq = try allocZero(&arena, &.{ N, c.k }, .int8);
        const ws = if (c.is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ c.k / 256, N }, .float32);
        const out_v = try allocZero(&arena, &.{ c.m, ntgs, tk_p1 }, .float32);
        const out_i = try allocZero(&arena, &.{ c.m, ntgs, tk_p1 }, .int32);

        fillF16Rand(x_rot, c.seed, 1.0);
        fillI8Rand(wq, c.seed + 1);
        fillPosF32Rand(ws, c.seed + 2, 0.05);
        fillF32Rand(out_v, c.seed + 3, 5.0);
        {
            var prng = std.Random.DefaultPrng.init(c.seed + 4);
            const r = prng.random();
            for (out_i.hostSlice(i32).?) |*v| v.* = @intCast(r.intRangeLessThan(u32, 0, V));
        }

        const v1_ids = try allocSentinel(&arena, &.{c.m}, .int32, 0xA5);
        const v2_ids = try allocSentinel(&arena, &.{c.m}, .int32, 0x5A);

        const hdr = try std.fmt.allocPrint(
            alloc,
            "#define HINT8_STEP 17\n#define IS_ROW_MODE {d}\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 32\n",
            .{@intFromBool(c.is_row)},
        );
        defer alloc.free(hdr);

        const sc = softcapBits(c.softcap);
        const ins5 = [_]qs.Tensor{ x_rot, wq, ws, out_v, out_i };
        const inames5 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
        const outs1 = [_]qs.Tensor{v1_ids};
        const onames1 = [_][]const u8{"top_ids"};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "TOPK", .value = .{ .int = 1 } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } },
        };
        var c17 = try compileV1(alloc, &ctx, c.label, &inames5, &onames1, hdr, v1_hint8_decode, &ins5, &outs1, &targs);
        defer c17.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c17, &ins5, &outs1, [3]u32{ 256, c.m, 1 }, [3]u32{ 256, 1, 1 } });

        const sp17: pd.LmhS17Spec = .{
            .vocab = V,
            .top_k_p1 = tk_p1,
            .out_dt = c.out_dt,
            .softcap = c.softcap,
        };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, ids: qs.Tensor) !void {
                _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s, xr, wq_, ws_, ov, oi, ids);
            }
        }.f, .{ &ctx, sp17, x_rot, wq, ws, out_v, out_i, v2_ids });
        try expectBytesExact(c.label, v1_ids, v2_ids);
    }
}

// =============================================================================
// Test 3: Compiled GPU Mutants (4/4 killed across SIMT bm1/bm3/wide & S17 greedy_k32) + FnConstants
// =============================================================================
test "gpu-f5b-parity: 3. Compiled GPU mutants (4/4 killed) + fail-closed FnConstants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();
    var mut_cache = qs.PipelineCache.init(alloc);
    defer mut_cache.deinit();

    // Fail-closed FnConstants mismatch check on STEP 17
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 1, 256 }, .float16);
        const wq = try allocZero(&arena, &.{ 128, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 128 }, .float32);
        const ov = try allocZero(&arena, &.{ 1, 8, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ 1, 8, 4 }, .int32);
        const ids = try allocZero(&arena, &.{1}, .int32);
        var bad_fc: qs.FnConstants = .none;
        try bad_fc.putUint32(205, 128);
        try bad_fc.putUint32(206, 256);
        try bad_fc.putUint32(209, 0);
        try bad_fc.putUint32(217, 128);
        try bad_fc.putUint32(218, 8);
        try bad_fc.putUint32(221, 0);
        try bad_fc.putUint32(223, 4);
        try bad_fc.putUint32(226, 1); // wrong has_softcap (spec has softcap=0.0)
        const bad_pso = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, pd.LMH_S17_BUNDLES[0], &bad_fc);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.FnConstParamMismatch,
            pd.encodeLmhS17WithPso(&enc, bad_pso, .{ .vocab = 128, .top_k_p1 = 4 }, xr, wq, ws, ov, oi, ids),
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Mutants 1..3: STEP 15 SIMT GEMV `bm1`, `bm3`, and `wide` (`M=10`) flip dot sign
    for ([_]struct { m: u32, bidx: usize, seed: u64 }{
        .{ .m = 1, .bidx = 0, .seed = 500 },
        .{ .m = 3, .bidx = 2, .seed = 520 },
        .{ .m = 10, .bidx = 8, .seed = 540 },
    }) |mc| {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ mc.m, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ mc.m, 2, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ mc.m, 2, 4 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ mc.m, 2, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ mc.m, 2, 4 }, .int32, 0xA5);
        fillF16Rand(xr, mc.seed, 1.0);
        fillU8Rand(q2, mc.seed + 1);
        fillPosF16Rand(s2, mc.seed + 2, 0.05);
        fillF16Rand(b2, mc.seed + 3, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 4 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, a, b, c, d, m, ov, oi);
            }
        }.f, .{ &ctx, sp, xr, q2, s2, b2, mk, good_v, good_i });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(216, 1);
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 2);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 4);
        try fc.putUint32(224, 0);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[mc.bidx], &fc, "acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));", "acc[ml] = fma(-d, qs_f, fma(sx, qb_f, acc[ml]));");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPso(enc, pso, s, a, b, c, d, m, ov, oi);
            }
        }.f, .{ mpso, sp, xr, q2, s2, b2, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 4: STEP 17 (`s17_rerank_f16_greedy_k32`) flip `acc = fma(d, ws_cur, acc)` -> `fma(-d, ws_cur, acc)`
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 2, 256 }, .float16);
        const wq = try allocZero(&arena, &.{ 128, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 128 }, .float32);
        const ov = try allocZero(&arena, &.{ 2, 8, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ 2, 8, 4 }, .int32);
        const good_id = try allocSentinel(&arena, &.{2}, .int32, 0xA5);
        const mut_id = try allocSentinel(&arena, &.{2}, .int32, 0xA5);
        fillF16Rand(xr, 560, 1.0);
        fillI8Rand(wq, 561);
        fillPosF32Rand(ws, 562, 0.05);
        fillF32Rand(ov, 563, 4.0);
        for (oi.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast((i * 3) % 128);
        const sp: pd.LmhS17Spec = .{ .vocab = 128, .top_k_p1 = 4 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, e: qs.Tensor, ids: qs.Tensor) !void {
                _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s, a, b, c, d, e, ids);
            }
        }.f, .{ &ctx, sp, xr, wq, ws, ov, oi, good_id });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, 128);
        try fc.putUint32(206, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(217, 128);
        try fc.putUint32(218, 8);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 4);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S17_BUNDLES[0],
            &fc,
            \\                        acc = fma(d, ws_cur, acc);
            \\                    }
            \\                }
            \\#pragma clang loop unroll(full)
        ,
            \\                        acc = fma(-d, ws_cur, acc);
            \\                    }
            \\                }
            \\#pragma clang loop unroll(full)
        );
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS17Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, e: qs.Tensor, ids: qs.Tensor) !void {
                _ = try pd.encodeLmhS17WithPso(enc, pso, s, a, b, c, d, e, ids);
            }
        }.f, .{ mpso, sp, xr, wq, ws, ov, oi, mut_id });
        try std.testing.expect(bytesDiffer(good_id, mut_id));
    }
}

// =============================================================================
// Test 4: `#131` Non-Finite Propagation (NaN & +Inf rows yield VOCAB / NAN, finite rows untouched)
// =============================================================================
test "gpu-f5b-parity: 4. #131 Non-finite propagation (NaN/+Inf -> VOCAB across Pass 1 SIMT & Pass 2 greedy_k32)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const K: u32 = 512;
    const N: u32 = 256;
    const V: u32 = 243;
    const f16_qnan: u16 = 0x7E00;
    const f16_pinf: u16 = 0x7C00;

    // 4a. Pass 1 SIMT (`bm1`, `bm3`, `bm8`, `wide`) non-finite row poisoning
    for ([_]u32{ 1, 3, 8, 17 }) |m_rows| {
        try arena.reset();
        const ntgs = ceilDiv(V, 128);
        const xr = try allocZero(&arena, &.{ m_rows, K }, .float16);
        const q2 = try allocZero(&arena, &.{ N, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocSentinel(&arena, &.{ m_rows, ntgs, 4 }, .float32, 0x5A);
        const oi = try allocSentinel(&arena, &.{ m_rows, ntgs, 4 }, .int32, 0x5A);

        fillF16Rand(xr, 710, 0.5);
        fillU8Rand(q2, 711);
        fillPosF16Rand(s2, 712, 0.05);
        fillF16Rand(b2, 713, 0.05);
        const xr_u16 = xr.hostSlice(u16).?;
        if (m_rows == 1) {
            xr_u16[0] = f16_qnan;
        } else {
            xr_u16[1 * K] = f16_qnan;
            if (m_rows >= 3) xr_u16[2 * K] = f16_pinf;
        }

        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = 4 };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, a: qs.Tensor, b: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, m_: qs.Tensor, v_: qs.Tensor, i_: qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, a, b, sc, bi, m_, v_, i_);
            }
        }.f, .{ &ctx, sp, xr, q2, s2, b2, mk, ov, oi });

        const ov_s = ov.hostSlice(f32).?;
        const oi_s = oi.hostSlice(i32).?;
        if (m_rows == 1) {
            try std.testing.expect(std.math.isNan(ov_s[0]));
            try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[0]);
        } else {
            const row_stride: usize = @as(usize, ntgs) * 4;
            try std.testing.expect(std.math.isFinite(ov_s[0]));
            try std.testing.expect(oi_s[0] >= 0 and oi_s[0] < @as(i32, @intCast(V)));
            try std.testing.expect(std.math.isNan(ov_s[row_stride]));
            try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[row_stride]);
            if (m_rows >= 3) {
                try std.testing.expect(std.math.isNan(ov_s[2 * row_stride]));
                try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[2 * row_stride]);
            }
        }
    }

    // 4b. End-to-end Pass 1 (`bm4_nolse`) -> Pass 2 (`s17_rerank_f16_greedy_k32`)
    {
        try arena.reset();
        const M: u32 = 4;
        const ntgs: u32 = ceilDiv(V, 128);
        const xr = try allocZero(&arena, &.{ M, K }, .float16);
        const q2 = try allocZero(&arena, &.{ N, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const ov = try allocZero(&arena, &.{ M, ntgs, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ M, ntgs, 4 }, .int32);
        const ids = try allocSentinel(&arena, &.{M}, .int32, 0x5A);

        fillF16Rand(xr, 730, 0.5);
        fillU8Rand(q2, 731);
        fillPosF16Rand(s2, 732, 0.05);
        fillF16Rand(b2, 733, 0.05);
        fillI8Rand(wq, 734);
        fillPosF32Rand(ws, 735, 0.05);
        // Row 0 & Row 3 finite; Row 1 NaN; Row 2 +Inf
        const xr_u16 = xr.hostSlice(u16).?;
        xr_u16[1 * K] = f16_qnan;
        xr_u16[2 * K] = f16_pinf;

        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s15: pd.LmhS15Spec, s17: pd.LmhS17Spec, xr_: qs.Tensor, q2_: qs.Tensor, s2_: qs.Tensor, b2_: qs.Tensor, mk_: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov_: qs.Tensor, oi_: qs.Tensor, ids_: qs.Tensor) !void {
                _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s15, xr_, q2_, s2_, b2_, mk_, ov_, oi_);
                enc.memoryBarrierBuffers();
                _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s17, xr_, wq_, ws_, ov_, oi_, ids_);
            }
        }.f, .{
            &ctx,
            pd.LmhS15Spec{ .vocab = V, .top_k_p1 = 4 },
            pd.LmhS17Spec{ .vocab = V, .top_k_p1 = 4 },
            xr, q2, s2, b2, mk, wq, ws, ov, oi, ids,
        });

        const ids_s = ids.hostSlice(i32).?;
        try std.testing.expect(ids_s[0] >= 0 and ids_s[0] < @as(i32, @intCast(V)));
        try std.testing.expectEqual(@as(i32, @intCast(V)), ids_s[1]);
        try std.testing.expectEqual(@as(i32, @intCast(V)), ids_s[2]);
        try std.testing.expect(ids_s[3] >= 0 and ids_s[3] < @as(i32, @intCast(V)));
    }
}

// =============================================================================
// Shared Speed-Gate Row Runners (DeepSeek V4.1 `V=129280, K=5120, f32` + `K=2048` SIMT)
// =============================================================================
const GemvSpeedRow = struct {
    label: []const u8,
    m: u32,
    k: u32,
    v: u32,
    out_dt: pd.OutLogitDType,
    seed: u64,
    noisy: bool,
};

const S17SpeedRow = struct {
    label: []const u8,
    m: u32,
    k: u32,
    v: u32,
    out_dt: pd.OutLogitDType,
    seed: u64,
};

fn runRowMode(
    alloc: std.mem.Allocator,
    gate: *harness.SpeedGate,
    ctx: *qs.Context,
    label: []const u8,
    rctx: anytype,
    comptime enc_v1: fn (@TypeOf(rctx), *qs.Encoder) anyerror!void,
    comptime enc_v2: fn (@TypeOf(rctx), *qs.Encoder) anyerror!void,
    pbufs: []const harness.ParityBuffer,
    cfg: harness.GateConfig,
    paired: bool,
) !void {
    if (!paired) {
        _ = try harness.runStandardSpeedRow(alloc, gate, ctx, label, rctx, enc_v1, enc_v2, pbufs, cfg);
    } else {
        const lbl_fwd = try std.fmt.allocPrint(alloc, "{s} fwd", .{label});
        defer alloc.free(lbl_fwd);
        const lbl_rev = try std.fmt.allocPrint(alloc, "{s} rev", .{label});
        defer alloc.free(lbl_rev);
        _ = try harness.runStandardSpeedRow(alloc, gate, ctx, lbl_fwd, rctx, enc_v1, enc_v2, pbufs, cfg);
        _ = try harness.runStandardSpeedRow(alloc, gate, ctx, lbl_rev, rctx, enc_v2, enc_v1, pbufs, cfg);
    }
}

fn runGemvSpeedRows(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, gate: *harness.SpeedGate, rows: []const GemvSpeedRow, paired: bool, ctrl_v1_vs_v1: bool) !void {
    const cfg: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{};
    const cfg_noisy: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{ .rounds = 25, .min_cb_ns = 4_000_000.0, .max_noise_retries = 6 };

    for (rows) |row| {
        try arena.reset();
        const ntgs = ceilDiv(row.v, 128);
        const tk_p1: u32 = 4;
        const sum64 = rules.resolveQ2Sum64Tg(row.k);
        const xr = try allocZero(arena, &.{ row.m, row.k }, .float16);
        const q2 = try allocZero(arena, &.{ row.v, row.k / 4 }, .uint8);
        const s2 = try allocZero(arena, &.{ row.v, row.k / 64 }, .float16);
        const b2 = try allocZero(arena, &.{ row.v, row.k / 64 }, .float16);
        const mk = try allocZero(arena, &.{1}, .uint8);
        const ov = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        fillF16Rand(xr, row.seed, 1.0);
        fillU8Rand(q2, row.seed + 1);
        fillPosF16Rand(s2, row.seed + 2, 0.03);
        fillF16Rand(b2, row.seed + 3, 0.03);

        const hdr = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define TOP_K_P1_IS_1 0\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{@intFromBool(sum64)});
        defer alloc.free(hdr);

        const ins = [_]qs.Tensor{ xr, q2, s2, b2, mk };
        const outs = [_]qs.Tensor{ ov, oi };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(row.m) } },
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(row.v) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(row.out_dt) } },
        };
        var c1 = try compileV1(alloc, ctx, row.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i" }, hdr, v1_hint8_decode, &ins, &outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS15Spec = .{ .vocab = row.v, .top_k_p1 = tk_p1, .out_dt = row.out_dt };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor };
        const rctx = Ctx{ .ctx = ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp, .xr = xr, .q2 = q2, .s2 = s2, .b2 = b2, .mk = mk, .ov = ov, .oi = oi };
        const encV1 = struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f;
        const encV2 = struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.q2, a.s2, a.b2, a.mk, a.ov, a.oi);
            }
        }.f;
        if (ctrl_v1_vs_v1) {
            try runRowMode(alloc, gate, ctx, row.label, rctx, encV1, encV1, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, if (row.noisy) cfg_noisy else cfg, paired);
        } else {
            try runRowMode(alloc, gate, ctx, row.label, rctx, encV1, encV2, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, if (row.noisy) cfg_noisy else cfg, paired);
        }
    }
}

fn runS17SpeedRows(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, gate: *harness.SpeedGate, rows: []const S17SpeedRow, paired: bool) !void {
    const cfg: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{};

    for (rows) |row| {
        try arena.reset();
        const ntgs = ceilDiv(row.v, 128);
        const tk_p1: u32 = 4;
        const xr = try allocZero(arena, &.{ row.m, row.k }, .float16);
        const wq = try allocZero(arena, &.{ row.v, row.k }, .int8);
        const ws = try allocZero(arena, &.{ row.k / 256, row.v }, .float32);
        const ov = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const ids = try allocZero(arena, &.{row.m}, .int32);
        fillF16Rand(xr, row.seed, 1.0);
        fillI8Rand(wq, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);
        fillF32Rand(ov, row.seed + 3, 5.0);
        {
            var prng = std.Random.DefaultPrng.init(row.seed + 4);
            const r = prng.random();
            for (oi.hostSlice(i32).?) |*v| v.* = @intCast(r.intRangeLessThan(u32, 0, row.v));
        }

        const hdr = "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 32\n";
        const ins5 = [_]qs.Tensor{ xr, wq, ws, ov, oi };
        const inames5 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
        const outs1 = [_]qs.Tensor{ids};
        const onames1 = [_][]const u8{"top_ids"};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(row.v) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "TOPK", .value = .{ .int = 1 } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(row.out_dt) } },
        };
        var c1 = try compileV1(alloc, ctx, row.label, &inames5, &onames1, hdr, v1_hint8_decode, &ins5, &outs1, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS17Spec = .{ .vocab = row.v, .top_k_p1 = tk_p1, .out_dt = row.out_dt };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS17Spec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, ids: qs.Tensor };
        const rctx = Ctx{ .ctx = ctx, .c1 = c1, .ins = &ins5, .outs = &outs1, .grid = .{ 256, row.m, 1 }, .sp = sp, .xr = xr, .wq = wq, .ws = ws, .ov = ov, .oi = oi, .ids = ids };
        try runRowMode(alloc, gate, ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS17(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.wq, a.ws, a.ov, a.oi, a.ids);
            }
        }.f, &.{harness.parityBuffer("ids", ids)}, cfg, paired);
    }
}

const CTRL_V1_VS_V1_ROW = [_]GemvSpeedRow{
    .{ .label = "00_ctrl_v1_vs_v1_gemv_bm8_ds41", .m = 8, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 8990, .noisy = true },
};

const ALL_GEMV_SPEED_ROWS = [_]GemvSpeedRow{
    .{ .label = "01_s15_gemv_bm1_nolse_m1_k5120_v129280_ds41", .m = 1, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9060, .noisy = false },
    .{ .label = "02_s15_gemv_bm3_nolse_m3_k5120_v129280_ds41", .m = 3, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9070, .noisy = false },
    .{ .label = "03_s15_gemv_bm6_nolse_m6_k5120_v129280_ds41", .m = 6, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9075, .noisy = true },
    .{ .label = "04_s15_gemv_bm8_nolse_m8_k5120_v129280_ds41", .m = 8, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9080, .noisy = true },
};

const ALL_S17_SPEED_ROWS = [_]S17SpeedRow{
    .{ .label = "05_s17_rerank_greedy_k32_m6_k5120_v129280_ds41", .m = 6, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9100 },
};

// =============================================================================
// Test 5: Standard `-Dmicrobench` Speed Gate (5 DeepSeek V4.1 LM-head rows)
// =============================================================================
test "gpu-f5b-abba: 5. Speed gate vs v1 (-Dmicrobench, 5 DeepSeek V4.1 LM-head rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &ALL_GEMV_SPEED_ROWS, false, false);
    try runS17SpeedRows(alloc, &ctx, &arena, &gate, &ALL_S17_SPEED_ROWS, false);

    try gate.finish(5, "gpu-f5b-lmhead");
    try harness.doneSpeedGate();
}

// =============================================================================
// Test 6: Paired Both-Order Speed Gate (`-Dfilter=gpu-f5b-paired:`, 1 control + 5 rows x fwd/rev = 12 rows)
// =============================================================================
test "gpu-f5b-paired: 6. Paired both-order speed gate (control v1-vs-v1 + 5 DeepSeek rows x fwd/rev = 12 rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &CTRL_V1_VS_V1_ROW, true, true);
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &ALL_GEMV_SPEED_ROWS, true, false);
    try runS17SpeedRows(alloc, &ctx, &arena, &gate, &ALL_S17_SPEED_ROWS, true);

    try gate.finish(12, "gpu-f5b-paired");
    try harness.doneSpeedGate();
}
