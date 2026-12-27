// SPDX-License-Identifier: Apache-2.0
//! Package E F5b (`nax_int8` Q2-G64 LM Head, 28 shipped caller-backed graphs) GPU 0-ULP Parity,
//! Mutant & `-Dmicrobench` Speed Gate.
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 `src/w8a8/hint8_decode.metal` across F5b
//! graphs (STEP 15 NAX `smallm_bn64` / `m128_bn64` / `bn128` x `{nolse, lse}`, STEP 15 SIMT `bm1..bm8` / `wide`
//! x `{nolse, lse}`, and STEP 17 `f16_{greedy_k16, greedy_k32, topk_nolse, topk_lse}`), using dual non-zero sentinels,
//! exact v1 launch grids/macros, non-aligned vocab tails, `has_mask`/`softcap`, DeepSeek V4.1 `K=5120`
//! (`sum64_tg=0, out_dt=f32`), STEP 17 `K_LOC=8` eviction, `FnConstants` fail-closed checks, and 4 compiled
//! GPU mutants across all 3 cores, plus 12 standard `-Dmicrobench` paired A/B/B/A speed rows at real
//! shipped Qwen4 (`V=248320, K=2048`) and DeepSeek V4.1 (`V=129280, K=5120`) LM-head shapes.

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
// Test 1: STEP 15 NAX (6 graphs: smallm_bn64, m128_bn64 M=65/97/128, bn128 x {nolse,lse})
// =============================================================================
test "gpu-f5b-parity: 1. STEP 15 Q2-G64 Pass1 NAX (6 graphs incl. M128_BN64 M=65..128, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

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
        .{ .label = "s15_nax64_nolse_tk1", .m = 8, .tk_p1 = 1, .need_lse = false, .has_mask = false, .settings = .{ .q2_wide_nax_smallm = true }, .v1_macro = "Q2_WIDE_NAX_SMALLM", .want_route = .nax_smallm_bn64, .seed = 300 },
        .{ .label = "s15_nax64_lse_mask", .m = 8, .tk_p1 = 4, .need_lse = true, .has_mask = true, .settings = .{ .q2_wide_nax_smallm = true }, .v1_macro = "Q2_WIDE_NAX_SMALLM", .want_route = .nax_smallm_bn64, .seed = 310 },
        .{ .label = "s15_nax_m128_bn64_m65_tk1", .m = 65, .tk_p1 = 1, .need_lse = false, .has_mask = false, .settings = .{ .q2_wide_nax_m128_bn64 = true }, .v1_macro = "Q2_WIDE_NAX_M128_BN64", .want_route = .nax_m128_bn64, .seed = 312 },
        .{ .label = "s15_nax_m128_bn64_m97_mask_cap", .m = 97, .tk_p1 = 4, .need_lse = false, .has_mask = true, .softcap = 30.0, .settings = .{ .q2_wide_nax_m128_bn64 = true }, .v1_macro = "Q2_WIDE_NAX_M128_BN64", .want_route = .nax_m128_bn64, .seed = 314 },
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

        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = c.tk_p1, .need_lse = c.need_lse, .has_mask = c.has_mask, .softcap = c.softcap };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, xr, q2, s2, b2, mk, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp, c.settings, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi, v2_om, v2_os });
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
        if (c.need_lse) {
            try expectBytesExact(c.label, v1_om.?, v2_om.?);
            try expectBytesExact(c.label, v1_os.?, v2_os.?);
        }
    }
}

// =============================================================================
// Test 2: STEP 15 SIMT GEMV (4 graphs: tm1/tm8 x {nolse,lse}, incl. DeepSeek K=5120 f32)
// =============================================================================
test "gpu-f5b-parity: 2. STEP 15 Q2-G64 Pass1 SIMT GEMV (4 graphs incl. DeepSeek K=5120 f32, 0-ULP)" {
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
        need_lse: bool,
        has_mask: bool,
        out_dt: pd.OutLogitDType = .bfloat16,
        want_route: rules.Q2Pass1Route,
        seed: u64,
    };
    for ([_]GemvCase{
        .{ .label = "s15_bm1_nolse_tk1", .m = 1, .k = 512, .tk_p1 = 1, .need_lse = false, .has_mask = false, .want_route = .simt_tm1, .seed = 340 },
        .{ .label = "s15_bm1_lse_tk32_k2304", .m = 1, .k = 2304, .tk_p1 = 32, .need_lse = true, .has_mask = true, .want_route = .simt_tm1, .seed = 350 },
        .{ .label = "s15_bm1_ds41_k5120_f32", .m = 1, .k = 5120, .tk_p1 = 4, .need_lse = false, .has_mask = true, .out_dt = .float32, .want_route = .simt_tm1, .seed = 355 },
        .{ .label = "s15_bm2_nolse_m2_k512", .m = 2, .k = 512, .tk_p1 = 4, .need_lse = false, .has_mask = false, .want_route = .simt_tm8, .seed = 356 },
        .{ .label = "s15_bm3_nolse_m3_k2048", .m = 3, .k = 2048, .tk_p1 = 4, .need_lse = false, .has_mask = false, .want_route = .simt_tm8, .seed = 358 },
        .{ .label = "s15_bm5_nolse_m5_tk1", .m = 5, .k = 512, .tk_p1 = 1, .need_lse = false, .has_mask = false, .want_route = .simt_tm8, .seed = 360 },
        .{ .label = "s15_bm8_ds41_m8_k5120_f32", .m = 8, .k = 5120, .tk_p1 = 4, .need_lse = false, .has_mask = false, .out_dt = .float32, .want_route = .simt_tm8, .seed = 365 },
        .{ .label = "s15_wide_ds41_m20_k5120_f32", .m = 20, .k = 5120, .tk_p1 = 4, .need_lse = false, .has_mask = false, .out_dt = .float32, .want_route = .simt_tm8, .seed = 370 },
        .{ .label = "s15_bm5_lse_m5_mask", .m = 5, .k = 512, .tk_p1 = 8, .need_lse = true, .has_mask = true, .want_route = .simt_tm8, .seed = 380 },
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
            try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 1\n#define WIDE_REG_W 0\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n#define STAGE_X 0\n#define SUM64_TG {d}\n", .{ @intFromBool(c.need_lse), @intFromBool(topk1), @intFromBool(plan.sum64_tg) })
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
        targs_buf[tn] = .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } };
        tn += 1;

        var c1 = try compileV1(alloc, &ctx, c.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (c.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &v1_ins, v1_outs, targs_buf[0..tn]);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, v1_outs, [3]u32{ ntgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS15Spec = .{
            .vocab = V,
            .top_k_p1 = c.tk_p1,
            .need_lse = c.need_lse,
            .has_mask = c.has_mask,
            .out_dt = c.out_dt,
        };
        if (c.m == 1 and c.k == 512 and c.tk_p1 == 1 and !c.need_lse) {
            // Also exercise public `encodeLmhS15` (loads settings internally via `rules.loadLmhSettings`)
            try runOne(&ctx, struct {
                fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS15(cx.dev, &cx.pipelines, enc, s, xr, q2, s2, b2, mk, ov, oi, om, os);
                }
            }.f, .{ &ctx, sp, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi, v2_om, v2_os });
        } else {
            try runOne(&ctx, struct {
                fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, xr, q2, s2, b2, mk, ov, oi, om, os);
                }
            }.f, .{ &ctx, sp, simt_cfg, x_rot, wq2, ws2, wb2, mask, v2_ov, v2_oi, v2_om, v2_os });
        }
        try expectBytesExact(c.label, v1_ov, v2_ov);
        try expectBytesExact(c.label, v1_oi, v2_oi);
        if (c.need_lse) {
            try expectBytesExact(c.label, v1_om.?, v2_om.?);
            try expectBytesExact(c.label, v1_os.?, v2_os.?);
        }
    }
}

// =============================================================================
// Test 3: STEP 17 Rerank (3 graphs: greedy k16/k32/f32, topk_nolse, topk_lse; K_LOC=8 eviction)
// =============================================================================
test "gpu-f5b-parity: 3. STEP 17 Q2-G64 Pass2 Rerank (3 graphs incl. K_LOC=8 & DeepSeek f32, 0-ULP)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const RkCase = struct {
        label: []const u8,
        m: u32,
        k: u32,
        tk: u32,
        need_lse: bool,
        ret_tk: bool,
        rerank_k: u32,
        is_row: bool,
        out_dt: pd.OutLogitDType = .bfloat16,
        softcap: f32 = 0.0,
        seed: u64,
    };
    for ([_]RkCase{
        .{ .label = "s17_greedy_k32_blk", .m = 2, .k = 512, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 32, .is_row = false, .seed = 410 },
        .{ .label = "s17_greedy_k16_row", .m = 2, .k = 512, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 16, .is_row = true, .seed = 420 },
        .{ .label = "s17_greedy_ds41_k5120_f32", .m = 2, .k = 5120, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 32, .is_row = false, .out_dt = .float32, .seed = 425 },
        .{ .label = "s17_topk_nolse_row_cap", .m = 2, .k = 512, .tk = 8, .need_lse = false, .ret_tk = true, .rerank_k = 32, .is_row = true, .softcap = 30.0, .seed = 430 },
        .{ .label = "s17_topk_lse_blk", .m = 2, .k = 512, .tk = 8, .need_lse = true, .ret_tk = true, .rerank_k = 32, .is_row = false, .seed = 440 },
    }) |c| {
        try arena.reset();
        const N: u32 = 1024;
        const V: u32 = 1003;
        const ntgs: u32 = 600; // 600 * 4 = 2400 candidates across 256 threads => 9..10 per thread (> K_LOC=8!)
        const tk_p1: u32 = 4;
        const eff_tk = c.need_lse or c.ret_tk;

        const x_rot = try allocZero(&arena, &.{ c.m, c.k }, .float16);
        const wq = try allocZero(&arena, &.{ N, c.k }, .int8);
        const ws = if (c.is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ c.k / 256, N }, .float32);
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

        const sc = softcapBits(c.softcap);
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
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = sc.cap } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = sc.inv } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = outDtToQs(c.out_dt) } },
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
            .out_dt = c.out_dt,
            .softcap = c.softcap,
        };
        const s17_cfg: rules.LmhSettings = .{ .q2_pass2_greedy_k = @intCast(c.rerank_k) };
        if (c.need_lse) {
            // Also exercise public `encodeLmhS17` (loads settings internally; topk+lse ignores greedy_k)
            try runOne(&ctx, struct {
                fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, ids: qs.Tensor, lps: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS17(cx.dev, &cx.pipelines, enc, s, xr, wq_, ws_, ov, oi, om, os, ids, lps);
                }
            }.f, .{ &ctx, sp17, x_rot, wq, ws, out_v, out_i, out_max, out_sum, v2_ids, v2_lps });
        } else {
            try runOne(&ctx, struct {
                fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS17Spec, cfg_s: rules.LmhSettings, xr: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, ids: qs.Tensor, lps: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS17WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, xr, wq_, ws_, ov, oi, om, os, ids, lps);
                }
            }.f, .{ &ctx, sp17, s17_cfg, x_rot, wq, ws, out_v, out_i, out_max, out_sum, v2_ids, v2_lps });
        }
        try expectBytesExact(c.label, v1_ids, v2_ids);
        if (eff_tk) try expectBytesExact(c.label, v1_lps.?, v2_lps.?);
    }
}

// =============================================================================
// Test 4: Compiled GPU Mutants (4/4 killed across all 3 cores) + Fail-Closed FnConstants
// =============================================================================
test "gpu-f5b-parity: 4. Compiled GPU mutants (4/4 killed) + fail-closed FnConstants" {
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
            pd.encodeLmhS17WithPsoSettings(&enc, bad_pso, .{ .vocab = 128, .top_k_p1 = 4 }, .{ .q2_pass2_greedy_k = 16 }, xr, wq, ws, ov, oi, null, null, ids, null),
        );
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Mutant 1: STEP 15 NAX `smallm_bn64` (`Q2G64NaxSmallMCore` ext) flip `cval > best_v` -> `cval < best_v`
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 8, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 8, 4 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 8, 4 }, .int32, 0xA5);
        fillF16Rand(xr, 500, 1.0);
        fillU8Rand(q2, 501);
        fillPosF16Rand(s2, 502, 0.05);
        fillF16Rand(b2, 503, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 1 };
        const m1_cfg: rules.LmhSettings = .{ .q2_wide_nax_smallm = true };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ &ctx, sp, m1_cfg, xr, q2, s2, b2, mk, good_v, good_i });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 4);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 1);
        try fc.putUint32(224, 1);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[0], &fc, "const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);\n                        if (tnx_lmh_isfinite(cval)) {\n                            if (cval > best_v || (cval == best_v && col_n < best_i))", "const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);\n                        if (tnx_lmh_isfinite(cval)) {\n                            if (cval < best_v || (cval == best_v && col_n < best_i))");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPsoSettings(enc, pso, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ mpso, sp, m1_cfg, xr, q2, s2, b2, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 2: STEP 15 NAX `m128_bn64` (`M=65`) flip `cval > best_v` -> `cval < best_v`
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 65, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 65, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 65, 4 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 65, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 65, 4 }, .int32, 0xA5);
        fillF16Rand(xr, 510, 1.0);
        fillU8Rand(q2, 511);
        fillPosF16Rand(s2, 512, 0.05);
        fillF16Rand(b2, 513, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 1 };
        const m2_cfg: rules.LmhSettings = .{ .q2_wide_nax_m128_bn64 = true };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ &ctx, sp, m2_cfg, xr, q2, s2, b2, mk, good_v, good_i });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 4);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 1);
        try fc.putUint32(224, 1);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[2], &fc, "const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);\n                        if (tnx_lmh_isfinite(cval)) {\n                            if (cval > best_v || (cval == best_v && col_n < best_i))", "const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);\n                        if (tnx_lmh_isfinite(cval)) {\n                            if (cval < best_v || (cval == best_v && col_n < best_i))");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPsoSettings(enc, pso, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ mpso, sp, m2_cfg, xr, q2, s2, b2, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 3: STEP 15 SIMT GEMV `tm8` (`Q2G64GemvTop32Core` ext) flip bitonic merge `v > mv` -> `v < mv`
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 3, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 3, 2, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 3, 2, 4 }, .int32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 3, 2, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 3, 2, 4 }, .int32, 0xA5);
        fillF16Rand(xr, 520, 1.0);
        fillU8Rand(q2, 521);
        fillPosF16Rand(s2, 522, 0.05);
        fillF16Rand(b2, 523, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 4 };
        const m3_cfg: rules.LmhSettings = .{ .nax_available = false };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ &ctx, sp, m3_cfg, xr, q2, s2, b2, mk, good_v, good_i });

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
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[10], &fc, "acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));", "acc[ml] = fma(-d, qs_f, fma(sx, qb_f, acc[ml]));");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPsoSettings(enc, pso, s, cfg_s, a, b, c, d, m, ov, oi, null, null);
            }
        }.f, .{ mpso, sp, m3_cfg, xr, q2, s2, b2, mk, mut_v, mut_i });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_i, mut_i));
    }

    // Mutant 4: STEP 17 (`Q2Top32RerankBlkCore` ext) flip `best - lse` -> `best + lse`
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
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S17_BUNDLES[3], &fc, "b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best - lse) : -INFINITY;", "b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best + lse) : -INFINITY;");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, dev: qs.Device, pso: qs.Pipeline, s: pd.LmhS17Spec, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, e: qs.Tensor, om_: qs.Tensor, os_: qs.Tensor, ids: qs.Tensor, lps: qs.Tensor) !void {
                _ = try pd.encodeLmhS17WithPso(dev, enc, pso, s, a, b, c, d, e, om_, os_, ids, lps);
            }
        }.f, .{ ctx.dev, mpso, sp, xr, wq, ws, ov, oi, om, os, mut_id, mut_lp });
        try std.testing.expect(bytesDiffer(good_lp, mut_lp));
    }

    // Mutant 5: Dedicated verbatim-v1 `Q2G64NaxSmallMLseCore` (`LMH_S15_BUNDLES[1]`) flip LSE exp sign
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 8, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 8, 4, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 8, 4, 4 }, .int32, 0xA5);
        const good_m = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        const good_s = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 8, 4, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 8, 4, 4 }, .int32, 0xA5);
        const mut_m = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        const mut_s = try allocSentinel(&arena, &.{ 8, 4 }, .float32, 0xA5);
        fillF16Rand(xr, 540, 1.0);
        fillU8Rand(q2, 541);
        fillPosF16Rand(s2, 542, 0.05);
        fillF16Rand(b2, 543, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 4, .need_lse = true };
        const m5_cfg: rules.LmhSettings = .{ .q2_wide_nax_smallm = true };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, c, d, m, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp, m5_cfg, xr, q2, s2, b2, mk, good_v, good_i, good_m, good_s });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 4);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 4);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[1], &fc, "scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col],", "scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col] * 0.5f,");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPsoSettings(enc, pso, s, cfg_s, a, b, c, d, m, ov, oi, om, os);
            }
        }.f, .{ mpso, sp, m5_cfg, xr, q2, s2, b2, mk, mut_v, mut_i, mut_m, mut_s });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_s, mut_s));
    }

    // Mutant 6: Dedicated verbatim-v1 `Q2G64NaxBn128Core` (`LMH_S15_BUNDLES[5]`, M=20) zero second M-tile
    {
        try arena.reset();
        const xr = try allocZero(&arena, &.{ 20, 512 }, .float16);
        const q2 = try allocZero(&arena, &.{ 256, 128 }, .uint8);
        const s2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const b2 = try allocZero(&arena, &.{ 256, 8 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const good_v = try allocSentinel(&arena, &.{ 20, 2, 4 }, .float32, 0xA5);
        const good_i = try allocSentinel(&arena, &.{ 20, 2, 4 }, .int32, 0xA5);
        const good_m = try allocSentinel(&arena, &.{ 20, 2 }, .float32, 0xA5);
        const good_s = try allocSentinel(&arena, &.{ 20, 2 }, .float32, 0xA5);
        const mut_v = try allocSentinel(&arena, &.{ 20, 2, 4 }, .float32, 0xA5);
        const mut_i = try allocSentinel(&arena, &.{ 20, 2, 4 }, .int32, 0xA5);
        const mut_m = try allocSentinel(&arena, &.{ 20, 2 }, .float32, 0xA5);
        const mut_s = try allocSentinel(&arena, &.{ 20, 2 }, .float32, 0xA5);
        fillF16Rand(xr, 550, 1.0);
        fillU8Rand(q2, 551);
        fillPosF16Rand(s2, 552, 0.05);
        fillF16Rand(b2, 553, 0.05);
        const sp: pd.LmhS15Spec = .{ .vocab = 256, .top_k_p1 = 4, .need_lse = true };
        const m6_cfg: rules.LmhSettings = .{ .q2_wide_nax = true };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, c, d, m, ov, oi, om, os);
            }
        }.f, .{ &ctx, sp, m6_cfg, xr, q2, s2, b2, mk, good_v, good_i, good_m, good_s });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(217, 256);
        try fc.putUint32(218, 2);
        try fc.putUint32(220, 0);
        try fc.putUint32(221, 0);
        try fc.putUint32(223, 4);
        try fc.putUint32(226, 0);
        const mpso = try compileMutated(alloc, ctx.dev, &mut_cache, pd.LMH_S15_BUNDLES[5], &fc, "if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }", "if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 1.0f; }");
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, c: qs.Tensor, d: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: qs.Tensor, os: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPsoSettings(enc, pso, s, cfg_s, a, b, c, d, m, ov, oi, om, os);
            }
        }.f, .{ mpso, sp, m6_cfg, xr, q2, s2, b2, mk, mut_v, mut_i, mut_m, mut_s });
        try std.testing.expect(bytesDiffer(good_v, mut_v) or bytesDiffer(good_s, mut_s));
    }
}

// =============================================================================
// Test 5: `#131` Non-Finite Propagation (NaN & +Inf rows yield VOCAB / NAN, finite rows untouched)
// =============================================================================
test "gpu-f5b-parity: 5. #131 Non-finite propagation (NaN/+Inf -> VOCAB across Pass 1 NAX/SIMT & Pass 2)" {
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

    // 5a. Pass 1 NAX (smallm_bn64, bn128_lse, m128_bn64) + SIMT (tm1, tm8) non-finite row poisoning
    const P1NfCase = struct {
        label: []const u8,
        m: u32,
        need_lse: bool,
        settings: rules.LmhSettings,
    };
    for ([_]P1NfCase{
        .{ .label = "nf_nax_smallm_bn64", .m = 4, .need_lse = false, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "nf_nax_smallm_bn64_lse", .m = 4, .need_lse = true, .settings = .{ .q2_wide_nax_smallm = true } },
        .{ .label = "nf_nax_bn128_nolse", .m = 20, .need_lse = false, .settings = .{ .q2_wide_nax = true } },
        .{ .label = "nf_nax_bn128_lse", .m = 20, .need_lse = true, .settings = .{ .q2_wide_nax = true } },
        .{ .label = "nf_nax_m128_bn64", .m = 65, .need_lse = false, .settings = .{ .q2_wide_nax_m128_bn64 = true } },
        .{ .label = "nf_simt_bm1", .m = 1, .need_lse = true, .settings = .{ .nax_available = false } },
        .{ .label = "nf_simt_bm3", .m = 3, .need_lse = true, .settings = .{ .nax_available = false } },
        .{ .label = "nf_simt_bm8", .m = 8, .need_lse = false, .settings = .{ .nax_available = false } },
        .{ .label = "nf_simt_wide", .m = 17, .need_lse = true, .settings = .{ .nax_available = false } },
    }) |c| {
        try arena.reset();
        const plan = rules.resolveQ2Pass1Plan(c.m, K, V, 4, c.settings).?;
        const ntgs = plan.num_tgs;
        const xr = try allocZero(&arena, &.{ c.m, K }, .float16);
        const q2 = try allocZero(&arena, &.{ N, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocSentinel(&arena, &.{ c.m, ntgs, 4 }, .float32, 0x5A);
        const oi = try allocSentinel(&arena, &.{ c.m, ntgs, 4 }, .int32, 0x5A);
        const om: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0x5A) else null;
        const os: ?qs.Tensor = if (c.need_lse) try allocSentinel(&arena, &.{ c.m, ntgs }, .float32, 0x5A) else null;

        fillF16Rand(xr, 710, 0.5);
        fillU8Rand(q2, 711);
        fillPosF16Rand(s2, 712, 0.05);
        fillF16Rand(b2, 713, 0.05);
        const xr_u16 = xr.hostSlice(u16).?;
        if (c.m == 1) {
            xr_u16[0] = f16_qnan;
        } else {
            xr_u16[1 * K] = f16_qnan;
            if (c.m >= 3) xr_u16[2 * K] = f16_pinf;
        }

        const sp: pd.LmhS15Spec = .{ .vocab = V, .top_k_p1 = 4, .need_lse = c.need_lse };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s: pd.LmhS15Spec, cfg_s: rules.LmhSettings, a: qs.Tensor, b: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, m_: qs.Tensor, v_: qs.Tensor, i_: qs.Tensor, om_: ?qs.Tensor, os_: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s, cfg_s, a, b, sc, bi, m_, v_, i_, om_, os_);
            }
        }.f, .{ &ctx, sp, c.settings, xr, q2, s2, b2, mk, ov, oi, om, os });

        const ov_s = ov.hostSlice(f32).?;
        const oi_s = oi.hostSlice(i32).?;
        if (c.m == 1) {
            try std.testing.expect(std.math.isNan(ov_s[0]));
            try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[0]);
            if (c.need_lse) {
                try std.testing.expect(std.math.isNan(om.?.hostSlice(f32).?[0]));
                try std.testing.expect(std.math.isNan(os.?.hostSlice(f32).?[0]));
            }
        } else {
            // Row 0 stays finite and valid
            try std.testing.expect(std.math.isFinite(ov_s[0]));
            try std.testing.expect(oi_s[0] >= 0 and oi_s[0] < @as(i32, @intCast(V)));
            // Row 1 (NaN) -> slot 0 poisoned to NAN / VOCAB
            const r1 = 1 * ntgs * 4;
            try std.testing.expect(std.math.isNan(ov_s[r1]));
            try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[r1]);
            if (c.need_lse) {
                try std.testing.expect(std.math.isNan(om.?.hostSlice(f32).?[1 * ntgs]));
                try std.testing.expect(std.math.isNan(os.?.hostSlice(f32).?[1 * ntgs]));
            }
            // Row 2 (+Inf) -> slot 0 poisoned to NAN / VOCAB
            if (c.m >= 3) {
                const r2 = 2 * ntgs * 4;
                try std.testing.expect(std.math.isNan(ov_s[r2]));
                try std.testing.expectEqual(@as(i32, @intCast(V)), oi_s[r2]);
            }
        }
    }

    // 5b. End-to-end Pass 1 (NAX smallm_bn64) -> Pass 2 (all 4 STEP 17 graphs: greedy_k16, greedy_k32, topk_nolse, topk_lse)
    const P2NfCase = struct {
        need_lse: bool,
        ret_tk: bool,
        greedy_k: u8,
    };
    for ([_]P2NfCase{
        .{ .need_lse = false, .ret_tk = false, .greedy_k = 16 },
        .{ .need_lse = false, .ret_tk = false, .greedy_k = 32 },
        .{ .need_lse = false, .ret_tk = true, .greedy_k = 32 },
        .{ .need_lse = true, .ret_tk = true, .greedy_k = 32 },
    }) |c| {
        try arena.reset();
        const M: u32 = 4;
        const ntgs: u32 = ceilDiv(V, 64);
        const tk: u32 = 4;
        const eff_tk = c.need_lse or c.ret_tk;
        const xr = try allocZero(&arena, &.{ M, K }, .float16);
        const q2 = try allocZero(&arena, &.{ N, K / 4 }, .uint8);
        const s2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const b2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const mk = try allocZero(&arena, &.{1}, .uint8);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const ov = try allocZero(&arena, &.{ M, ntgs, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ M, ntgs, 4 }, .int32);
        const om: ?qs.Tensor = if (c.need_lse) try allocZero(&arena, &.{ M, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (c.need_lse) try allocZero(&arena, &.{ M, ntgs }, .float32) else null;
        const id_sh1 = [_]usize{M};
        const id_sh2 = [_]usize{ M, tk };
        const ids = try allocSentinel(&arena, if (eff_tk) &id_sh2 else &id_sh1, .int32, 0x5A);
        const lps: ?qs.Tensor = if (eff_tk) try allocSentinel(&arena, &id_sh2, .float32, 0x5A) else null;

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

        const s15_cfg: rules.LmhSettings = .{ .q2_wide_nax_smallm = true, .q2_pass2_greedy_k = c.greedy_k };
        try runOne(&ctx, struct {
            fn f(enc: *qs.Encoder, cx: *qs.Context, s15: pd.LmhS15Spec, s17: pd.LmhS17Spec, cfg_s: rules.LmhSettings, xr_: qs.Tensor, q2_: qs.Tensor, s2_: qs.Tensor, b2_: qs.Tensor, mk_: qs.Tensor, wq_: qs.Tensor, ws_: qs.Tensor, ov_: qs.Tensor, oi_: qs.Tensor, om_: ?qs.Tensor, os_: ?qs.Tensor, ids_: qs.Tensor, lps_: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithSettings(cx.dev, &cx.pipelines, enc, s15, cfg_s, xr_, q2_, s2_, b2_, mk_, ov_, oi_, om_, os_);
                enc.memoryBarrierBuffers();
                _ = try pd.encodeLmhS17WithSettings(cx.dev, &cx.pipelines, enc, s17, cfg_s, xr_, wq_, ws_, ov_, oi_, om_, os_, ids_, lps_);
            }
        }.f, .{
            &ctx,
            pd.LmhS15Spec{ .vocab = V, .top_k_p1 = 4, .need_lse = c.need_lse },
            pd.LmhS17Spec{ .vocab = V, .top_k_p1 = 4, .top_k = if (eff_tk) tk else 1, .need_lse = c.need_lse, .return_topk = c.ret_tk },
            s15_cfg,
            xr, q2, s2, b2, mk, wq, ws, ov, oi, om, os, ids, lps,
        });

        const ids_s = ids.hostSlice(i32).?;
        if (eff_tk) {
            const lps_s = lps.?.hostSlice(f32).?;
            // Rows 0 & 3: finite valid tokens
            try std.testing.expect(ids_s[0] >= 0 and ids_s[0] < @as(i32, @intCast(V)));
            try std.testing.expect(std.math.isFinite(lps_s[0]));
            try std.testing.expect(ids_s[3 * tk] >= 0 and ids_s[3 * tk] < @as(i32, @intCast(V)));
            try std.testing.expect(std.math.isFinite(lps_s[3 * tk]));
            // Rows 1 (NaN) & 2 (+Inf): all top-K slots poisoned to VOCAB / NAN
            for ([_]usize{ 1, 2 }) |bad_m| {
                for (0..tk) |r| {
                    try std.testing.expectEqual(@as(i32, @intCast(V)), ids_s[bad_m * tk + r]);
                    try std.testing.expect(std.math.isNan(lps_s[bad_m * tk + r]));
                }
            }
        } else {
            try std.testing.expect(ids_s[0] >= 0 and ids_s[0] < @as(i32, @intCast(V)));
            try std.testing.expectEqual(@as(i32, @intCast(V)), ids_s[1]);
            try std.testing.expectEqual(@as(i32, @intCast(V)), ids_s[2]);
            try std.testing.expect(ids_s[3] >= 0 and ids_s[3] < @as(i32, @intCast(V)));
        }
    }
}

// =============================================================================
// Shared Speed-Gate Row Runners (used by both 12-row `gpu-f5b-abba:` and 5-row `gpu-f5b-abba-focus:`)
// =============================================================================
const NaxSpeedRow = struct {
    label: []const u8,
    m: u32,
    bn: u32,
    need_lse: bool,
    macro: []const u8,
    settings: rules.LmhSettings,
    seed: u64,
    noisy: bool,
};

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
    tk: u32,
    need_lse: bool,
    ret_tk: bool,
    rerank_k: u8,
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

fn runNaxSpeedRows(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, gate: *harness.SpeedGate, rows: []const NaxSpeedRow, paired: bool, ctrl_v1_vs_v1: bool) !void {
    const cfg: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{};
    const cfg_noisy: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{ .rounds = 25, .min_cb_ns = 4_000_000.0, .max_noise_retries = 6 };
    const V_Q4: u32 = 248320;
    const K_Q4: u32 = 2048;

    for (rows) |row| {
        try arena.reset();
        const ntgs = ceilDiv(V_Q4, row.bn);
        const tk_p1: u32 = 4;
        const xr = try allocZero(arena, &.{ row.m, K_Q4 }, .float16);
        const q2 = try allocZero(arena, &.{ V_Q4, K_Q4 / 4 }, .uint8);
        const s2 = try allocZero(arena, &.{ V_Q4, K_Q4 / 64 }, .float16);
        const b2 = try allocZero(arena, &.{ V_Q4, K_Q4 / 64 }, .float16);
        const mk = try allocZero(arena, &.{1}, .uint8);
        const ov = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const om: ?qs.Tensor = if (row.need_lse) try allocZero(arena, &.{ row.m, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (row.need_lse) try allocZero(arena, &.{ row.m, ntgs }, .float32) else null;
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
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V_Q4) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(tk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        const v1_outs: []const qs.Tensor = if (row.need_lse) &outs4 else &outs2;
        var c1 = try compileV1(alloc, ctx, row.label, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (row.need_lse) &onames4 else &onames2, hdr, v1_hint8_decode, &ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS15Spec = .{ .vocab = V_Q4, .top_k_p1 = tk_p1, .need_lse = row.need_lse };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS15Spec, settings: rules.LmhSettings, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
        const rctx = Ctx{ .ctx = ctx, .c1 = c1, .ins = &ins, .outs = v1_outs, .grid = .{ ntgs * 128, 1, 1 }, .sp = sp, .settings = row.settings, .xr = xr, .q2 = q2, .s2 = s2, .b2 = b2, .mk = mk, .ov = ov, .oi = oi, .om = om, .os = os };
        const pbufs2 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) };
        const pbufs4 = [_]harness.ParityBuffer{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi), harness.parityBuffer("om", om orelse ov), harness.parityBuffer("os", os orelse ov) };
        const pbufs: []const harness.ParityBuffer = if (row.need_lse) &pbufs4 else &pbufs2;
        const encV1 = struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 128, 1, 1 });
            }
        }.f;
        const encV2 = struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15WithSettings(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.settings, a.xr, a.q2, a.s2, a.b2, a.mk, a.ov, a.oi, a.om, a.os);
            }
        }.f;
        if (ctrl_v1_vs_v1) {
            try runRowMode(alloc, gate, ctx, row.label, rctx, encV1, encV1, pbufs, if (row.noisy) cfg_noisy else cfg, paired);
        } else {
            try runRowMode(alloc, gate, ctx, row.label, rctx, encV1, encV2, pbufs, if (row.noisy) cfg_noisy else cfg, paired);
        }
    }
}

fn runGemvSpeedRows(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, gate: *harness.SpeedGate, rows: []const GemvSpeedRow, paired: bool) !void {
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
        const simt_s: rules.LmhSettings = .{ .nax_available = false };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS15Spec, settings: rules.LmhSettings, xr: qs.Tensor, q2: qs.Tensor, s2: qs.Tensor, b2: qs.Tensor, mk: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor };
        const rctx = Ctx{ .ctx = ctx, .c1 = c1, .ins = &ins, .outs = &outs, .grid = .{ ntgs * 256, 1, 1 }, .sp = sp, .settings = simt_s, .xr = xr, .q2 = q2, .s2 = s2, .b2 = b2, .mk = mk, .ov = ov, .oi = oi };
        try runRowMode(alloc, gate, ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15WithSettings(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.settings, a.xr, a.q2, a.s2, a.b2, a.mk, a.ov, a.oi, null, null);
            }
        }.f, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, if (row.noisy) cfg_noisy else cfg, paired);
    }
}

fn runS17SpeedRows(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, gate: *harness.SpeedGate, rows: []const S17SpeedRow, paired: bool) !void {
    const cfg: harness.GateConfig = if (paired) .{ .rounds = 15, .min_cb_ns = 4_000_000.0, .max_noise_retries = 4 } else .{};
    const V_Q4: u32 = 248320;
    const K_Q4: u32 = 2048;

    for (rows) |row| {
        try arena.reset();
        const ntgs = ceilDiv(V_Q4, 128);
        const tk_p1: u32 = 4;
        const eff_tk = row.need_lse or row.ret_tk;
        const xr = try allocZero(arena, &.{ row.m, K_Q4 }, .float16);
        const wq = try allocZero(arena, &.{ V_Q4, K_Q4 }, .int8);
        const ws = try allocZero(arena, &.{ K_Q4 / 256, V_Q4 }, .float32);
        const ov = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .float32);
        const oi = try allocZero(arena, &.{ row.m, ntgs, tk_p1 }, .int32);
        const om: ?qs.Tensor = if (row.need_lse) try allocZero(arena, &.{ row.m, ntgs }, .float32) else null;
        const os: ?qs.Tensor = if (row.need_lse) try allocZero(arena, &.{ row.m, ntgs }, .float32) else null;
        const id_sh1 = [_]usize{row.m};
        const id_sh2 = [_]usize{ row.m, row.tk };
        const ids = try allocZero(arena, if (eff_tk) &id_sh2 else &id_sh1, .int32);
        const lps: ?qs.Tensor = if (eff_tk) try allocZero(arena, &id_sh2, .float32) else null;
        fillF16Rand(xr, row.seed, 1.0);
        fillI8Rand(wq, row.seed + 1);
        fillPosF32Rand(ws, row.seed + 2, 0.03);
        fillF32Rand(ov, row.seed + 3, 5.0);
        {
            var prng = std.Random.DefaultPrng.init(row.seed + 4);
            const r = prng.random();
            for (oi.hostSlice(i32).?) |*v| v.* = @intCast(r.intRangeLessThan(u32, 0, V_Q4));
        }
        if (row.need_lse) {
            fillF32Rand(om.?, row.seed + 5, 4.0);
            fillPosF32Rand(os.?, row.seed + 6, 3.0);
        }

        const hdr = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE {d}\n#define RETURN_TOPK {d}\n#define RERANK_K {d}\n", .{ @intFromBool(row.need_lse), @intFromBool(row.ret_tk), row.rerank_k });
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
            .{ .name = "VOCAB", .value = .{ .int = @intCast(V_Q4) } },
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
        var c1 = try compileV1(alloc, ctx, row.label, if (row.need_lse) &inames7 else &inames5, if (eff_tk) &onames2 else &onames1, hdr, v1_hint8_decode, v1_ins, v1_outs, &targs);
        defer c1.deinit(alloc);
        const sp: pd.LmhS17Spec = .{ .vocab = V_Q4, .top_k_p1 = tk_p1, .top_k = row.tk, .need_lse = row.need_lse, .return_topk = row.ret_tk };
        const s17_s: rules.LmhSettings = .{ .q2_pass2_greedy_k = row.rerank_k };
        const Ctx = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: pd.LmhS17Spec, settings: rules.LmhSettings, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, ids: qs.Tensor, lps: ?qs.Tensor };
        const rctx = Ctx{ .ctx = ctx, .c1 = c1, .ins = v1_ins, .outs = v1_outs, .grid = .{ 256, row.m, 1 }, .sp = sp, .settings = s17_s, .xr = xr, .wq = wq, .ws = ws, .ov = ov, .oi = oi, .om = om, .os = os, .ids = ids, .lps = lps };
        const pbufs1 = [_]harness.ParityBuffer{harness.parityBuffer("ids", ids)};
        const pbufs2 = [_]harness.ParityBuffer{ harness.parityBuffer("ids", ids), harness.parityBuffer("lps", lps orelse ids) };
        try runRowMode(alloc, gate, ctx, row.label, rctx, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS17WithSettings(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.settings, a.xr, a.wq, a.ws, a.ov, a.oi, a.om, a.os, a.ids, a.lps);
            }
        }.f, if (eff_tk) &pbufs2 else &pbufs1, cfg, paired);
    }
}

const CTRL_V1_VS_V1_ROW = [_]NaxSpeedRow{
    .{ .label = "00_ctrl_v1_vs_v1_smallm_bn64_lse_m8", .m = 8, .bn = 64, .need_lse = true, .macro = "Q2_WIDE_NAX_SMALLM", .settings = .{ .q2_wide_nax_smallm = true }, .seed = 8990, .noisy = true },
};

const ALL_NAX_SPEED_ROWS = [_]NaxSpeedRow{
    .{ .label = "01_s15_nax_smallm_bn64_nolse_m8_v248320", .m = 8, .bn = 64, .need_lse = false, .macro = "Q2_WIDE_NAX_SMALLM", .settings = .{ .q2_wide_nax_smallm = true }, .seed = 9000, .noisy = true },
    .{ .label = "02_s15_nax_smallm_bn64_lse_m8_v248320", .m = 8, .bn = 64, .need_lse = true, .macro = "Q2_WIDE_NAX_SMALLM", .settings = .{ .q2_wide_nax_smallm = true }, .seed = 9010, .noisy = true },
    .{ .label = "03_s15_nax_bn128_nolse_m32_v248320", .m = 32, .bn = 128, .need_lse = false, .macro = "Q2_WIDE_NAX", .settings = .{ .q2_wide_nax = true }, .seed = 9020, .noisy = false },
    .{ .label = "04_s15_nax_bn128_lse_m32_v248320", .m = 32, .bn = 128, .need_lse = true, .macro = "Q2_WIDE_NAX", .settings = .{ .q2_wide_nax = true }, .seed = 9030, .noisy = false },
    .{ .label = "05_s15_nax_m128_bn64_nolse_m128_v248320", .m = 128, .bn = 64, .need_lse = false, .macro = "Q2_WIDE_NAX_M128_BN64", .settings = .{ .q2_wide_nax_m128_bn64 = true }, .seed = 9040, .noisy = false },
    .{ .label = "06_s15_nax_m128_bn64_lse_m128_v248320", .m = 128, .bn = 64, .need_lse = true, .macro = "Q2_WIDE_NAX_M128_BN64", .settings = .{ .q2_wide_nax_m128_bn64 = true }, .seed = 9050, .noisy = false },
};

const ALL_GEMV_SPEED_ROWS = [_]GemvSpeedRow{
    .{ .label = "07_s15_gemv_bm1_nolse_m1_k2048_v248320", .m = 1, .k = 2048, .v = 248320, .out_dt = .bfloat16, .seed = 9060, .noisy = false },
    .{ .label = "08_s15_gemv_bm3_nolse_m3_k2048_v248320", .m = 3, .k = 2048, .v = 248320, .out_dt = .bfloat16, .seed = 9070, .noisy = false },
    .{ .label = "09_s15_gemv_bm8_nolse_m8_k5120_v129280_ds41", .m = 8, .k = 5120, .v = 129280, .out_dt = .float32, .seed = 9080, .noisy = true },
};

const ALL_S17_SPEED_ROWS = [_]S17SpeedRow{
    .{ .label = "10_s17_rerank_greedy_k16_m8_v248320", .m = 8, .tk = 1, .need_lse = false, .ret_tk = false, .rerank_k = 16, .seed = 9100 },
    .{ .label = "11_s17_rerank_topk_nolse_m32_tk16_v248320", .m = 32, .tk = 16, .need_lse = false, .ret_tk = true, .rerank_k = 32, .seed = 9110 },
    .{ .label = "12_s17_rerank_topk_lse_m8_tk16_v248320", .m = 8, .tk = 16, .need_lse = true, .ret_tk = true, .rerank_k = 32, .seed = 9120 },
};

// =============================================================================
// Test 6: Standard `-Dmicrobench` Speed Gate (12 real shipped Qwen4 & DeepSeek V4.1 rows)
// =============================================================================
test "gpu-f5b-abba: 6. Speed gate vs v1 (-Dmicrobench, 12 shipped Qwen4 & DeepSeek V4.1 LM-head rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try runNaxSpeedRows(alloc, &ctx, &arena, &gate, &ALL_NAX_SPEED_ROWS, false, false);
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &ALL_GEMV_SPEED_ROWS, false);
    try runS17SpeedRows(alloc, &ctx, &arena, &gate, &ALL_S17_SPEED_ROWS, false);

    try gate.finish(12, "gpu-f5b-lmhead");
    try harness.doneSpeedGate();
}

// =============================================================================
// Test 7: Focused 5-Row Speed Gate (Rows 01, 02, 07, 08, 09 via `-Dfilter=gpu-f5b-abba-focus:`)
// =============================================================================
test "gpu-f5b-abba-focus: 7. Focused speed gate vs v1 (Rows 01, 02, 07, 08, 09)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try runNaxSpeedRows(alloc, &ctx, &arena, &gate, ALL_NAX_SPEED_ROWS[0..2], false, false);
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &ALL_GEMV_SPEED_ROWS, false);

    try gate.finish(5, "gpu-f5b-lmhead-focus");
    try harness.doneSpeedGate();
}

// =============================================================================
// Test 8: Paired Both-Order Speed Gate (`-Dfilter=gpu-f5b-paired:`, 1 v1-vs-v1 control + 12 rows x fwd/rev = 26 rows)
// =============================================================================
test "gpu-f5b-paired: 8. Paired both-order speed gate (control v1-vs-v1 + 12 shipped rows x fwd/rev = 26 rows)" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    try runNaxSpeedRows(alloc, &ctx, &arena, &gate, &CTRL_V1_VS_V1_ROW, true, true);
    try runNaxSpeedRows(alloc, &ctx, &arena, &gate, &ALL_NAX_SPEED_ROWS, true, false);
    try runGemvSpeedRows(alloc, &ctx, &arena, &gate, &ALL_GEMV_SPEED_ROWS, true);
    try runS17SpeedRows(alloc, &ctx, &arena, &gate, &ALL_S17_SPEED_ROWS, true);

    try gate.finish(26, "gpu-f5b-paired");
    try harness.doneSpeedGate();
}
