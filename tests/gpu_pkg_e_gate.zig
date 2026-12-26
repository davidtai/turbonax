// SPDX-License-Identifier: Apache-2.0
//! Package E Comprehensive GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate (`tests/gpu_pkg_e_gate.zig`).
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 Metal sources across 100% of registered
//! Package E graphs (looping over each dispatcher's single-owner graph table), with v1 launch
//! grids taken directly from the v1 wrapper in `src/` (with file:line citations) and real
//! compiled kernel-code mutants per family.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const gen = @import("turbonax_fusion_generated");
const nax_bf16 = @import("turbonax_nax_bf16");
const hc = @import("turbonax_hc");
const quant = @import("turbonax_quant");
const dense_int8 = @import("turbonax_dense_int8");
const nax_int8 = @import("turbonax_nax_int8");
const sign_lut = @import("sign_lut");

const v1_mpp = @embedFile("v1_mpp_metal");
const v1_bf16_moe = @embedFile("v1_bf16_moe_metal");
const v1_hint8_moe = @embedFile("v1_hint8_moe_metal");
const v1_ple = @embedFile("v1_ple_metal");
const v1_rq = @embedFile("v1_rq_metal");
const v1_w8a8_quant = @embedFile("v1_w8a8_quant_metal");
const v1_hint8_gemv = @embedFile("v1_hint8_gemv_metal");
const v1_hint8_decode = @embedFile("v1_hint8_decode_metal");
const v1_hint8_nax_narrow = @embedFile("v1_hint8_nax_narrow_metal");
const v1_hint8_decode_narrow = @embedFile("v1_hint8_decode_narrow_metal");
const v1_w8a8_fold = @embedFile("v1_w8a8_fold_metal");
const v1_gemm = @embedFile("v1_gemm_metal");

/// Independent v1 `INVB` computation (`float(1.0 / sqrt(double(H)))`), matching `src/w8a8/w8a8_block_f64.zig`
/// without sharing the v2 dispatcher helper.
fn v1InvSqrtBits(h: u32) u32 {
    if (h == 0) return 0;
    const inv: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(h))));
    return @bitCast(inv);
}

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

fn fillBf16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const s = t.hostSlice(u16).?;
    for (s) |*v| v.* = qs.f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF16Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const s = t.hostSlice(f16).?;
    for (s) |*v| v.* = @floatCast((r.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const s = t.hostSlice(f32).?;
    for (s) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

fn fillFloatByDType(t: qs.Tensor, seed: u64, scale: f32) void {
    switch (t.dtype) {
        .float32 => fillF32Rand(t, seed, scale),
        .bfloat16 => fillBf16Rand(t, seed, scale),
        .float16 => fillF16Rand(t, seed, scale),
        else => unreachable,
    }
}

fn fillExpertInds(t: qs.Tensor, num_experts: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    if (t.dtype == .int32) {
        for (t.hostSlice(i32).?) |*v| v.* = @intCast(r.uintLessThan(u32, num_experts));
    } else {
        for (t.hostSlice(u32).?) |*v| v.* = r.uintLessThan(u32, num_experts);
    }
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

fn expectFcNoneFailsClosed(ctx: *qs.Context, fn_name_z: [:0]const u8, msl: []const u8, math_mode: qs.MathMode) !void {
    try std.testing.expectError(
        error.PipelineCompileFailed,
        ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, msl, fn_name_z, math_mode, &.none),
    );
}

/// Real compiled kernel-code mutant helper: replaces `needle` with `replacement` in `bundle.msl_source`,
/// asserts at least one match was replaced, compiles in an isolated `PipelineCache` with `fc`, and
/// returns the mutated pipeline.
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
    const count = std.mem.count(u8, src, needle);
    if (count == 0) {
        std.debug.print("MUTANT NEEDLE NOT FOUND in {s}: {s}\n", .{ bundle.fn_name_z, needle });
        return error.MutantNeedleNotFound;
    }
    const mutated = try std.mem.replaceOwned(u8, allocator, src, needle, replacement);
    defer allocator.free(mutated);
    return try mut_cache.getOrCompileStaticFc(dev, .msl, mutated, bundle.fn_name_z, bundle.math_mode, fc);
}

// ============================================================================
// 1. BF16 MoE Decode GEMV (`src/w8a8/bf16_moe.metal`, ALL 26 graphs + mutants)
// ============================================================================

fn runBf16MoeS1Case(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    ind_dt: qs.DType,
    m: u32,
    k: u32,
    inter: u32,
    topk: u32,
    experts: u32,
    seed: u64,
) !void {
    const x = try allocZero(arena, &.{ m, k }, .bfloat16);
    const w = try allocZero(arena, &.{ experts, 2 * inter, k }, .bfloat16);
    const inds = try allocZero(arena, &.{ m, topk }, ind_dt);
    const act_v1 = try allocZero(arena, &.{ m * topk, inter }, .bfloat16);
    const act_v2 = try allocZero(arena, &.{ m * topk, inter }, .bfloat16);
    fillBf16Rand(x, seed, 0.5);
    fillBf16Rand(w, seed + 1, 0.25);
    fillExpertInds(inds, experts, seed + 2);
    fillSentinel(act_v1, 0xA5);
    fillSentinel(act_v2, 0x5A);

    // v1 launch grid from src/w8a8/bf16_moe.zig:88: (ceil(inter/8)*256, total_pairs, 1), TG=(256,1,1)
    const n_blocks_v1 = (inter + 7) / 8;
    const v1_grid_threads = [3]u32{ n_blocks_v1 * 256, m * topk, 1 };
    const v1_tg = [3]u32{ 256, 1, 1 };
    const v1_ins = [_]qs.Tensor{ x, w, inds };
    const v1_outs = [_]qs.Tensor{act_v1};
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "IND_T", .value = .{ .dtype = ind_dt } },
        .{ .name = "INTER", .value = .{ .int = @intCast(inter) } },
        .{ .name = "K", .value = .{ .int = @intCast(k) } },
        .{ .name = "K_TOP", .value = .{ .int = @intCast(topk) } },
    };
    var c1 = try compileV1(
        alloc,
        ctx,
        "v1_bf16_moe_s1",
        &.{ "X", "W", "INDS" },
        &.{"ACT"},
        "#define BF16_MOE_MODE 1\n",
        v1_bf16_moe,
        &v1_ins,
        &v1_outs,
        &targs,
    );
    defer c1.deinit(alloc);
    try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });

    const s1_spec: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{
        .x = x,
        .w = w,
        .inds = inds,
        .act = act_v2,
        .num_experts = experts,
        .inter = inter,
        .topk = topk,
    };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, sp: nax_bf16.bf16_moe_decode.S1SwigluSpec) !void {
            _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS1Swiglu(c.dev, &c.pipelines, enc, sp);
        }
    }.go, .{ ctx, s1_spec });
    try expectBitExact(label, act_v1, act_v2);
}

fn runBf16MoeS2Case(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    row: nax_bf16.bf16_moe_decode.S2GraphRow,
    m: u32,
    k_out: u32,
    inter: u32,
    topk: u32,
    experts: u32,
    seed: u64,
) !void {
    const act = try allocZero(arena, &.{ m * topk, inter }, .bfloat16);
    const w_dn = try allocZero(arena, &.{ experts, k_out, inter }, .bfloat16);
    const inds = try allocZero(arena, &.{m * topk}, row.ind_dtype);
    const scores = try allocZero(arena, &.{m * topk}, row.score_dtype);
    const out_v1 = try allocZero(arena, &.{ m, k_out }, .bfloat16);
    const out_v2 = try allocZero(arena, &.{ m, k_out }, .bfloat16);
    fillBf16Rand(act, seed, 0.5);
    fillBf16Rand(w_dn, seed + 1, 0.25);
    fillExpertInds(inds, experts, seed + 2);
    fillFloatByDType(scores, seed + 3, 0.8);
    fillSentinel(out_v1, 0xA5);
    fillSentinel(out_v2, 0x5A);

    // v1 launch grid from src/w8a8/bf16_moe.zig:163: (ceil(k_out/8)*256, m_rows, 1), TG=(256,1,1)
    const n_blocks_v1 = (k_out + 7) / 8;
    const v1_grid_threads = [3]u32{ n_blocks_v1 * 256, m, 1 };
    const v1_tg = [3]u32{ 256, 1, 1 };
    const v1_outs = [_]qs.Tensor{out_v1};
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "IND_T", .value = .{ .dtype = row.ind_dtype } },
        .{ .name = "ST", .value = .{ .dtype = row.score_dtype } },
        .{ .name = "K_OUT", .value = .{ .int = @intCast(k_out) } },
        .{ .name = "INTER", .value = .{ .int = @intCast(inter) } },
        .{ .name = "TOPK", .value = .{ .int = @intCast(topk) } },
    };

    var sh_opt: ?qs.Tensor = null;
    var gt_opt: ?qs.Tensor = null;
    if (row.gate_dtype) |gdt| {
        const shared = try allocZero(arena, &.{ m, k_out }, .bfloat16);
        const gate = try allocZero(arena, &.{m}, gdt);
        fillBf16Rand(shared, seed + 4, 0.5);
        fillFloatByDType(gate, seed + 5, 1.2);
        sh_opt = shared;
        gt_opt = gate;
        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores, shared, gate };
        var c2 = try compileV1(
            alloc,
            ctx,
            "v1_bf16_moe_s2_sh",
            &.{ "ACT", "W_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            "#define BF16_MOE_MODE 2\n#define WITH_SHARED 1\n",
            v1_bf16_moe,
            &v1_ins,
            &v1_outs,
            &targs,
        );
        defer c2.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c2, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });
    } else {
        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores };
        var c2 = try compileV1(
            alloc,
            ctx,
            "v1_bf16_moe_s2_pl",
            &.{ "ACT", "W_DN", "INDS", "SCORES" },
            &.{"OUT"},
            "#define BF16_MOE_MODE 2\n#define WITH_SHARED 0\n",
            v1_bf16_moe,
            &v1_ins,
            &v1_outs,
            &targs,
        );
        defer c2.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c2, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });
    }

    const s2_spec: nax_bf16.bf16_moe_decode.S2WsumSpec = .{
        .act = act,
        .w_dn = w_dn,
        .inds = inds,
        .scores = scores,
        .shared = sh_opt,
        .gate = gt_opt,
        .out = out_v2,
        .num_experts = experts,
        .topk = topk,
    };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, sp: nax_bf16.bf16_moe_decode.S2WsumSpec) !void {
            _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2Wsum(c.dev, &c.pipelines, enc, sp);
        }
    }.go, .{ ctx, s2_spec });
    try expectBitExact(label, out_v1, out_v2);
}

test "gpu-pkg-e-parity: 1 bf16_moe ALL 26 graphs + tails + INTER=512 + TOPK>16 + kernel mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    // 1a. ALL 2 S1 graphs: M=1 and M=4 with column tail (INTER=261, INTER%8 != 0)
    for (nax_bf16.bf16_moe_decode.S1_GRAPH_TABLE, 0..) |row, idx| {
        try arena.reset();
        try runBf16MoeS1Case(alloc, &ctx, &arena, row.id, row.ind_dtype, 1, 512, 261, 4, 6, 100 + idx * 10);
        try arena.reset();
        try runBf16MoeS1Case(alloc, &ctx, &arena, row.id, row.ind_dtype, 4, 512, 261, 4, 6, 200 + idx * 10);
    }

    // 1b. ALL 24 S2 graphs (6 plain + 18 shared with independent gate dtype):
    //     M=1 and M=4 with column tail (K_OUT=261) on INTER=512 fast path (TOPK<=16)
    for (nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE, 0..) |row, idx| {
        try arena.reset();
        try runBf16MoeS2Case(alloc, &ctx, &arena, row.id, row, 1, 261, 512, 4, 6, 1000 + idx * 10);
        try arena.reset();
        try runBf16MoeS2Case(alloc, &ctx, &arena, row.id, row, 4, 261, 512, 4, 6, 2000 + idx * 10);
    }

    // 1c. S2 general K-loop (INTER=768 != 512, TOPK=4 <= 16), exact TOPK=16 SMEM boundary, and TOPK>16 fallback (TOPK=20)
    try arena.reset();
    try runBf16MoeS2Case(alloc, &ctx, &arena, "bf16_moe_s2_general_inter768", nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[0], 2, 261, 768, 4, 6, 3100);
    try arena.reset();
    try runBf16MoeS2Case(alloc, &ctx, &arena, "bf16_moe_s2_topk16_boundary", nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[0], 2, 261, 512, 16, 20, 3150);
    try arena.reset();
    try runBf16MoeS2Case(alloc, &ctx, &arena, "bf16_moe_s2_topk20_fallback", nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[6], 2, 261, 256, 20, 24, 3200);

    // 1d. Fail-closed FnConstants.none refusal
    try expectFcNoneFailsClosed(&ctx, gen.nax_bf16_moe_dec_s1_u32_metal_fn, gen.nax_bf16_moe_dec_s1_u32_metal_msl, gen.nax_bf16_moe_dec_s1_u32_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.nax_bf16_moe_dec_s2_plain_u32_f32_metal_fn, gen.nax_bf16_moe_dec_s2_plain_u32_f32_metal_msl, gen.nax_bf16_moe_dec_s2_plain_u32_f32_metal_math_mode);

    // 1e. Real compiled kernel-code mutants (flip SiLU exp sign in S1, flip fma score sign in S2)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const x = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const w = try allocZero(&arena, &.{ 4, 512, 512 }, .bfloat16);
        const inds = try allocZero(&arena, &.{ 2, 4 }, .uint32);
        const act_ok = try allocSentinel(&arena, &.{ 8, 256 }, .bfloat16, 0xA5);
        const act_mut = try allocSentinel(&arena, &.{ 8, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(x, 4100, 0.5);
        fillBf16Rand(w, 4101, 0.25);
        fillExpertInds(inds, 4, 4102);

        const sp: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{
            .x = x,
            .w = w,
            .inds = inds,
            .act = act_ok,
            .num_experts = 4,
            .inter = 256,
            .topk = 4,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: nax_bf16.bf16_moe_decode.S1SwigluSpec) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS1Swiglu(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(0, 512);
        try fc.putInt32(1, 256);
        try fc.putInt32(2, 4);
        const mut_pso = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            nax_bf16.bf16_moe_decode.S1_GRAPH_TABLE[0].bundle,
            &fc,
            "metal::exp(-g)",
            "metal::exp(g)",
        );
        var sp_mut = sp;
        sp_mut.act = act_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: nax_bf16.bf16_moe_decode.S1SwigluSpec) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS1SwigluWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("bf16_moe_s1_code_mutant", act_ok, act_mut);
    }
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const act = try allocZero(&arena, &.{ 8, 512 }, .bfloat16);
        const w_dn = try allocZero(&arena, &.{ 4, 256, 512 }, .bfloat16);
        const inds = try allocZero(&arena, &.{8}, .uint32);
        const scores = try allocZero(&arena, &.{8}, .float32);
        const out_ok = try allocSentinel(&arena, &.{ 2, 256 }, .bfloat16, 0xA5);
        const out_mut = try allocSentinel(&arena, &.{ 2, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(act, 4200, 0.5);
        fillBf16Rand(w_dn, 4201, 0.25);
        fillExpertInds(inds, 4, 4202);
        fillF32Rand(scores, 4203, 0.8);

        const sp: nax_bf16.bf16_moe_decode.S2WsumSpec = .{
            .act = act,
            .w_dn = w_dn,
            .inds = inds,
            .scores = scores,
            .out = out_ok,
            .num_experts = 4,
            .topk = 4,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: nax_bf16.bf16_moe_decode.S2WsumSpec) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2Wsum(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(3, 256);
        try fc.putInt32(4, 512);
        try fc.putInt32(5, 4);
        const mut_pso = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[0].bundle,
            &fc,
            "metal::fma(expert_total, sc_tg[t], tok_acc)",
            "metal::fma(expert_total, -sc_tg[t], tok_acc)",
        );
        var sp_mut = sp;
        sp_mut.out = out_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: nax_bf16.bf16_moe_decode.S2WsumSpec) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2WsumWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("bf16_moe_s2_code_mutant", out_ok, out_mut);
    }
}

// ============================================================================
// 2. PLE Extended Modes (`src/qwen4/ple.metal`, ALL 26 graphs + kernel mutants)
// ============================================================================

fn expectMappedRowsBitExact(label: []const u8, a: qs.Tensor, b: qs.Tensor, row_bytes: usize, total_rows: usize, mapped: []const i32, sent_a: u8, sent_b: u8) !void {
    const pa: [*]const u8 = @ptrCast(a.hostPtr().?);
    const pb: [*]const u8 = @ptrCast(b.hostPtr().?);
    for (0..total_rows) |r| {
        var is_mapped = false;
        for (mapped) |mr| {
            if (@as(usize, @intCast(mr)) == r) {
                is_mapped = true;
                break;
            }
        }
        const sa = pa[r * row_bytes .. (r + 1) * row_bytes];
        const sb = pb[r * row_bytes .. (r + 1) * row_bytes];
        if (is_mapped) {
            if (!std.mem.eql(u8, sa, sb)) {
                std.debug.print("BIT-EXACT MISMATCH [{s}] mapped row {d}\n", .{ label, r });
                return error.ParityMismatch;
            }
        } else {
            for (sa) |v| if (v != sent_a) return error.UnexpectedWriteToUnmappedRow;
            for (sb) |v| if (v != sent_b) return error.UnexpectedWriteToUnmappedRow;
        }
    }
}

test "gpu-pkg-e-parity: 2 ple_ext ALL 26 graphs (modes 1/2/3/4/6) + ROW_MAP + kernel mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 2a. ALL 2 Mode 1 Unjoined GateNorm graphs (`c1` H=512 & H=2048, `c2` H=3072 & H=4096), M=1 and M=4
    for (hc.ple_ext.GN_SEP_TABLE, 0..) |row, idx| {
        const test_h: u32 = if (row.c_blk == 1) 512 else 3072;
        for ([_]u32{ 1, 4 }) |m_rows| {
            try arena.reset();
            const hc_cnt: u32 = 4;
            const c_tot = hc_cnt * test_h;
            const key_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const val_in = try allocZero(&arena, &.{ m_rows, test_h }, .bfloat16);
            const stream_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const nk = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nq = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nc = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const gv_v1 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const gvn_v1 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const gv_v2 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const gvn_v2 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const sd: u64 = 5000 + idx * 100 + m_rows;
            fillBf16Rand(key_in, sd, 0.5);
            fillBf16Rand(val_in, sd + 1, 0.5);
            fillBf16Rand(stream_in, sd + 2, 0.5);
            fillBf16Rand(nk, sd + 3, 0.3);
            fillBf16Rand(nq, sd + 4, 0.3);
            fillBf16Rand(nc, sd + 5, 0.3);
            fillSentinel(gv_v1, 0xA5);
            fillSentinel(gvn_v1, 0xA5);
            fillSentinel(gv_v2, 0x5A);
            fillSentinel(gvn_v2, 0x5A);

            // v1 launch grid from src/qwen4/ple.zig:270: (hc * 256, m_rows, 1), TG=(256,1,1)
            const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
            const v1_ins = [_]qs.Tensor{ key_in, val_in, stream_in, nk, nq, nc };
            const v1_outs = [_]qs.Tensor{ gv_v1, gvn_v1 };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "HC", .value = .{ .int = @intCast(hc_cnt) } },
                .{ .name = "HIDDEN", .value = .{ .int = @intCast(test_h) } },
                .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
            };
            var c1 = try compileV1(alloc, &ctx, "v1_ple_gn_sep", &.{ "key_in", "val_in", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "gv", "gvn" }, "#define PLE_MODE 1\n#define HAS_JOINED 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });

            const sp: hc.ple_ext.PleGateNormUnjoinedSpec = .{
                .key_in = key_in,
                .val_in = val_in,
                .stream_in = stream_in,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .gv = gv_v2,
                .gvn = gvn_v2,
                .hc = hc_cnt,
                .hidden = test_h,
                .eps = 1e-6,
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                    _ = try hc.ple_ext.encodePleGateNormUnjoined(c.dev, &c.pipelines, enc, s);
                }
            }.go, .{ &ctx, sp });
            try expectBitExact(row.id, gv_v1, gv_v2);
            try expectBitExact(row.id, gvn_v1, gvn_v2);
        }
    }

    // 2b. ALL 4 Mode 3 V2 GateNorm graphs (`nw`/`wr` x `c1`/`c2`), M=1 and M=4
    for (hc.ple_ext.GN_V2_TABLE, 0..) |row, idx| {
        const test_h: u32 = if (row.c_blk == 1) 2048 else 4096;
        for ([_]u32{ 1, 4 }) |m_rows| {
            try arena.reset();
            const hc_cnt: u32 = 4;
            const c_tot = hc_cnt * test_h;
            const j_out = try allocZero(&arena, &.{ m_rows, (hc_cnt + 1) * test_h }, .bfloat16);
            const stream_in = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const nk = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nq = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const nc = try allocZero(&arena, &.{ hc_cnt, test_h }, .bfloat16);
            const sgv_v1 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const gvn_v1 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const sgv_v2 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const gvn_v2 = try allocZero(&arena, &.{ m_rows, c_tot }, .bfloat16);
            const sd: u64 = 5500 + idx * 100 + m_rows;
            fillBf16Rand(j_out, sd, 0.5);
            fillBf16Rand(stream_in, sd + 1, 0.5);
            fillBf16Rand(nk, sd + 2, 0.3);
            fillBf16Rand(nq, sd + 3, 0.3);
            fillBf16Rand(nc, sd + 4, 0.3);
            fillSentinel(sgv_v1, 0xA5);
            fillSentinel(gvn_v1, 0xA5);
            fillSentinel(sgv_v2, 0x5A);
            fillSentinel(gvn_v2, 0x5A);

            const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
            const v1_outs = [_]qs.Tensor{ sgv_v1, gvn_v1 };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "HC", .value = .{ .int = @intCast(hc_cnt) } },
                .{ .name = "HIDDEN", .value = .{ .int = @intCast(test_h) } },
                .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
            };
            // v1 launch grid from src/qwen4/ple.zig:592: (hc * 256, m_rows, 1), TG=(256,1,1)
            var po_opt: ?qs.Tensor = null;
            var pi_opt: ?qs.Tensor = null;
            if (row.has_write) {
                const po = try allocZero(&arena, &.{ m_rows, test_h }, .bfloat16);
                const pi = try allocZero(&arena, &.{ m_rows, hc_cnt }, .bfloat16);
                fillBf16Rand(po, sd + 5, 0.4);
                fillBf16Rand(pi, sd + 6, 0.4);
                po_opt = po;
                pi_opt = pi;
                const v1_ins = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc, po, pi };
                var c3 = try compileV1(alloc, &ctx, "v1_ple_gn_v2_wr", &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "prev_out", "prev_inj" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 1\n", v1_ple, &v1_ins, &v1_outs, &targs);
                defer c3.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c3, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });
            } else {
                const v1_ins = [_]qs.Tensor{ j_out, stream_in, nk, nq, nc };
                var c3 = try compileV1(alloc, &ctx, "v1_ple_gn_v2_nw", &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
                defer c3.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c3, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });
            }
            const sp: hc.ple_ext.PleGateNormV2Spec = .{
                .j_out = j_out,
                .stream_in = stream_in,
                .norm_key = nk,
                .norm_query = nq,
                .norm_conv = nc,
                .prev_out = po_opt,
                .prev_inj = pi_opt,
                .stream_gv = sgv_v2,
                .gvn = gvn_v2,
                .hc = hc_cnt,
                .hidden = test_h,
                .eps = 1e-6,
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormV2Spec) !void {
                    _ = try hc.ple_ext.encodePleGateNormV2(c.dev, &c.pipelines, enc, s);
                }
            }.go, .{ &ctx, sp });
            try expectBitExact(row.id, sgv_v1, sgv_v2);
            try expectBitExact(row.id, gvn_v1, gvn_v2);
        }
    }

    // 2c. ALL 8 Mode 2 Out-Only / ROW_MAP / FORK_TREE graphs (with real ROW_MAP define & state_cap > batch!)
    for (hc.ple_ext.C2_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 3;
        const state_cap: u32 = if (row.has_map) 5 else batch;
        const seq_len: u32 = if (row.has_fork) 4 else 5;
        const c_tot: u32 = 1028; // non-multiple of 1024 to test channel tail!
        const k_size: u32 = if (idx % 2 == 0) 4 else 6; // test both K=4 and K=6!
        const dilation: u32 = 2;
        const state_len: u32 = (k_size - 1) * dilation;
        const sd: u64 = 6000 + idx * 50;

        const prev_s = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const gv = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const st = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const cw = try allocZero(&arena, &.{ c_tot, k_size }, .bfloat16);
        const rm = try allocZero(&arena, &.{batch}, .int32);
        const lm = try allocZero(&arena, &.{batch}, .int32);
        const out_v1 = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const out_v2 = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        fillBf16Rand(prev_s, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        fillBf16Rand(gv, sd + 2, 0.5);
        fillBf16Rand(st, sd + 3, 0.5);
        fillBf16Rand(cw, sd + 4, 0.4);
        rm.hostSlice(i32).?[0] = 4;
        rm.hostSlice(i32).?[1] = 1;
        rm.hostSlice(i32).?[2] = 3;
        lm.hostSlice(i32).?[0] = 0;
        lm.hostSlice(i32).?[1] = 1;
        lm.hostSlice(i32).?[2] = 2;
        fillSentinel(out_v1, 0xA5);
        fillSentinel(out_v2, 0x5A);

        // v1 defines from src/qwen4/ple.zig:111-118: ROW_MAP (NOT HAS_ROW_MAP!), SKIP_NEW_STATE 1, FORK_TREE
        const hdr = try std.fmt.allocPrint(
            alloc,
            "#define PLE_MODE 2\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define SKIP_NEW_STATE 1\n#define FORK_TREE {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.has_fork) },
        );
        defer alloc.free(hdr);
        var in_names_buf: [7][]const u8 = undefined;
        var in_t_buf: [7]qs.Tensor = undefined;
        var ni: usize = 0;
        in_names_buf[ni] = "prev_state";
        in_t_buf[ni] = if (row.has_prev) prev_s else gvn;
        ni += 1;
        in_names_buf[ni] = "gvn";
        in_t_buf[ni] = gvn;
        ni += 1;
        in_names_buf[ni] = "gv";
        in_t_buf[ni] = gv;
        ni += 1;
        in_names_buf[ni] = "stream_in";
        in_t_buf[ni] = st;
        ni += 1;
        in_names_buf[ni] = "conv_w";
        in_t_buf[ni] = cw;
        ni += 1;
        if (row.has_map) {
            in_names_buf[ni] = "row_map";
            in_t_buf[ni] = rm;
            ni += 1;
        }
        if (row.has_fork) {
            in_names_buf[ni] = "lane_modes";
            in_t_buf[ni] = lm;
            ni += 1;
        }

        // v1 launch grid from src/qwen4/ple.zig:462: (ceil((c_tot/4)/256)*256, seq_len, batch), TG=(256,1,1)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const v1_outs = [_]qs.Tensor{out_v1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(k_size) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(dilation) } },
        };
        var c2 = try compileV1(alloc, &ctx, row.id, in_names_buf[0..ni], &.{"out"}, hdr, v1_ple, in_t_buf[0..ni], &v1_outs, &targs);
        defer c2.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c2, in_t_buf[0..ni], &v1_outs, [3]u32{ n_tg_x * 256, seq_len, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleDilatedConvOutOnlySpec = .{
            .prev_state = if (row.has_prev) prev_s else null,
            .gvn = gvn,
            .gv = gv,
            .stream_in = st,
            .conv_w = cw,
            .row_map = if (row.has_map) rm else null,
            .lane_modes = if (row.has_fork) lm else null,
            .out = out_v2,
            .k_size = k_size,
            .dilation = dilation,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvOutOnlySpec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnly(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(row.id, out_v1, out_v2);
    }

    // 2d. ALL 4 Mode 4 V2 DilatedConv graphs (`np`/`p` x `k4`/`k8`, exercising exact K_SIZE=8 max)
    for (hc.ple_ext.C4_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 2;
        const k_size: u32 = if (row.k_max == 4) 4 else 8;
        const dilation: u32 = 3;
        const state_len: u32 = (k_size - 1) * dilation;
        const seq_len: u32 = state_len + 40; // spans > 1 T_TILE=32
        const c_tot: u32 = 1028; // channel tail
        const sd: u64 = 6500 + idx * 50;

        const prev_s = try allocZero(&arena, &.{ batch, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const cw = try allocZero(&arena, &.{ c_tot, k_size }, .bfloat16);
        const out_v1 = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const ns_v1 = try allocZero(&arena, &.{ batch, state_len, c_tot }, .bfloat16);
        const out_v2 = try allocZero(&arena, &.{ batch, seq_len, c_tot }, .bfloat16);
        const ns_v2 = try allocZero(&arena, &.{ batch, state_len, c_tot }, .bfloat16);
        fillBf16Rand(prev_s, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        fillBf16Rand(sgv, sd + 2, 0.5);
        fillBf16Rand(cw, sd + 3, 0.4);
        fillSentinel(out_v1, 0xA5);
        fillSentinel(ns_v1, 0xA5);
        fillSentinel(out_v2, 0x5A);
        fillSentinel(ns_v2, 0x5A);

        // v1 launch grid from src/qwen4/ple.zig:766: (ceil((c_tot/4)/256)*256, dilation*ceil(seq_len/(32*dilation)), batch)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const n_blk = (seq_len + 32 * dilation - 1) / (32 * dilation);
        const v1_ins = [_]qs.Tensor{ if (row.has_prev) prev_s else gvn, gvn, sgv, cw };
        const v1_outs = [_]qs.Tensor{ out_v1, ns_v1 };
        const hdr = if (row.has_prev) "#define PLE_MODE 4\n#define HAS_PREV 1\n" else "#define PLE_MODE 4\n#define HAS_PREV 0\n";
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
            .{ .name = "K_SIZE", .value = .{ .int = @intCast(k_size) } },
            .{ .name = "DILATION", .value = .{ .int = @intCast(dilation) } },
        };
        var c4 = try compileV1(alloc, &ctx, row.id, &.{ "prev_state", "gvn", "stream_gv", "conv_w" }, &.{ "out", "new_state" }, hdr, v1_ple, &v1_ins, &v1_outs, &targs);
        defer c4.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c4, &v1_ins, &v1_outs, [3]u32{ n_tg_x * 256, dilation * n_blk, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleDilatedConvV2Spec = .{
            .prev_state = if (row.has_prev) prev_s else null,
            .gvn = gvn,
            .stream_gv = sgv,
            .conv_w = cw,
            .out = out_v2,
            .new_state = ns_v2,
            .k_size = k_size,
            .dilation = dilation,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(row.id, out_v1, out_v2);
        try expectBitExact(row.id, ns_v1, ns_v2);
    }

    // 2e. ALL 8 Mode 6 CommitBatch graphs (`np`/`p` x `nm`/`m` x `lin`/`pack`, with real ROW_MAP & state_cap > batch!)
    for (hc.ple_ext.C6_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 3;
        const state_cap: u32 = if (row.has_map) 5 else batch;
        const w_len: u32 = 4;
        const state_len: u32 = 9;
        const c_tot: u32 = 1028; // channel tail
        const sd: u64 = 7000 + idx * 50;

        const prev_c = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ batch, w_len, c_tot }, .bfloat16);
        const pl = try allocZero(&arena, &.{batch}, .int32);
        const rm = try allocZero(&arena, &.{batch}, .int32);
        const nc_v1 = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        const nc_v2 = try allocZero(&arena, &.{ state_cap, state_len, c_tot }, .bfloat16);
        fillBf16Rand(prev_c, sd, 0.5);
        fillBf16Rand(gvn, sd + 1, 0.5);
        if (row.path_pack) {
            pl.hostSlice(i32).?[0] = 2 | (0 << 4) | (3 << 6);
            pl.hostSlice(i32).?[1] = 3 | (1 << 4) | (2 << 6) | (0 << 8);
            pl.hostSlice(i32).?[2] = 1 | (2 << 4);
        } else {
            pl.hostSlice(i32).?[0] = 2;
            pl.hostSlice(i32).?[1] = 4;
            pl.hostSlice(i32).?[2] = 0;
        }
        const map_vals = [_]i32{ 4, 1, 3 };
        rm.hostSlice(i32).?[0] = map_vals[0];
        rm.hostSlice(i32).?[1] = map_vals[1];
        rm.hostSlice(i32).?[2] = map_vals[2];
        fillSentinel(nc_v1, 0xA5);
        fillSentinel(nc_v2, 0x5A);

        // v1 defines from src/qwen4/ple.zig:141-148: ROW_MAP (NOT HAS_ROW_MAP!), HAS_PREV, PATH_PACK
        const hdr = try std.fmt.allocPrint(
            alloc,
            "#define PLE_MODE 6\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define PATH_PACK {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.path_pack) },
        );
        defer alloc.free(hdr);
        const v1_ins3 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl };
        const v1_ins4 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl, rm };
        const v1_outs = [_]qs.Tensor{nc_v1};
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
        };
        // v1 launch grid from src/qwen4/ple.zig:595: (ceil((c_tot/4)/256)*256, state_len, batch), TG=(256,1,1)
        var c6 = if (row.has_map)
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens", "row_map" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins4, &v1_outs, &targs)
        else
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins3, &v1_outs, &targs);
        defer c6.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c6, if (row.has_map) &v1_ins4 else &v1_ins3, &v1_outs, [3]u32{ n_tg_x * 256, state_len, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleCommitBatchSpec = .{
            .prev_conv = if (row.has_prev) prev_c else null,
            .gvn = gvn,
            .path_lens = pl,
            .row_map = if (row.has_map) rm else null,
            .next_conv = nc_v2,
            .path_pack = row.path_pack,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleCommitBatchSpec) !void {
                _ = try hc.ple_ext.encodePleCommitBatch(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        if (row.has_map) {
            try expectMappedRowsBitExact(row.id, nc_v1, nc_v2, @as(usize, state_len) * @as(usize, c_tot) * 2, state_cap, &map_vals, 0xA5, 0x5A);
        } else {
            try expectBitExact(row.id, nc_v1, nc_v2);
        }
    }

    // 2f. Fail-closed FnConstants.none refusal + real compiled kernel-code mutant on PLE GateNorm
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_gn_unjoined_c1_metal_fn, gen.ple_ext_gn_unjoined_c1_metal_msl, gen.ple_ext_gn_unjoined_c1_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.ple_ext_c2_np_nm_lin_metal_fn, gen.ple_ext_c2_np_nm_lin_metal_msl, gen.ple_ext_c2_np_nm_lin_metal_math_mode);
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        const key_in = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const val_in = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const st_in = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const nk = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const nq = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const nc = try allocZero(&arena, &.{ 4, 512 }, .bfloat16);
        const gv_ok = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0xA5);
        const gvn_ok = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0xA5);
        const gv_mut = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0x5A);
        const gvn_mut = try allocSentinel(&arena, &.{ 2, 4 * 512 }, .bfloat16, 0x5A);
        fillBf16Rand(key_in, 7900, 0.5);
        fillBf16Rand(val_in, 7901, 0.5);
        fillBf16Rand(st_in, 7902, 0.5);
        fillBf16Rand(nk, 7903, 0.3);
        fillBf16Rand(nq, 7904, 0.3);
        fillBf16Rand(nc, 7905, 0.3);

        const sp_ok: hc.ple_ext.PleGateNormUnjoinedSpec = .{
            .key_in = key_in,
            .val_in = val_in,
            .stream_in = st_in,
            .norm_key = nk,
            .norm_query = nq,
            .norm_conv = nc,
            .gv = gv_ok,
            .gvn = gvn_ok,
            .hc = 4,
            .hidden = 512,
            .eps = 1e-6,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                _ = try hc.ple_ext.encodePleGateNormUnjoined(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_ok });

        var fc: qs.FnConstants = .{};
        try fc.putInt32(0, 4);
        try fc.putInt32(1, 512);
        try fc.putUint32(2, @bitCast(@as(f32, 1e-6)));
        const mut_pso = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            hc.ple_ext.GN_SEP_TABLE[0].bundle,
            &fc,
            "metal::exp(-g_signed)",
            "metal::exp(g_signed)",
        );
        var sp_mut = sp_ok;
        sp_mut.gv = gv_mut;
        sp_mut.gvn = gvn_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleGateNormUnjoinedSpec) !void {
                _ = try hc.ple_ext.encodePleGateNormUnjoinedWithPso(enc, pso, s);
            }
        }.go, .{ mut_pso, sp_mut });
        try expectNotEqualBytes("ple_gn_code_mutant", gv_ok, gv_mut);

        // Mutant 2: PleDilatedConvV2Core (`C4_TABLE[0]`) negate conv accumulator before SiLU+add
        try arena.reset();
        const gvn_c = try allocZero(&arena, &.{ 2, 16, 512 }, .bfloat16);
        const sgv_c = try allocZero(&arena, &.{ 2, 16, 512 }, .bfloat16);
        const cw_c = try allocZero(&arena, &.{ 512, 4 }, .bfloat16);
        const out_c_ok = try allocSentinel(&arena, &.{ 2, 16, 512 }, .bfloat16, 0xA5);
        const ns_c_ok = try allocSentinel(&arena, &.{ 2, 9, 512 }, .bfloat16, 0xA5);
        const out_c_mut = try allocSentinel(&arena, &.{ 2, 16, 512 }, .bfloat16, 0x5A);
        const ns_c_mut = try allocSentinel(&arena, &.{ 2, 9, 512 }, .bfloat16, 0x5A);
        fillBf16Rand(gvn_c, 7950, 0.5);
        fillBf16Rand(sgv_c, 7951, 0.5);
        fillBf16Rand(cw_c, 7952, 0.4);
        const sp_c4: hc.ple_ext.PleDilatedConvV2Spec = .{
            .prev_state = null,
            .gvn = gvn_c,
            .stream_gv = sgv_c,
            .conv_w = cw_c,
            .out = out_c_ok,
            .new_state = ns_c_ok,
            .k_size = 4,
            .dilation = 3,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_c4 });
        var fc_c4: qs.FnConstants = .{};
        try fc_c4.putInt32(3, 512);
        try fc_c4.putInt32(4, 9);
        try fc_c4.putInt32(5, 4);
        try fc_c4.putInt32(6, 3);
        const mut_c4_pso = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            hc.ple_ext.C4_TABLE[0].bundle,
            &fc_c4,
            "ple_silu_add4(acc, sgv4)",
            "ple_silu_add4(-acc, sgv4)",
        );
        var sp_c4_mut = sp_c4;
        sp_c4_mut.out = out_c_mut;
        sp_c4_mut.new_state = ns_c_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: hc.ple_ext.PleDilatedConvV2Spec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvV2WithPso(enc, pso, s);
            }
        }.go, .{ mut_c4_pso, sp_c4_mut });
        try expectNotEqualBytes("ple_conv_v2_code_mutant", out_c_ok, out_c_mut);
    }
}

// ============================================================================
// 3. Quant (`rq.metal`, `hint8_nax_narrow` NARROW_OP 2, `w8a8_quant.metal`,
//    `hint8_gemv.metal` STEP 1: ALL 52 new + 3 existing ROT_GEN graphs + mutants)
// ============================================================================

fn fillSignTable(t: qs.Tensor) void {
    const s = t.hostSlice(f32).?;
    for (s, 0..) |*v, k| {
        v.* = if (sign_lut.splitmixSignBit(@intCast(k)) == 0) 1.0 else -1.0;
    }
}

fn runSmallMRfCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    x_dt: qs.DType,
    m: u32,
    k: u32,
    seed: u64,
) !void {
    const x = try allocZero(arena, &.{ m, k }, x_dt);
    const q1 = try allocSentinel(arena, &.{ m, k }, .int8, 0xA5);
    const s1 = try allocSentinel(arena, &.{m}, .float32, 0xA5);
    const q2 = try allocSentinel(arena, &.{ m, k }, .int8, 0x5A);
    const s2 = try allocSentinel(arena, &.{m}, .float32, 0x5A);
    fillFloatByDType(x, seed, 2.0);

    const nb = k / 256;
    const nsg_q: u32 = if (nb <= 16) nb else 16;
    const v1_ins = [_]qs.Tensor{x};
    const v1_outs = [_]qs.Tensor{ q1, s1 };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = @intCast(k) } },
        .{ .name = "NSG_Q", .value = .{ .int = @intCast(nsg_q) } },
    };
    // Exact v1 defines & grid (`src/w8a8/hint8_gemv.zig:354,777-778`):
    // grid = (M * NSG_Q * 32, 1, 1), tg = (NSG_Q * 32, 1, 1).
    const hdr = if (x_dt == .float32) "#define NARROW_OP 2\n#define IS_BLOCK 0\n#define IN_F32 1\n" else "#define NARROW_OP 2\n#define IS_BLOCK 0\n#define IN_F32 0\n";
    var c1 = try compileV1(alloc, ctx, label, &.{"x"}, &.{ "xq", "xs" }, hdr, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &targs);
    defer c1.deinit(alloc);
    try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, [3]u32{ m * nsg_q * 32, 1, 1 }, [3]u32{ nsg_q * 32, 1, 1 } });

    const sp: quant.QuantSmallMRfSpec = .{ .x = x, .q = q2, .s = s2 };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantSmallMRfSpec) !void {
            _ = try quant.encodeQuantSmallMRf(c.dev, &c.pipelines, enc, s);
        }
    }.go, .{ ctx, sp });

    try expectBitExact(label, q1, q2);
    try expectBitExact(label, s1, s2);
}

fn runSmallMB256Case(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    x_dt: qs.DType,
    m: u32,
    k: u32,
    seed: u64,
) !void {
    const nb = k / 256;
    const x = try allocZero(arena, &.{ m, k }, x_dt);
    const q1 = try allocSentinel(arena, &.{ m, k }, .int8, 0xA5);
    const s1 = try allocSentinel(arena, &.{ m, nb }, .float32, 0xA5);
    const q2 = try allocSentinel(arena, &.{ m, k }, .int8, 0x5A);
    const s2 = try allocSentinel(arena, &.{ m, nb }, .float32, 0x5A);
    fillFloatByDType(x, seed, 2.0);

    const v1_ins = [_]qs.Tensor{x};
    const v1_outs = [_]qs.Tensor{ q1, s1 };
    // Exact v1 defines & grid (`src/w8a8/hint8_gemv.zig:354,777-778`):
    // grid = (nb * 32, M, 1), tg = (32, 1, 1).
    const hdr = if (x_dt == .float32) "#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 1\n" else "#define NARROW_OP 2\n#define IS_BLOCK 1\n#define IN_F32 0\n";
    var c1 = try compileV1(alloc, ctx, label, &.{"x"}, &.{ "xq", "xs" }, hdr, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &.{});
    defer c1.deinit(alloc);
    try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, [3]u32{ nb * 32, m, 1 }, [3]u32{ 32, 1, 1 } });

    const sp: quant.QuantSmallMB256GenericSpec = .{ .x = x, .q = q2, .s = s2 };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantSmallMB256GenericSpec) !void {
            _ = try quant.encodeQuantSmallMB256Generic(c.dev, &c.pipelines, enc, s);
        }
    }.go, .{ ctx, sp });

    try expectBitExact(label, q1, q2);
    try expectBitExact(label, s1, s2);
}

fn runQuantGenCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    x_dt: qs.DType,
    rot_dt: ?qs.DType,
    m: u32,
    k: u32,
    h_val: u32,
    b_val: u32,
    fast_mode: u8,
    seed: u64,
) !void {
    const x = try allocZero(arena, &.{ m, k }, x_dt);
    const sgn = try allocZero(arena, &.{k}, .float32);
    const q1 = try allocSentinel(arena, &.{ m, k }, .int8, 0xA5);
    const q2 = try allocSentinel(arena, &.{ m, k }, .int8, 0x5A);
    const s1 = if (b_val == 0) try allocSentinel(arena, &.{m}, .float32, 0xA5) else try allocSentinel(arena, &.{ k / b_val, m }, .float32, 0xA5);
    const s2 = if (b_val == 0) try allocSentinel(arena, &.{m}, .float32, 0x5A) else try allocSentinel(arena, &.{ k / b_val, m }, .float32, 0x5A);
    const r1: ?qs.Tensor = if (rot_dt) |rd| try allocSentinel(arena, &.{ m, k }, rd, 0xA5) else null;
    const r2: ?qs.Tensor = if (rot_dt) |rd| try allocSentinel(arena, &.{ m, k }, rd, 0x5A) else null;
    fillFloatByDType(x, seed, 2.0);
    fillSignTable(sgn);

    const sg0: u32 = if (h_val > 32) h_val else 32;
    const sg: u32 = if (b_val > sg0) b_val else sg0;
    const nseg: u32 = k / sg;
    // Exact v1 grid (`src/root.zig:825-830,898-903`):
    const grid_x: u32 = switch (fast_mode) {
        2 => ((m + 3) / 4) * 256,
        1 => ((m + 7) / 8) * 256,
        else => m * 256,
    };
    const grid_y: u32 = if (b_val > 0) (nseg + 7) / 8 else 1;
    const invb: u32 = v1InvSqrtBits(h_val);
    const v1_ins = [_]qs.Tensor{ x, sgn };

    var hdr_buf: [96]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "#define QUANT_FAST {d}\n#define EMIT_ROT {d}\n", .{ fast_mode, @intFromBool(rot_dt != null) });

    if (rot_dt) |rd| {
        const v1_outs = [_]qs.Tensor{ q1, s1, r1.? };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "K", .value = .{ .int = @intCast(k) } },
            .{ .name = "H", .value = .{ .int = @intCast(h_val) } },
            .{ .name = "B", .value = .{ .int = @intCast(b_val) } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(invb)) } },
            .{ .name = "ROT_T", .value = .{ .dtype = rd } },
        };
        var c1 = try compileV1(alloc, ctx, label, &.{ "x", "sgn" }, &.{ "q", "s", "x_rot" }, hdr, v1_w8a8_quant, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, [3]u32{ grid_x, grid_y, 1 }, [3]u32{ 256, 1, 1 } });
    } else {
        const v1_outs = [_]qs.Tensor{ q1, s1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "K", .value = .{ .int = @intCast(k) } },
            .{ .name = "H", .value = .{ .int = @intCast(h_val) } },
            .{ .name = "B", .value = .{ .int = @intCast(b_val) } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(invb)) } },
        };
        var c1 = try compileV1(alloc, ctx, label, &.{ "x", "sgn" }, &.{ "q", "s" }, hdr, v1_w8a8_quant, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, [3]u32{ grid_x, grid_y, 1 }, [3]u32{ 256, 1, 1 } });
    }

    const sp: quant.QuantGenSpec = .{
        .x = x,
        .sgn = sgn,
        .q = q2,
        .s = s2,
        .x_rot = r2,
        .meta = .{ .h_val = h_val, .b_val = b_val, .fast_mode = fast_mode },
    };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantGenSpec) !void {
            _ = try quant.encodeQuantGeneral(c.dev, &c.pipelines, enc, s);
        }
    }.go, .{ ctx, sp });

    try expectBitExact(label, q1, q2);
    try expectBitExact(label, s1, s2);
    if (r1 != null) try expectBitExact(label, r1.?, r2.?);
}

fn runRotGenCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    x_dt: qs.DType,
    out_dt: qs.DType,
    h_blk: u32,
    m: u32,
    k: u32,
    seed: u64,
) !void {
    const x = try allocZero(arena, &.{ m, k }, x_dt);
    const xr1 = try allocSentinel(arena, &.{ m, k }, out_dt, 0xA5);
    const xr2 = try allocSentinel(arena, &.{ m, k }, out_dt, 0x5A);
    fillFloatByDType(x, seed, 2.0);

    const nb = k / h_blk;
    const invb = v1InvSqrtBits(h_blk);
    const v1_ins = [_]qs.Tensor{x};
    const v1_outs = [_]qs.Tensor{xr1};
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "H_BLK", .value = .{ .int = @intCast(h_blk) } },
        .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(invb)) } },
        .{ .name = "OT", .value = .{ .dtype = out_dt } },
    };
    // Exact v1 grid (`src/w8a8/hint8_gemv.zig:523`): (ceil(nb / 4) * 128, M, 1), tg (128, 1, 1).
    var c1 = try compileV1(alloc, ctx, label, &.{"x"}, &.{"x_rot"}, "#define HINT8_STEP 1\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
    defer c1.deinit(alloc);
    try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((nb + 3) / 4) * 128, m, 1 }, [3]u32{ 128, 1, 1 } });

    const sp: quant.Hint8RotGeneralSpec = .{ .x = x, .x_rot = xr2, .h_blk = h_blk };
    try runOne(ctx, struct {
        fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.Hint8RotGeneralSpec) !void {
            _ = try quant.encodeHint8RotGeneral(c.dev, &c.pipelines, enc, s);
        }
    }.go, .{ ctx, sp });

    try expectBitExact(label, xr1, xr2);
}

test "gpu-pkg-e-parity: family 3 (quant: SmallMRf, SmallMB256, QuantGeneral, Hint8RotGeneral)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    // Fail-closed FnConstants.none for FC-specialized quant cores
    try expectFcNoneFailsClosed(&ctx, gen.quant_smallm_rf_bf16_metal_fn, gen.quant_smallm_rf_bf16_metal_msl, gen.quant_smallm_rf_bf16_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.quant_gen_bf16_rr8_metal_fn, gen.quant_gen_bf16_rr8_metal_msl, gen.quant_gen_bf16_rr8_metal_math_mode);

    // 3a. Direct `src/w8a8/rq.metal` reference parity against `QuantSmallMRfCore` (M=3, K=1024)
    {
        try arena.reset();
        const M: u32 = 3;
        const K: u32 = 1024;
        const nb = K / 256;
        const x = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const q_rq = try allocSentinel(&arena, &.{ M, K }, .int8, 0xA5);
        const s_rq = try allocSentinel(&arena, &.{M}, .float32, 0xA5);
        const q_v2 = try allocSentinel(&arena, &.{ M, K }, .int8, 0x5A);
        const s_v2 = try allocSentinel(&arena, &.{M}, .float32, 0x5A);
        fillBf16Rand(x, 3001, 2.0);

        const rq_body =
            \\const uint m = threadgroup_position_in_grid.x;
            \\const uint sg = simdgroup_index_in_threadgroup;
            \\const uint lane = thread_index_in_simdgroup;
            \\const uint col = sg * 256u + lane * 8u;
            \\float v[8];
            \\for (uint r = 0u; r < 8u; ++r) v[r] = float(x[size_t(m) * size_t(K) + size_t(col + r)]) * msv_rq_sign(col + r);
            \\float am = msv_rq_rotate(v, lane);
            \\threadgroup float tg_max[4];
            \\float amax = msv_rq_row_amax(am, tg_max, sg, lane, 4u);
            \\float sc = msv_rq_scale(amax);
            \\msv_rq_store(v, sc, q + size_t(m) * size_t(K) + size_t(col));
            \\if (sg == 0u && lane == 0u) s[m] = sc;
        ;
        const v1_ins = [_]qs.Tensor{x};
        const v1_outs = [_]qs.Tensor{ q_rq, s_rq };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{.{ .name = "K", .value = .{ .int = @intCast(K) } }};
        var c_rq = try compileV1(alloc, &ctx, "v1_rq_ref", &.{"x"}, &.{ "q", "s" }, v1_rq, rq_body, &v1_ins, &v1_outs, &targs);
        defer c_rq.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c_rq, &v1_ins, &v1_outs, [3]u32{ M * nb * 32, 1, 1 }, [3]u32{ nb * 32, 1, 1 } });

        const sp: quant.QuantSmallMRfSpec = .{ .x = x, .q = q_v2, .s = s_v2 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantSmallMRfSpec) !void {
                _ = try quant.encodeQuantSmallMRf(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact("rq_ref_q", q_rq, q_v2);
        try expectBitExact("rq_ref_s", s_rq, s_v2);
    }

    // 3b. 100% of SMALLM_RF_TABLE (2/2 graphs) + 2-pass K=5120 > 4096
    for (quant.pkg_e_dispatch.SMALLM_RF_TABLE, 0..) |row, idx| {
        try arena.reset();
        var lbl: [64]u8 = undefined;
        const name1 = try std.fmt.bufPrint(&lbl, "smallm_rf_{d}_1pass", .{idx});
        try runSmallMRfCase(alloc, &ctx, &arena, name1, row.x_dt, 3, 1024, 3100 + idx);
        try arena.reset();
        const name2 = try std.fmt.bufPrint(&lbl, "smallm_rf_{d}_2pass", .{idx});
        try runSmallMRfCase(alloc, &ctx, &arena, name2, row.x_dt, 2, 5120, 3120 + idx);
    }

    // 3c. 100% of SMALLM_B256_TABLE (2/2 graphs)
    for (quant.pkg_e_dispatch.SMALLM_B256_TABLE, 0..) |row, idx| {
        try arena.reset();
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "smallm_b256_{d}", .{idx});
        try runSmallMB256Case(alloc, &ctx, &arena, name, row.x_dt, 3, 1280, 3150 + idx);
    }

    // 3d. 100% of QUANT_GEN_TABLE (24/24 graphs): every (x_dt, rot_dt, rr) exercised on both B>0 and B==0
    for (quant.pkg_e_dispatch.QUANT_GEN_TABLE, 0..) |row, idx| {
        try arena.reset();
        var lbl: [64]u8 = undefined;
        const sg: u32 = row.rr * 32;
        const h_val: u32 = if (sg == 32) 0 else sg; // RR=1 covers H=0, RR=2..8 cover H=64/128/256
        const b_val: u32 = sg;
        const k_blk: u32 = sg * 2;
        const name1 = try std.fmt.bufPrint(&lbl, "qgen_{d}_blk", .{idx});
        try runQuantGenCase(alloc, &ctx, &arena, name1, row.x_dt, row.rot_dt, 3, k_blk, h_val, b_val, 0, 3200 + idx);

        try arena.reset();
        const name2 = try std.fmt.bufPrint(&lbl, "qgen_{d}_row", .{idx});
        const h_row: u32 = if (sg == 32) 32 else sg;
        try runQuantGenCase(alloc, &ctx, &arena, name2, row.x_dt, row.rot_dt, 2, sg * 2, h_row, 0, 0, 3300 + idx);
    }
    // Extra QuantGeneral coverage: H in {2, 16} (sub-warp power-of-two H), H < B (H=64, B=256), B < H (H=256, B=64), 2-pass B=0 (K=5120 > 8*256), QUANT_FAST=1 and 2
    {
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_h2_b0", .bfloat16, .bfloat16, 2, 64, 2, 0, 0, 3399);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_h16_b32", .bfloat16, null, 2, 64, 16, 32, 0, 3400);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_h64_b256", .bfloat16, .bfloat16, 2, 512, 64, 256, 0, 3401);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_h256_b64", .float32, .float32, 2, 512, 256, 64, 0, 3402);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_b0_2pass_k5120", .bfloat16, .bfloat16, 2, 5120, 256, 0, 0, 3403);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_fast1_m10", .bfloat16, .bfloat16, 10, 512, 256, 256, 1, 3404);
        try arena.reset();
        try runQuantGenCase(alloc, &ctx, &arena, "qgen_fast2_m6", .float32, null, 6, 512, 256, 256, 2, 3405);
    }

    // 3e. 100% of ROT_GEN_TABLE (27/27 graphs: all 24 new + 3 existing generic H=256) + K=16640 > 16384 splitmix fallback
    for (quant.pkg_e_dispatch.ROT_GEN_TABLE, 0..) |row, idx| {
        try arena.reset();
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "rot_gen_{d}", .{idx});
        // Use nb = 5 (> 4 SGs/TG) to exercise multi-TG grid X and M=3 for multi-row grid Y
        try runRotGenCase(alloc, &ctx, &arena, name, row.x_dt, row.out_dt, row.h_blk, 3, row.h_blk * 5, 3500 + idx);
    }
    {
        try arena.reset();
        try runRotGenCase(alloc, &ctx, &arena, "rot_gen_k16640_splitmix", .bfloat16, .bfloat16, 256, 2, 16640, 3599);
    }

    // 3f. Real compiled kernel-code mutants for Family 3 (SmallMRf, QuantGeneral, Hint8Rot)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        // Mutant 1: QuantGeneralCore (SmallMRf RF path) corrupt `divide(a_row, 127.0f)` -> `divide(a_row, 126.0f)`
        const x = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const q_ok = try allocSentinel(&arena, &.{ 2, 512 }, .int8, 0xA5);
        const s_ok = try allocSentinel(&arena, &.{2}, .float32, 0xA5);
        const q_mut = try allocSentinel(&arena, &.{ 2, 512 }, .int8, 0x5A);
        const s_mut = try allocSentinel(&arena, &.{2}, .float32, 0x5A);
        fillBf16Rand(x, 3600, 2.0);
        const sp_rf: quant.QuantSmallMRfSpec = .{ .x = x, .q = q_ok, .s = s_ok };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantSmallMRfSpec) !void {
                _ = try quant.encodeQuantSmallMRf(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_rf });
        const fc_rf = try quant.pkg_e_dispatch.makeSmallMRfFnConstants(512, 2);
        const pso_rf_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            quant.pkg_e_dispatch.SMALLM_RF_TABLE[0].bundle,
            &fc_rf,
            "divide(a_row, 127.0f)",
            "divide(a_row, 126.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: quant.QuantSmallMRfSpec) !void {
                _ = try quant.encodeQuantSmallMRfWithPso(enc, pso, s);
            }
        }.go, .{ pso_rf_mut, quant.QuantSmallMRfSpec{ .x = x, .q = q_mut, .s = s_mut } });
        try expectNotEqualBytes("quant_smallm_rf_code_mutant", s_ok, s_mut);

        // Mutant 2: QuantGeneralCore corrupt `127.0f` -> `126.0f`
        const sgn = try allocZero(&arena, &.{512}, .float32);
        const s_g_ok = try allocSentinel(&arena, &.{ 2, 2 }, .float32, 0xA5);
        const s_g_mut = try allocSentinel(&arena, &.{ 2, 2 }, .float32, 0x5A);
        fillSignTable(sgn);
        fillSentinel(q_ok, 0xA5);
        fillSentinel(q_mut, 0x5A);
        const sp_g: quant.QuantGenSpec = .{ .x = x, .sgn = sgn, .q = q_ok, .s = s_g_ok, .meta = .{ .h_val = 256, .b_val = 256 } };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantGenSpec) !void {
                _ = try quant.encodeQuantGeneral(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_g });
        const fc_g = try quant.pkg_e_dispatch.makeQuantGenFnConstants(8, 512, 256, 256, 0);
        const pso_g_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            quant.pkg_e_dispatch.QUANT_GEN_TABLE[3].bundle,
            &fc_g,
            "divide(a, 127.0f)",
            "divide(a, 126.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: quant.QuantGenSpec) !void {
                _ = try quant.encodeQuantGeneralWithPso(enc, pso, s);
            }
        }.go, .{ pso_g_mut, quant.QuantGenSpec{ .x = x, .sgn = sgn, .q = q_mut, .s = s_g_mut, .meta = .{ .h_val = 256, .b_val = 256 } } });
        try expectNotEqualBytes("quant_gen_code_mutant", s_g_ok, s_g_mut);

        // Mutant 3: Hint8RotCore H=128 corrupt `o0 - v0` -> `o0 + v0`
        const xr_ok = try allocSentinel(&arena, &.{ 2, 512 }, .bfloat16, 0xA5);
        const xr_mut = try allocSentinel(&arena, &.{ 2, 512 }, .bfloat16, 0x5A);
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.Hint8RotGeneralSpec) !void {
                _ = try quant.encodeHint8RotGeneral(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, quant.Hint8RotGeneralSpec{ .x = x, .x_rot = xr_ok, .h_blk = 128 } });
        const fc_none: qs.FnConstants = .none;
        const pso_r_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            quant.pkg_e_dispatch.ROT_GEN_TABLE[9].bundle,
            &fc_none,
            "hi ? (o0 - v0) : (v0 + o0)",
            "hi ? (o0 + v0) : (v0 + o0)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: quant.Hint8RotGeneralSpec) !void {
                _ = try quant.encodeHint8RotGeneralWithPso(enc, pso, s);
            }
        }.go, .{ pso_r_mut, quant.Hint8RotGeneralSpec{ .x = x, .x_rot = xr_mut, .h_blk = 128 } });
        try expectNotEqualBytes("quant_rot_h128_code_mutant", xr_ok, xr_mut);
    }
}

// ============================================================================
// 4. Dense-Int8 (`w8a8_fold`, `gemm.metal` MODE 0/1/2 + `TNX_FINAL_DN`,
//    `hint8_nax_narrow` 1/3, `hint8_decode_narrow` 1/3: ALL 133 graphs +
//    real compiled code mutants; unused `w8a8_gemm_body` dropped per #156)
// ============================================================================

fn fillI8Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(i8).?) |*v| v.* = @intCast(@as(i32, @intCast(r.uintLessThan(u32, 255))) - 127);
}

fn fillPosF32Rand(t: qs.Tensor, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(f32).?) |*v| v.* = (0.05 + r.float(f32)) * scale;
}

test "gpu-pkg-e-parity: family 4 (dense_int8: all 188 graphs vs verbatim v1 + mutants)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(384 * 1024 * 1024);
    defer arena.deinit();

    // Fail-closed FnConstants.none on FC-specialized dense_int8 graphs
    try expectFcNoneFailsClosed(&ctx, gen.dense_gemm_i8_64x128_bf16_metal_fn, gen.dense_gemm_i8_64x128_bf16_metal_msl, gen.dense_gemm_i8_64x128_bf16_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.dense_fold_smem_w0_bf16_metal_fn, gen.dense_fold_smem_w0_bf16_metal_msl, gen.dense_fold_smem_w0_bf16_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.dense_fext_64x128_w0_bf16_metal_fn, gen.dense_fext_64x128_w0_bf16_metal_msl, gen.dense_fext_64x128_w0_bf16_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.dense_narrow_ext_16x64_bf16_metal_fn, gen.dense_narrow_ext_16x64_bf16_metal_msl, gen.dense_narrow_ext_16x64_bf16_metal_math_mode);

    // 4a. 100% of GEMM_MODE01_TABLE (44/44 graphs: BF16 32x32/64x128/128x64 + INT8 32x128/64x128_sg4/64x128_sg8/128x64/128x128/256x64/256x128/128x256,
    //     covering MODE 0 and MODE 1 on BOTH SPLIT=1 and SPLIT>1, NO_DEAD_TG=0/1, ORDER2D=0/1, plus Inkling 2 router_small_m split=9)
    for (dense_int8.pkg_e_dispatch.GEMM_MODE01_TABLE, 0..) |row, idx| {
        try arena.reset();
        const is_router_sm = (!row.is_int8 and row.tile == .t32x32_sg4 and row.split_gt1);
        const is_big_tile = (row.bm == 256 or row.bn == 256);
        const M: u32 = if (is_router_sm) 37 else if (is_big_tile and (idx % 4 == 0)) 263 else 71;
        const N: u32 = if (is_router_sm) 128 else if (is_big_tile and (idx % 4 == 0)) 261 else 133; // full + edge tails
        const K: u32 = if (is_router_sm) 2304 else 256;
        const split: u32 = if (is_router_sm) 9 else if (row.split_gt1) 2 else 1;
        const mode: u8 = if (is_router_sm) 0 else if (row.split_gt1) @as(u8, @intCast((idx / 4) % 2)) else @as(u8, @intCast(idx % 2));
        const order2d: bool = if (is_router_sm) false else ((idx / 2) % 2) == 1;
        const no_dead: bool = if (is_router_sm) false else ((idx / 4) % 2) == 1;
        const swz: u32 = if (is_router_sm) 0 else if (order2d) 2 else 1;
        const in_dt: qs.DType = if (row.is_int8) .int8 else .bfloat16;

        const x = try allocZero(&arena, &.{ M, K }, in_dt);
        const w = try allocZero(&arena, &.{ N, K }, in_dt);
        const xs: ?qs.Tensor = if (row.is_int8 and !row.split_gt1) try allocZero(&arena, &.{M}, .float32) else null;
        const ws: ?qs.Tensor = if (row.is_int8 and !row.split_gt1) try allocZero(&arena, &.{N}, .float32) else null;
        const y1 = try allocSentinel(&arena, &.{ M * split, N }, row.out_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M * split, N }, row.out_dt, 0x5A);
        if (row.is_int8) {
            fillI8Rand(x, 4100 + idx);
            fillI8Rand(w, 4120 + idx);
        } else {
            fillBf16Rand(x, 4100 + idx, 0.5);
            fillBf16Rand(w, 4120 + idx, 0.5);
        }
        if (xs) |t| fillPosF32Rand(t, 4140 + idx, 0.02);
        if (ws) |t| fillPosF32Rand(t, 4160 + idx, 0.02);

        const defs = try std.fmt.allocPrint(
            alloc,
            "{s}\n#define TX {s}\n#define TACC {s}\n#define INT8 {d}\n#define MODE {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG {d}\n#define SPLIT {d}\n",
            .{
                v1_mpp,
                if (row.is_int8) "int8_t" else "bfloat",
                if (row.is_int8) "int32_t" else "float",
                @intFromBool(row.is_int8),
                mode,
                row.bm,
                row.bn,
                row.nsg,
                swz,
                @intFromBool(order2d),
                @intFromBool(no_dead),
                split,
            },
        );
        defer alloc.free(defs);
        const v1_t_dt: qs.DType = if (row.split_gt1) .bfloat16 else row.out_dt;
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "T", .value = .{ .dtype = v1_t_dt } },
        };
        const tgs = dense_int8.pkg_e_dispatch.gemmSliceThreadgroups(row.bm, row.bn, swz, order2d, no_dead, M, N) * split;
        const tg_x = row.nsg * 32;
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "gemm_m01_{d}", .{idx});
        const v1_outs = [_]qs.Tensor{y1};
        if (xs != null) {
            const v1_ins = [_]qs.Tensor{ x, w, xs.?, ws.? };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else {
            const v1_ins = [_]qs.Tensor{ x, w };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        }

        const sp: dense_int8.pkg_e_dispatch.GemmMode01Spec = .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y2,
            .meta = .{ .mode = mode, .tile = row.tile, .swz = swz, .order2d = order2d, .no_dead_tg = no_dead, .split = split },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.GemmMode01Spec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeGemmMode01(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4a-ds. DeepSeek-V4.1 real HINT8-RF shapes (src/tune.zig:286-311: wq_b, wo_b, shared gate+up, shared down, wq_a+wkv)
    {
        const DsShape = struct {
            name: []const u8,
            m: u32,
            n: u32,
            k: u32,
            tile: dense_int8.pkg_e_dispatch.GemmMode01Tile,
            bm: u32,
            bn: u32,
            nsg: u32,
            swz: u32,
            order2d: bool,
        };
        const ds_shapes = [_]DsShape{
            .{ .name = "ds41_wq_b_32768x1280", .m = 263, .n = 32768, .k = 1280, .tile = .t256x64_sg8, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .order2d = true },
            .{ .name = "ds41_wo_b_5120x8192", .m = 263, .n = 5120, .k = 8192, .tile = .t256x128_sg16, .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .order2d = false },
            .{ .name = "ds41_sh_gu_4608x5120", .m = 263, .n = 4608, .k = 5120, .tile = .t256x64_sg8, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .order2d = false },
            .{ .name = "ds41_sh_dn_5120x2304", .m = 263, .n = 5120, .k = 2304, .tile = .t256x128_sg16, .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .order2d = false },
            .{ .name = "ds41_wqa_1792x5120", .m = 131, .n = 1792, .k = 5120, .tile = .t64x128_sg4, .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .order2d = false },
        };
        for (ds_shapes, 0..) |sh, sidx| {
            try arena.reset();
            const x = try allocZero(&arena, &.{ sh.m, sh.k }, .int8);
            const w = try allocZero(&arena, &.{ sh.n, sh.k }, .int8);
            const xs = try allocZero(&arena, &.{sh.m}, .float32);
            const ws = try allocZero(&arena, &.{sh.n}, .float32);
            const y1 = try allocSentinel(&arena, &.{ sh.m, sh.n }, .bfloat16, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ sh.m, sh.n }, .bfloat16, 0x5A);
            fillI8Rand(x, 4170 + sidx * 4);
            fillI8Rand(w, 4171 + sidx * 4);
            fillPosF32Rand(xs, 4172 + sidx * 4, 0.02);
            fillPosF32Rand(ws, 4173 + sidx * 4, 0.02);

            const defs = try std.fmt.allocPrint(
                alloc,
                "{s}\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 0\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG 0\n#define SPLIT 1\n",
                .{ v1_mpp, sh.bm, sh.bn, sh.nsg, sh.swz, @intFromBool(sh.order2d) },
            );
            defer alloc.free(defs);
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "N", .value = .{ .int = @intCast(sh.n) } },
                .{ .name = "K", .value = .{ .int = @intCast(sh.k) } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            };
            const tgs = dense_int8.pkg_e_dispatch.gemmSliceThreadgroups(sh.bm, sh.bn, sh.swz, sh.order2d, false, sh.m, sh.n);
            const tg_x = sh.nsg * 32;
            const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
            const v1_outs = [_]qs.Tensor{y1};
            var c1 = try compileV1(alloc, &ctx, sh.name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

            const sp: dense_int8.pkg_e_dispatch.GemmMode01Spec = .{
                .x = x,
                .w = w,
                .xs = xs,
                .ws = ws,
                .y = y2,
                .meta = .{ .mode = 0, .tile = sh.tile, .swz = sh.swz, .order2d = sh.order2d, .no_dead_tg = false, .split = 1 },
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.GemmMode01Spec) !void {
                    _ = try dense_int8.pkg_e_dispatch.encodeGemmMode01(c.dev, &c.pipelines, enc, s);
                }
            }.go, .{ &ctx, sp });
            try expectBitExact(sh.name, y1, y2);
        }
    }

    // 4c. 100% of FOLD_SMEM_TABLE (`w8a8_fold.metal` mode 3, 6/6 graphs: FB=32/64/128/256 + half last tile N=192)
    const fbs = [_]u32{ 32, 64, 128, 256, 32, 256 };
    for (dense_int8.pkg_e_dispatch.FOLD_SMEM_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = 70;
        const N: u32 = 192; // half last tile (192 % 128 == 64)
        const K: u32 = 256;
        const fb = fbs[idx];
        const nb = K / fb;
        const x = try allocZero(&arena, &.{ M, K }, .int8);
        const w = try allocZero(&arena, &.{ N, K }, .int8);
        const xs = try allocZero(&arena, &.{ nb, M }, .float32);
        const ws = if (row.wrow) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ nb, N }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, row.out_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, row.out_dt, 0x5A);
        fillI8Rand(x, 4200 + idx);
        fillI8Rand(w, 4210 + idx);
        fillPosF32Rand(xs, 4220 + idx, 0.02);
        fillPosF32Rand(ws, 4230 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define WROW {d}\n", .{ v1_mpp, @intFromBool(row.wrow) });
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "FB", .value = .{ .int = @intCast(fb) } },
            .{ .name = "T", .value = .{ .dtype = row.out_dt } },
        };
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "fold_smem_{d}_fb{d}", .{ idx, fb });
        // Exact v1 grid (`src/root.zig:612`): (ceil(N/128)*256, ceil(M/64), 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_w8a8_fold, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 127) / 128) * 256, (M + 63) / 64, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y2, .meta = .{ .fb = fb, .wrow = row.wrow } };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8FoldSmem(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4d. 100% of FOLD_EXT_TABLE (`gemm.metal` MODE 2, 45/45 graphs: 32x32/32x64/64x32/64x64 sg4 + 64x128/128x64/256x64 sg8,
    //     FB=32/64/128/256, MODE2_PIPE, NO_DEAD_TG, SPLIT=2/4, TNX_FINAL_DN w/ i32 dn_vals)
    const fb_cycle = [_]u32{ 32, 64, 128, 256 };
    for (dense_int8.pkg_e_dispatch.FOLD_EXT_TABLE, 0..) |row, idx| {
        try arena.reset();
        const is_big_m = (row.bm == 256 and !row.split_gt1 and row.out_dt == .bfloat16 and !row.wrow);
        const M: u32 = if (is_big_m) 263 else 67;
        // Exact v1 DET5 final_dn refusal requires N=2048, K=512, fb=256 (`src/v1_refusal.zig`).
        const N: u32 = if (row.det5_dn) 2048 else 131; // row & column edge tails
        const fb: u32 = if (row.det5_dn or (row.tile == .t32x64_sg4 and row.split_gt1)) 256 else fb_cycle[idx % 4];
        const split: u32 = if (row.tile == .t32x64_sg4 and row.split_gt1) 4 else if (row.split_gt1) 2 else 1;
        // Exercise NB > 16 chunked SG_B staging when idx == 0 (fb=32, K=640 -> NB=20 > 16)
        const K: u32 = if (row.det5_dn) 512 else if (row.tile == .t32x64_sg4 and row.split_gt1) 1024 else if (idx == 0) 640 else 512;
        const nb = K / fb;
        const pipe: bool = (idx % 2) == 1;
        const no_dead: bool = ((idx / 2) % 2) == 1;
        const order2d: bool = ((idx / 4) % 2) == 1;
        const swz: u32 = if (row.tile == .t32x64_sg4 and row.split_gt1) 0 else 2;

        const x = try allocZero(&arena, &.{ M, K }, .int8);
        const w = try allocZero(&arena, &.{ N, K }, .int8);
        const xs = try allocZero(&arena, &.{ nb, M }, .float32);
        const ws = if (row.wrow) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ nb, N }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M * split, N }, row.out_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M * split, N }, row.out_dt, 0x5A);
        fillI8Rand(x, 4300 + idx);
        fillI8Rand(w, 4330 + idx);
        fillPosF32Rand(xs, 4360 + idx, 0.02);
        fillPosF32Rand(ws, 4390 + idx, 0.02);

        const defs = try std.fmt.allocPrint(
            alloc,
            "{s}\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define FB {d}\n#define WROW {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG {d}\n#define MODE2_PIPE {d}\n#define SPLIT {d}\n{s}",
            .{
                v1_mpp,                row.bm,                row.bn,             row.nsg, fb,                                                  @intFromBool(row.wrow), swz,
                @intFromBool(order2d), @intFromBool(no_dead), @intFromBool(pipe), split,   if (row.det5_dn) "#define TNX_FINAL_DN 1\n" else "",
            },
        );
        defer alloc.free(defs);
        const v1_t_dt: qs.DType = if (row.split_gt1) .bfloat16 else row.out_dt;
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "T", .value = .{ .dtype = v1_t_dt } },
        };
        const tgs = dense_int8.pkg_e_dispatch.gemmSliceThreadgroups(row.bm, row.bn, swz, order2d, no_dead, M, N) * split;
        const tg_x = row.nsg * 32;
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "fold_ext_{d}", .{idx});
        const v1_outs = [_]qs.Tensor{y1};

        var det5_opt: ?dense_int8.pkg_e_dispatch.Det5DnArgs = null;
        if (row.det5_dn) {
            const dn_acc = try allocZero(&arena, &.{ M, N }, .int32);
            const dn_keys = try allocZero(&arena, &.{524288}, .uint32);
            const dn_vals = try allocZero(&arena, &.{524288}, .int32);
            const dn_bloom = try allocZero(&arena, &.{4096}, .uint32);
            const dn_stat = try allocZero(&arena, &.{1}, .uint32);
            const dn_gate = try allocZero(&arena, &.{M}, .bfloat16);
            var prng = std.Random.DefaultPrng.init(4450 + idx);
            for (dn_acc.hostSlice(i32).?) |*v| v.* = @intCast(@as(i32, @intCast(prng.random().uintLessThan(u32, 4_000_000))) - 2_000_000);
            fillBf16Rand(dn_gate, 4460 + idx, 1.0);
            // Plant a real DET5 overflow entry in ht_keys / ht_vals (int32!) / bloom / stat=1
            dn_stat.hostSlice(u32).?[0] = 1;
            const ovf_off: u32 = 3 * N + 17;
            const key_dn: u32 = ovf_off + 1;
            const slot_dn: u32 = (key_dn *% 2654435761) & 524287;
            dn_keys.hostSlice(u32).?[slot_dn] = key_dn;
            dn_vals.hostSlice(i32).?[slot_dn] = -3;
            const bbit: u32 = (ovf_off >> 2) & 131071;
            dn_bloom.hostSlice(u32).?[bbit >> 5] |= (@as(u32, 1) << @as(u5, @intCast(bbit & 31)));

            det5_opt = .{ .dn_acc = dn_acc, .dn_keys = dn_keys, .dn_vals = dn_vals, .dn_bloom = dn_bloom, .dn_stat = dn_stat, .dn_gate = dn_gate };
            const v1_ins = [_]qs.Tensor{ x, w, xs, ws, dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w", "xs", "ws", "dn_acc", "dn_keys", "dn_vals", "dn_bloom", "dn_stat", "dn_gate" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else {
            const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        }

        const sp: dense_int8.pkg_e_dispatch.DenseFoldExtSpec = .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y2,
            .det5 = det5_opt,
            .meta = .{ .tile = row.tile, .fb = fb, .wrow = row.wrow, .swz = swz, .order2d = order2d, .no_dead_tg = no_dead, .mode2_pipe = pipe, .split = split },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.DenseFoldExtSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseFoldExt(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4d-env. Production Qwen4 env-flag split=2 rows (TNX_B64_DENSE_OUT_SPLIT2=1 & TNX_W28_TUNE_FIX=1 on N=2048, K=4096)
    {
        const EnvSplitCase = struct {
            name: []const u8,
            m: u32,
            tile: dense_int8.pkg_e_dispatch.FoldExtTile,
            bm: u32,
            bn: u32,
            nsg: u32,
        };
        const cases = [_]EnvSplitCase{
            .{ .name = "qwen4_b64_out_split2_128x64_m192", .m = 192, .tile = .t128x64_sg8, .bm = 128, .bn = 64, .nsg = 8 },
            .{ .name = "qwen4_w28_out_split2_64x32_m96", .m = 96, .tile = .t64x32_sg4, .bm = 64, .bn = 32, .nsg = 4 },
        };
        for (cases, 0..) |cs, cidx| {
            try arena.reset();
            const N: u32 = 2048;
            const K: u32 = 4096;
            const fb: u32 = 256;
            const split: u32 = 2;
            const nb: u32 = K / fb;
            const x = try allocZero(&arena, &.{ cs.m, K }, .int8);
            const w = try allocZero(&arena, &.{ N, K }, .int8);
            const xs = try allocZero(&arena, &.{ nb, cs.m }, .float32);
            const ws = try allocZero(&arena, &.{ nb, N }, .float32);
            const y1 = try allocSentinel(&arena, &.{ cs.m * split, N }, .float32, 0xA5);
            const y2 = try allocSentinel(&arena, &.{ cs.m * split, N }, .float32, 0x5A);
            fillI8Rand(x, 4480 + cidx * 4);
            fillI8Rand(w, 4481 + cidx * 4);
            fillPosF32Rand(xs, 4482 + cidx * 4, 0.02);
            fillPosF32Rand(ws, 4483 + cidx * 4, 0.02);

            const defs = try std.fmt.allocPrint(
                alloc,
                "{s}\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define FB 256\n#define WROW 0\n#define SWZ 3\n#define ORDER2D 0\n#define NO_DEAD_TG 0\n#define MODE2_PIPE 0\n#define SPLIT 2\n",
                .{ v1_mpp, cs.bm, cs.bn, cs.nsg },
            );
            defer alloc.free(defs);
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "N", .value = .{ .int = @intCast(N) } },
                .{ .name = "K", .value = .{ .int = @intCast(K) } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            };
            const tgs = dense_int8.pkg_e_dispatch.gemmSliceThreadgroups(cs.bm, cs.bn, 3, false, false, cs.m, N) * split;
            const tg_x = cs.nsg * 32;
            const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
            const v1_outs = [_]qs.Tensor{y1};
            var c1 = try compileV1(alloc, &ctx, cs.name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

            const sp: dense_int8.pkg_e_dispatch.DenseFoldExtSpec = .{
                .x = x,
                .w = w,
                .xs = xs,
                .ws = ws,
                .y = y2,
                .meta = .{ .tile = cs.tile, .fb = fb, .wrow = false, .swz = 3, .order2d = false, .no_dead_tg = false, .mode2_pipe = false, .split = split },
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.DenseFoldExtSpec) !void {
                    _ = try dense_int8.pkg_e_dispatch.encodeDenseFoldExt(c.dev, &c.pipelines, enc, s);
                }
            }.go, .{ &ctx, sp });
            try expectBitExact(cs.name, y1, y2);
        }
    }

    // 4d. 100% of NARROW_EXT_TABLE (84/84 graphs: BM=16/32/64 incl. M=64 max, BN=32/64/128, NSG=1/2/4, RF & B256F, Single & Multi3)
    for (dense_int8.pkg_e_dispatch.NARROW_EXT_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = if (row.bm == 16) (if (idx % 2 == 0) @as(u32, 16) else @as(u32, 7)) else if (row.bm == 32) (if (idx % 2 == 0) @as(u32, 32) else @as(u32, 23)) else (if (idx % 2 == 0) @as(u32, 64) else @as(u32, 41));
        const K: u32 = 512;
        const nb = K / 256;
        const N: u32 = if (row.multi3) row.bn * 3 else (if (row.bm > 16 and row.bn == 128) 192 else row.bn * 2);
        const nsg_run: u32 = if (row.nsg != 0) row.nsg else (if (row.bn == 128) @as(u32, 2) else if (!row.multi3 and idx % 3 == 0) @as(u32, 1) else if (idx % 2 == 0) @as(u32, 2) else @as(u32, 4));
        // Exercise C3 promotion (v1 promotes nsg=2 -> 4 at 64x128) on the bf16 64x128 single row.
        const v2_req_nsg: u32 = if (row.bm == 64 and row.bn == 128 and !row.multi3 and row.out_dt == .bfloat16) 2 else nsg_run;
        const is_block: bool = (idx % 2) == 0;
        // For BM=16 single B256F with NSG=1 or ws_blk/xs_blk, compare against `hint8_decode_narrow.metal`; else `hint8_nax_narrow.metal`.
        const use_decode_v1 = (row.bm == 16 and !row.multi3 and row.bn <= 64 and (nsg_run == 1 or (is_block and (idx % 4 == 0))));
        const ws_blk = use_decode_v1 and is_block;
        const xs_blk = use_decode_v1 and is_block and ((idx / 4) % 2 == 1);

        const xq0 = try allocZero(&arena, &.{ M, K }, .int8);
        const xq1: ?qs.Tensor = if (row.multi3) try allocZero(&arena, &.{ M, K }, .int8) else null;
        const xq2: ?qs.Tensor = if (row.multi3) try allocZero(&arena, &.{ M, K }, .int8) else null;
        const xs0 = if (!is_block) try allocZero(&arena, &.{M}, .float32) else if (xs_blk) try allocZero(&arena, &.{ nb, M }, .float32) else try allocZero(&arena, &.{ M, nb }, .float32);
        const xs1: ?qs.Tensor = if (row.multi3) (if (!is_block) try allocZero(&arena, &.{M}, .float32) else try allocZero(&arena, &.{ M, nb }, .float32)) else null;
        const xs2: ?qs.Tensor = if (row.multi3) (if (!is_block) try allocZero(&arena, &.{M}, .float32) else try allocZero(&arena, &.{ M, nb }, .float32)) else null;
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (!is_block) try allocZero(&arena, &.{N}, .float32) else if (ws_blk) try allocZero(&arena, &.{ nb, N }, .float32) else try allocZero(&arena, &.{ N, nb }, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, row.out_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, row.out_dt, 0x5A);
        fillI8Rand(xq0, 4500 + idx);
        fillPosF32Rand(xs0, 4510 + idx, 0.02);
        if (xq1) |t| fillI8Rand(t, 4520 + idx);
        if (xs1) |t| fillPosF32Rand(t, 4530 + idx, 0.02);
        if (xq2) |t| fillI8Rand(t, 4540 + idx);
        if (xs2) |t| fillPosF32Rand(t, 4550 + idx, 0.02);
        fillI8Rand(wq, 4560 + idx);
        fillPosF32Rand(ws, 4570 + idx, 0.02);

        const tm = (M + row.bm - 1) / row.bm;
        const tn = (N + row.bn - 1) / row.bn;
        const tg_x = nsg_run * 32;
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "narrow_ext_{d}", .{idx});
        const v1_outs = [_]qs.Tensor{y1};

        if (use_decode_v1) {
            const defs = try std.fmt.allocPrint(
                alloc,
                "{s}\n#define NARROW_OP 1\n#define IS_BLOCK {d}\n#define WS_BLK_MAJOR {d}\n#define XS_BLK_MAJOR {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), @intFromBool(ws_blk), @intFromBool(xs_blk), row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, wq, xs0, ws };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = row.out_dt } }};
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, defs, v1_hint8_decode_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else if (row.multi3) {
            const defs = try std.fmt.allocPrint(
                alloc,
                "{s}\n#define NARROW_OP 3\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), row.bm, row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, xs0, xq1.?, xs1.?, xq2.?, xs2.?, wq, ws };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "N0", .value = .{ .int = @intCast(row.bn) } },
                .{ .name = "N01", .value = .{ .int = @intCast(row.bn * 2) } },
                .{ .name = "T", .value = .{ .dtype = row.out_dt } },
            };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws" }, &.{"y"}, defs, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else {
            const defs = try std.fmt.allocPrint(
                alloc,
                "{s}\n#define NARROW_OP 1\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), row.bm, row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, wq, xs0, ws };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = row.out_dt } }};
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, defs, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        }

        const sp: dense_int8.pkg_e_dispatch.NarrowExtSpec = .{
            .xq = xq0,
            .xs = xs0,
            .xq1 = xq1,
            .xs1 = xs1,
            .xq2 = xq2,
            .xs2 = xs2,
            .wq = wq,
            .ws = ws,
            .y = y2,
            .meta = .{
                .bm = row.bm,
                .bn = row.bn,
                .nsg = v2_req_nsg,
                .is_block = is_block,
                .ws_blk_major = ws_blk,
                .xs_blk_major = xs_blk,
                .n0_split = if (row.multi3) row.bn else 0,
                .n01_split = if (row.multi3) row.bn * 2 else 0,
            },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.NarrowExtSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseNarrowExt(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4e. 100% of NARROW_FUSED_TABLE (9/9 graphs: all 9 (x_dt, y_dt) combos, testing M=1, M=5, M=13, M=16!)
    for (dense_int8.pkg_e_dispatch.NARROW_FUSED_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = switch (idx % 4) {
            0 => 1,
            1 => 5,
            2 => 13,
            else => 16,
        };
        const N: u32 = 128;
        const K: u32 = 512;
        const x = try allocZero(&arena, &.{ M, K }, row.x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{N}, .float32);
        const y1 = try allocSentinel(&arena, &.{ M, N }, row.y_dt, 0xA5);
        const y2 = try allocSentinel(&arena, &.{ M, N }, row.y_dt, 0x5A);
        fillFloatByDType(x, 4700 + idx, 1.5);
        fillI8Rand(wq, 4720 + idx);
        fillPosF32Rand(ws, 4740 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define NARROW_OP 3\n#define NSG 4\n", .{v1_mpp});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = row.y_dt } },
            .{ .name = "MAX_M", .value = .{ .int = if (M <= 8) 8 else 16 } },
        };
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "narrow_fused_{d}_m{d}", .{ idx, M });
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:2820-2821`): ((N / 64) * 128, 1, 1), tg (128, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "wq", "ws" }, &.{"y"}, defs, v1_hint8_decode_narrow, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ (N / 64) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: dense_int8.pkg_e_dispatch.NarrowFusedSpec = .{ .x = x, .wq = wq, .ws = ws, .y = y2 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.NarrowFusedSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseNarrowFused(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4f. Real compiled kernel-code mutants for Family 4 (GemmMode01, W8A8FoldSmem, NarrowFused)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        // Mutant 1: DenseInt8RfGemmCore (MODE 0/1 INT8) negate scale product
        const x = try allocZero(&arena, &.{ 8, 128 }, .int8);
        const w = try allocZero(&arena, &.{ 128, 128 }, .int8);
        const xs = try allocZero(&arena, &.{8}, .float32);
        const ws = try allocZero(&arena, &.{128}, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 8, 128 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 8, 128 }, .bfloat16, 0x5A);
        fillI8Rand(x, 4800);
        fillI8Rand(w, 4801);
        fillPosF32Rand(xs, 4802, 0.02);
        fillPosF32Rand(ws, 4803, 0.02);
        const sp_m01: dense_int8.pkg_e_dispatch.GemmMode01Spec = .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .y = y_ok,
            .meta = .{ .mode = 0, .tile = .t64x128_sg4, .swz = 1, .order2d = false, .no_dead_tg = false, .split = 1 },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.GemmMode01Spec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeGemmMode01(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_m01 });
        const fc_m01 = try dense_int8.pkg_e_dispatch.makeGemmMode01FnConstants(128, sp_m01.meta);
        const pso_m01_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            dense_int8.pkg_e_dispatch.GEMM_MODE01_TABLE[0].bundle,
            &fc_m01,
            "float(cT[i_]) * float(b.qs__op_xs[m]) * float(b.qs__op_ws[n])",
            "-float(cT[i_]) * float(b.qs__op_xs[m]) * float(b.qs__op_ws[n])",
        );
        var sp_m01_mut = sp_m01;
        sp_m01_mut.y = y_mut;
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: dense_int8.pkg_e_dispatch.GemmMode01Spec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeGemmMode01WithPso(enc, pso, s);
            }
        }.go, .{ pso_m01_mut, sp_m01_mut });
        try expectNotEqualBytes("gemm_mode01_i8_code_mutant", y_ok, y_mut);

        // Mutant 2: W8A8FoldSmem corrupt scale fold sign
        const xf = try allocZero(&arena, &.{ 8, 256 }, .int8);
        const wf = try allocZero(&arena, &.{ 128, 256 }, .int8);
        const xsf = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const wsf = try allocZero(&arena, &.{ 1, 128 }, .float32);
        const yf_ok = try allocSentinel(&arena, &.{ 8, 128 }, .bfloat16, 0xA5);
        const yf_mut = try allocSentinel(&arena, &.{ 8, 128 }, .bfloat16, 0x5A);
        fillI8Rand(xf, 4810);
        fillI8Rand(wf, 4811);
        fillPosF32Rand(xsf, 4812, 0.02);
        fillPosF32Rand(wsf, 4813, 0.02);
        const sp_fs: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec = .{ .x = xf, .w = wf, .xs = xsf, .ws = wsf, .y = yf_ok, .meta = .{ .fb = 256, .wrow = false } };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8FoldSmem(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_fs });
        const fc_fs = try dense_int8.pkg_e_dispatch.makeFoldSmemFnConstants(256, 256);
        const pso_fs_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            dense_int8.pkg_e_dispatch.FOLD_SMEM_TABLE[0].bundle,
            &fc_fs,
            "const float s = WROW ? xg : (xg * w4[e & 3]);",
            "const float s = WROW ? -xg : (-xg * w4[e & 3]);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8FoldSmemWithPso(enc, pso, s);
            }
        }.go, .{ pso_fs_mut, dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec{ .x = xf, .w = wf, .xs = xsf, .ws = wsf, .y = yf_mut, .meta = .{ .fb = 256, .wrow = false } } });
        try expectNotEqualBytes("w8a8_fold_smem_code_mutant", yf_ok, yf_mut);

        // Mutant 3: DenseInt8NarrowCore (fused path) negate FMA scale
        const xnf = try allocZero(&arena, &.{ 5, 512 }, .bfloat16);
        const wnf = try allocZero(&arena, &.{ 128, 512 }, .int8);
        const wsnf = try allocZero(&arena, &.{128}, .float32);
        const ynf_ok = try allocSentinel(&arena, &.{ 5, 128 }, .bfloat16, 0xA5);
        const ynf_mut = try allocSentinel(&arena, &.{ 5, 128 }, .bfloat16, 0x5A);
        fillBf16Rand(xnf, 4820, 1.5);
        fillI8Rand(wnf, 4821);
        fillPosF32Rand(wsnf, 4822, 0.02);
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.NarrowFusedSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseNarrowFused(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, dense_int8.pkg_e_dispatch.NarrowFusedSpec{ .x = xnf, .wq = wnf, .ws = wsnf, .y = ynf_ok } });
        const fc_none: qs.FnConstants = .none;
        const pso_nf_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            dense_int8.pkg_e_dispatch.NARROW_FUSED_TABLE[0].bundle,
            &fc_none,
            "acc[idx_] = metal::fma(float(ct_c[idx_]), scale, acc[idx_]);",
            "acc[idx_] = metal::fma(float(ct_c[idx_]), -scale, acc[idx_]);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: dense_int8.pkg_e_dispatch.NarrowFusedSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseNarrowFusedWithPso(enc, pso, s);
            }
        }.go, .{ pso_nf_mut, dense_int8.pkg_e_dispatch.NarrowFusedSpec{ .x = xnf, .wq = wnf, .ws = wsnf, .y = ynf_mut } });
        try expectNotEqualBytes("narrow_fused_code_mutant", ynf_ok, ynf_mut);
    }
}

// ============================================================================
// 5. Family 5 (`groups/nax_int8/`): ALL 144 graphs vs verbatim v1 + 5 mutants
//    - 5a: `hint8_moe.metal` modes 3 (`MOE_COOP_TABLE`, 6) & 4 (`MOE_GEMV_TABLE`, 3)
//    - 5b: `hint8_gemv.metal` STEP 2 (12), SMEM_X (12), STEP 5 Multi3 (12)
//    - 5c: `hint8_decode.metal` STEP 3 (18), STEP 8 (6), STEP 11 (9), STEP 18 (18)
//    - 5d: `hint8_decode.metal` LM-head STEP 6 (6), 7 (1), 9 (1), 10 (6), 12 (6),
//          13 (1), 15 (8), 16 (1), 17 (9), 19 (9)
//    - 5e: 4 real compiled kernel-code mutants (`MoeCoop`, `MoeGemv`,
//          `LmhS17` `isfinite(bs)` mutant, `LmhS19`)
// ============================================================================

fn fusionDtToQs(dt: anytype) qs.DType {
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

fn fillU8Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u8).?) |*v| v.* = r.int(u8);
}

fn fillU32Rand(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u32).?) |*v| v.* = r.int(u32);
}

fn fillMaskSparse(t: qs.Tensor, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (t.hostSlice(u8).?, 0..) |*v, i| {
        v.* = if ((i % 7) == 0 or (r.uintLessThan(u32, 16) == 0)) 1 else 0;
    }
}

test "gpu-pkg-e-parity: 5a hint8_moe modes 3 & 4 (all 9 graphs, FG=128/256, stage1/2)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.pkg_e_dispatch;
    const pg = nax_int8.pkg_e_graphs;

    // Mode 3: ALL 6 graphs in MOE_COOP_TABLE x FG in {128, 256}
    for (pg.MOE_COOP_TABLE, 0..) |entry, idx| {
        const out_dt = fusionDtToQs(entry.out_dt);
        for ([_]u32{ 128, 256 }) |fg| {
            try arena.reset();
            const E: u32 = 2;
            const N: u32 = 128;
            const K: u32 = 512;
            const KG: u32 = K / fg;
            const TOTAL: u32 = 40;
            const MAX_TILES: u32 = 2;

            const xq = try allocZero(&arena, &.{ TOTAL, K }, .int8);
            const xs = try allocZero(&arena, &.{ KG, TOTAL }, .float32);
            const w = try allocZero(&arena, &.{ E, N, K }, .int8);
            const ws = try allocZero(&arena, &.{ E, N, KG }, .float32);
            const tiles = try allocZero(&arena, &.{ MAX_TILES, 4 }, .uint32);
            const tcount = try allocZero(&arena, &.{1}, .uint32);
            const rmap = try allocZero(&arena, &.{TOTAL}, .uint32);
            const y1 = try allocZero(&arena, &.{ TOTAL, N }, out_dt);
            const y2 = try allocZero(&arena, &.{ TOTAL, N }, out_dt);
            fillI8Rand(xq, 5100 + idx * 10 + fg);
            fillPosF32Rand(xs, 5101 + idx * 10 + fg, 0.03);
            fillI8Rand(w, 5102 + idx * 10 + fg);
            fillPosF32Rand(ws, 5103 + idx * 10 + fg, 0.03);
            const ts = tiles.hostSlice(u32).?;
            ts[0] = 0;
            ts[1] = 0;
            ts[2] = 24;
            ts[3] = 0;
            ts[4] = 24;
            ts[5] = 1;
            ts[6] = 16;
            ts[7] = 0;
            tcount.hostSlice(u32).?[0] = 2;
            for (rmap.hostSlice(u32).?, 0..) |*rv, i| rv.* = @intCast((i * 7 + 3) % TOTAL);
            fillSentinel(y1, 0xA5);
            fillSentinel(y2, 0x5A);

            const hdr = try std.fmt.allocPrint(alloc, "#define KERNEL_MODE 3\n{s}\n", .{v1_mpp});
            defer alloc.free(hdr);
            const v1_ins = [_]qs.Tensor{ xq, w, xs, ws, tiles, tcount, rmap };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = out_dt } },
                .{ .name = "K", .value = .{ .int = @intCast(K) } },
                .{ .name = "N", .value = .{ .int = @intCast(N) } },
                .{ .name = "FG", .value = .{ .int = @intCast(fg) } },
                .{ .name = "MAP", .value = .{ .int = @intFromBool(entry.mapped) } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "moe_coop_{d}_fg{d}", .{ idx, fg });
            // Exact v1 grid (`src/w8a8/hint8_moe.zig:77-78`): ((N / 128) * 256, max_tiles, 1), tg (256, 1, 1).
            var c1 = try compileV1(alloc, &ctx, name, &.{ "XQ", "W", "XS", "WS", "TILES", "TCOUNT", "RMAP" }, &.{"Y"}, hdr, v1_hint8_moe, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ (N / 128) * 256, MAX_TILES, 1 }, [3]u32{ 256, 1, 1 } });

            const sp: pd.MoeCoopSpec = .{ .fg = fg, .mapped = entry.mapped, .n = N, .k = K, .max_tiles = MAX_TILES, .xs_rows = TOTAL };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: ?qs.Tensor, a7: qs.Tensor) !void {
                    _ = try pd.encodeMoeCoop(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }.go, .{ &ctx, sp, xq, xs, w, ws, tiles, tcount, if (entry.mapped) rmap else null, y2 });
            try expectBitExact(name, y1, y2);
        }
    }

    // Mode 4: ALL 3 graphs in MOE_GEMV_TABLE x is_stage1 in {true, false} (incl. N=20 column tail!)
    for (pg.MOE_GEMV_TABLE, 0..) |entry, idx| {
        const out_dt = fusionDtToQs(entry.out_dt);
        for ([_]bool{ true, false }) |is_s1| {
            try arena.reset();
            const E: u32 = 4;
            const K: u32 = 512;
            const N: u32 = 20; // tests column tail (20 % 8 != 0)
            const M_TOK: u32 = 2;
            const TOPK: u32 = 3;
            const PAIRS: u32 = M_TOK * TOPK;
            const x_rows: u32 = if (is_s1) M_TOK else PAIRS;

            const x_rot = try allocZero(&arena, &.{ x_rows, K }, .float32);
            const w = try allocZero(&arena, &.{ E, N, K }, .int8);
            const ws = try allocZero(&arena, &.{ E, N, K / 256 }, .float32);
            const inds = try allocZero(&arena, &.{PAIRS}, .uint32);
            const y1 = try allocZero(&arena, &.{ PAIRS, N }, out_dt);
            const y2 = try allocZero(&arena, &.{ PAIRS, N }, out_dt);
            fillF32Rand(x_rot, 5200 + idx * 4 + @as(usize, @intFromBool(is_s1)), 1.0);
            fillI8Rand(w, 5201 + idx * 4);
            fillPosF32Rand(ws, 5202 + idx * 4, 0.03);
            fillExpertInds(inds, E, 5203 + idx * 4);
            fillSentinel(y1, 0xA5);
            fillSentinel(y2, 0x5A);

            const v1_ins = [_]qs.Tensor{ x_rot, w, ws, inds };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = out_dt } },
                .{ .name = "K", .value = .{ .int = @intCast(K) } },
                .{ .name = "N", .value = .{ .int = @intCast(N) } },
                .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
                .{ .name = "IS_STAGE1", .value = .{ .int = @intFromBool(is_s1) } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "moe_gemv_{d}_s1{d}", .{ idx, @intFromBool(is_s1) });
            // Exact v1 grid (`src/w8a8/hint8_moe.zig:119-120`): (ceil(N/8)*256, total_pairs, 1), tg (256, 1, 1).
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
}

test "gpu-pkg-e-parity: 5b hint8_gemv STEP 2, SMEM_X, STEP 5 Multi3 (all 36 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.pkg_e_dispatch;
    const pg = nax_int8.pkg_e_graphs;

    // 1. ALL 12 graphs in GEMV_STEP2_TABLE (6 bm1 + 6 bm16), exact buffer rows == BM, N=200 tail,
    //    covering plain/RPT2/PAIR1, NSG=2/4/8, is_row_mode=0/1, B_BLK=64/128/256.
    for (pg.GEMV_STEP2_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 4;
        const N: u32 = if (idx % 2 == 1) 203 else 200; // N=203 exercises BN=8 column tail!
        const is_row: bool = (idx % 2) == 1;
        const b_blk: u32 = if (!is_row) 256 else switch (idx % 3) {
            0 => 64,
            1 => 128,
            else => 256,
        };
        const K: u32 = 512;
        const fast_mode: u8 = @intCast(idx % 3); // 0=plain, 1=RPT2, 2=PAIR1
        const nsg: u32 = if (fast_mode == 2) 4 else if (fast_mode == 1) (if ((idx & 1) != 0) @as(u32, 8) else @as(u32, 4)) else if ((idx % 4) == 0) @as(u32, 2) else @as(u32, 4);

        const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillFloatByDType(x_rot, 5300 + idx * 5, 1.0);
        fillI8Rand(wq, 5301 + idx * 5);
        fillPosF32Rand(ws, 5302 + idx * 5, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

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
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "gemv_s2_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_gemv.zig:609-610`): (ceil(N/bn)*tg_x, 1, 1), tg (tg_x, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

        const sp: pd.GemvStep2Spec = .{ .b_blk = b_blk, .is_row_mode = is_row, .nsg = nsg, .fast_mode = fast_mode };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }

    // 2. ALL 12 graphs in GEMV_SMEMX_TABLE (6 bm1 + 6 bm8)
    for (pg.GEMV_SMEMX_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 8 else 5;
        const N: u32 = if (idx % 2 == 1) 203 else 200; // N=203 exercises BN=8 column tail!
        const is_row: bool = (idx % 2) == 1;
        const b_blk: u32 = if (!is_row) 256 else switch (idx % 3) {
            0 => 64,
            1 => 128,
            else => 256,
        };
        const K: u32 = 512;

        const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillFloatByDType(x_rot, 5400 + idx * 5, 1.0);
        fillI8Rand(wq, 5401 + idx * 5);
        fillPosF32Rand(ws, 5402 + idx * 5, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

        const lpr: u32 = b_blk / 16;
        const bn: u32 = 4 * (32 / lpr);
        const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 2\n#define IS_ROW_MODE {d}\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 1\n", .{
            @intFromBool(is_row),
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
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "gemv_smemx_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_gemv.zig:609-610`): (ceil(N/bn)*128, 1, 1), tg (128, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: pd.GemvStep2Spec = .{ .b_blk = b_blk, .is_row_mode = is_row, .nsg = 4, .fast_mode = 3 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }

    // 3. ALL 12 graphs in GEMV_MULTI3_TABLE (6 bm1 + 6 bm16)
    for (pg.GEMV_MULTI3_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 4;
        const N: u32 = if (idx % 2 == 1) 203 else 200; // N=203 exercises BN=8 column tail!
        const N0: u32 = 64;
        const N01: u32 = 136;
        const is_row: bool = (idx % 2) == 1;
        const b_blk: u32 = if (is_row and (idx % 3 == 0)) @as(u32, 128) else @as(u32, 256);
        const nsg: u32 = if ((idx % 4) == 0) 2 else 4;
        const K: u32 = 512;

        const x0 = try allocZero(&arena, &.{ M, K }, x_dt);
        const x1 = try allocZero(&arena, &.{ M, K }, x_dt);
        const x2 = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillFloatByDType(x0, 5500 + idx * 7, 1.0);
        fillFloatByDType(x1, 5501 + idx * 7, 1.0);
        fillFloatByDType(x2, 5502 + idx * 7, 1.0);
        fillI8Rand(wq, 5503 + idx * 7);
        fillPosF32Rand(ws, 5504 + idx * 7, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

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
            .{ .name = "XT", .value = .{ .dtype = x_dt } },
            .{ .name = "TY", .value = .{ .dtype = out_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "gemv_m3_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_gemv.zig:609-610`): (ceil(N/bn)*tg_x, 1, 1), tg (tg_x, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x0", "x1", "x2", "wq", "ws" }, &.{"y"}, defs, v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

        const sp: pd.GemvMulti3Spec = .{ .b_blk = b_blk, .is_row_mode = is_row, .nsg = nsg, .n0 = N0, .n01 = N01 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.GemvMulti3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                _ = try pd.encodeGemvMulti3(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
            }
        }.go, .{ &ctx, sp, x0, x1, x2, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }
}

test "gpu-pkg-e-parity: 5c hint8_decode STEP 3, 8, 11, 18 (all 51 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.pkg_e_dispatch;
    const pg = nax_int8.pkg_e_graphs;

    // 1. STEP 3: ALL 18 graphs in FUSED_ROT_S3_TABLE (9 bm1 + 9 bm16)
    for (pg.FUSED_ROT_S3_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 5;
        const N: u32 = if (idx % 2 == 1) 203 else 200; // N=203 exercises BN=8 tail; M=16 exercises full 16KB SMEM bound!
        const is_row: bool = (idx % 2) == 1;
        const b_blk: u32 = switch (idx % 3) {
            0 => 64,
            1 => 128,
            else => 256,
        };
        const K: u32 = 512;

        const x = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = if (is_row) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ K / b_blk, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillFloatByDType(x, 5600 + idx * 5, 1.0);
        fillI8Rand(wq, 5601 + idx * 5);
        fillPosF32Rand(ws, 5602 + idx * 5, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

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
            .{ .name = "TY", .value = .{ .dtype = out_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "s3_frot_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1155-1156`): (ceil(N/bn)*128, 1, 1), tg (128, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "wq", "ws" }, &.{"y"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + bn - 1) / bn) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: pd.FusedRotS3Spec = .{ .b_blk = b_blk, .is_row_mode = is_row };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.FusedRotS3Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeFusedRotS3(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x, wq, ws, y2 });
        try expectBitExact(name, y1, y2);
    }

    // 2. STEP 8: ALL 6 graphs in I8_SMALLM_S8_TABLE (3 bm1 + 3 bm16, NSG=2 & 4)
    for (pg.I8_SMALLM_S8_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 5;
        const N: u32 = if (idx % 2 == 1) 203 else 200; // N=203 exercises BN=8 column tail!
        const K: u32 = 512;
        const nsg: u32 = if ((idx % 2) == 0) 4 else 2;

        const xq = try allocZero(&arena, &.{ M, K }, .int8);
        const xs = try allocZero(&arena, &.{ M, K / 256 }, .float32);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillI8Rand(xq, 5700 + idx * 5);
        fillPosF32Rand(xs, 5701 + idx * 5, 0.03);
        fillI8Rand(wq, 5702 + idx * 5);
        fillPosF32Rand(ws, 5703 + idx * 5, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

        const bn: u32 = nsg * 2;
        const tg_x: u32 = nsg * 32;
        const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 8\n#define IS_ROW_MODE 0\n#define GEMV_NSG {d}\n", .{nsg});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "TY", .value = .{ .dtype = out_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "s8_i8sm_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:2710-2711`): (ceil(N/bn)*tg_x, 1, 1), tg (tg_x, 1, 1).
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

    // 3. STEP 11: ALL 9 graphs in SWIGLU_ROT_S11_TABLE (M=1 and M=4)
    for (pg.SWIGLU_ROT_S11_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const M: u32 = if ((idx % 2) == 0) 1 else 4;
        const N: u32 = 200;

        const x_gu = try allocZero(&arena, &.{ M, 1024 }, x_dt);
        const wq = try allocZero(&arena, &.{ N, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
        fillFloatByDType(x_gu, 5800 + idx * 5, 1.5);
        fillI8Rand(wq, 5801 + idx * 5);
        fillPosF32Rand(ws, 5802 + idx * 5, 0.03);
        fillSentinel(y1, 0xA5);
        fillSentinel(y2, 0x5A);

        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 11\n#define IS_ROW_MODE 0\n", .{sign_lut.SIGN_LUT_HEADER});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x_gu, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "K", .value = .{ .int = 512 } },
            .{ .name = "XT", .value = .{ .dtype = x_dt } },
            .{ .name = "TY", .value = .{ .dtype = out_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "s11_swrot_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:2342-2343`): (ceil(N/8)*128, 1, 1), tg (128, 1, 1).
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

    // 4. STEP 18: ALL 18 graphs in Q4_AFFINE_S18_TABLE across all 3 (STAGE_X, SUM64_TG) modes:
    //    (0,0) direct incl. M=16, N=200 tail; (1,1) staged+sum64; (1,0) staged-only M=2, K=4096!
    for (pg.Q4_AFFINE_S18_TABLE, 0..) |entry, idx| {
        const x_dt = fusionDtToQs(entry.x_dt);
        const sb_dt = fusionDtToQs(entry.sb_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const mode_count: usize = if (entry.staged) 2 else 1;
        for (0..mode_count) |mi| {
            try arena.reset();
            const sum64_tg: bool = entry.staged and (mi == 0);
            const M: u32 = if (!entry.staged) (if ((idx % 2) == 0) @as(u32, 16) else @as(u32, 3)) else 2;
            const K: u32 = if (entry.staged and !sum64_tg) 4096 else 512;
            const N: u32 = if (K == 4096) 32 else 200;

            const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
            const w = try allocZero(&arena, &.{ N, K / 8 }, .uint32);
            const scales = try allocZero(&arena, &.{ N, K / 64 }, sb_dt);
            const biases = try allocZero(&arena, &.{ N, K / 64 }, sb_dt);
            const y1 = try allocZero(&arena, &.{ M, N }, out_dt);
            const y2 = try allocZero(&arena, &.{ M, N }, out_dt);
            fillFloatByDType(x_rot, 5900 + idx * 10 + mi, 1.0);
            fillU32Rand(w, 5901 + idx * 10 + mi);
            fillFloatByDType(scales, 5902 + idx * 10 + mi, 0.05);
            fillFloatByDType(biases, 5903 + idx * 10 + mi, 0.05);
            fillSentinel(y1, 0xA5);
            fillSentinel(y2, 0x5A);

            const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 18\n#define STAGE_X {d}\n#define SUM64_TG {d}\n", .{
                @intFromBool(entry.staged), @intFromBool(sum64_tg),
            });
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ x_rot, w, scales, biases };
            const v1_outs = [_]qs.Tensor{y1};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "K_DIM", .value = .{ .int = @intCast(K) } },
                .{ .name = "XT", .value = .{ .dtype = x_dt } },
                .{ .name = "ST", .value = .{ .dtype = sb_dt } },
                .{ .name = "BT", .value = .{ .dtype = sb_dt } },
                .{ .name = "TY", .value = .{ .dtype = out_dt } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "s18_q4aff_{d}_m{d}", .{ idx, mi });
            // Exact v1 grid (`src/w8a8/hint8_decode.zig:2455-2456`): (ceil(N/16)*128, 1, 1), tg (128, 1, 1).
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "w", "scales", "biases" }, &.{"y"}, defs, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 15) / 16) * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });

            const sp: pd.Q4AffineS18Spec = .{ .stage_x = entry.staged, .sum64_tg = sum64_tg };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.Q4AffineS18Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor) !void {
                    _ = try pd.encodeQ4AffineS18(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4);
                }
            }.go, .{ &ctx, sp, x_rot, w, scales, biases, y2 });
            try expectBitExact(name, y1, y2);
        }
    }
}

test "gpu-pkg-e-parity: 5d hint8_decode LM-head STEP 6, 7, 9, 10, 12, 13, 15, 16, 17, 19 (all 48 graphs)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.pkg_e_dispatch;
    const pg = nax_int8.pkg_e_graphs;
    const logit_dts = [_]qs.DType{ .bfloat16, .float16, .float32 };

    // 1. STEP 6: ALL 6 graphs in LMH_S6_TABLE (incl. fast_mode 0..3, B_BLK=64/128/256 in BOTH block & row modes, M=16, VOCAB=203 tail, softcap=+inf/-0.0/30.0)
    for (pg.LMH_S6_TABLE, 0..) |entry, idx| {
        const x_dt = fusionDtToQs(entry.x_dt);
        const fast_list: []const u8 = if (entry.max_m == 1) &.{ 0, 1, 2, 3 } else &.{0};
        for (fast_list) |fm| {
            try arena.reset();
            const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 5;
            const VOCAB: u32 = if ((idx + fm) % 2 == 1) 203 else 200;
            const K: u32 = 512;
            const is_row: bool = ((idx + fm) % 2) == 1;
            const b_blk: u32 = if (fm == 0) switch (idx % 3) {
                0 => 64,
                1 => 128,
                else => 256,
            } else 256;
            const has_mask: bool = ((idx + fm) % 2) == 0;
            const logit_dt = logit_dts[(idx + fm) % 3];
            const softcap: f32 = if (idx == 2 and fm == 0) std.math.inf(f32) else if ((idx + fm) % 3 == 0) 30.0 else if ((idx + fm) % 3 == 1) -0.0 else 0.0;
            const sc = pd.softcapBits(softcap);
            const geom = pd.lmhS6Geometry(b_blk, fm);
            const num_tgs: u32 = (VOCAB + geom.bn - 1) / geom.bn;

            const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
            const wq = try allocZero(&arena, &.{ VOCAB, K }, .int8);
            const ws = if (is_row) try allocZero(&arena, &.{VOCAB}, .float32) else try allocZero(&arena, &.{ K / b_blk, VOCAB }, .float32);
            const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
            const ov1 = try allocZero(&arena, &.{ M, num_tgs }, .float32);
            const oi1 = try allocZero(&arena, &.{ M, num_tgs }, .int32);
            const ov2 = try allocZero(&arena, &.{ M, num_tgs }, .float32);
            const oi2 = try allocZero(&arena, &.{ M, num_tgs }, .int32);
            fillFloatByDType(x_rot, 6000 + idx * 10 + fm, 1.0);
            fillI8Rand(wq, 6001 + idx * 10 + fm);
            fillPosF32Rand(ws, 6002 + idx * 10 + fm, 0.04);
            fillMaskSparse(mask, 6003 + idx * 10 + fm);
            fillSentinel(ov1, 0xA5);
            fillSentinel(oi1, 0xA5);
            fillSentinel(ov2, 0x5A);
            fillSentinel(oi2, 0x5A);

            const rpt: u32 = if (fm == 1 or fm == 2) 2 else 1;
            const pair_v: u32 = if (fm == 3) 1 else 0;
            const defs = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 6\n#define IS_ROW_MODE {d}\n#define BMAX_NSG {d}\n#define BMAX_RPT {d}\n#define BMAX_PAIR {d}\n", .{
                @intFromBool(is_row), geom.nsg, rpt, pair_v,
            });
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ x_rot, wq, ws, mask };
            const v1_outs = [_]qs.Tensor{ ov1, oi1 };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(M) } },
                .{ .name = "B_BLK", .value = .{ .int = @intCast(b_blk) } },
                .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(has_mask) } },
                .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(num_tgs) } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } },
                .{ .name = "XT", .value = .{ .dtype = x_dt } },
                .{ .name = "TY", .value = .{ .dtype = logit_dt } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "lmh_s6_{d}_fm{d}", .{ idx, fm });
            // Exact v1 grid (`src/w8a8/hint8_decode.zig:1327-1328`): (num_tgs * tg_x, 1, 1), tg (tg_x, 1, 1).
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws", "mask" }, &.{ "out_v", "out_i" }, defs, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            const tg_x: u32 = geom.nsg * 32;
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ num_tgs * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });

            const sp: pd.LmhS6Spec = .{ .b_blk = b_blk, .vocab = VOCAB, .is_row_mode = is_row, .has_mask = has_mask, .fast_mode = fm, .logit_dt = logit_dt, .softcap = softcap };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS6Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                    _ = try pd.encodeLmhS6(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
                }
            }.go, .{ &ctx, sp, x_rot, wq, ws, mask, ov2, oi2 });
            try expectBitExact(name, ov1, ov2);
            try expectBitExact(name, oi1, oi2);
        }
    }

    // 2. STEP 7: block argmax shard reduce (1/1 graph)
    {
        try arena.reset();
        const M: u32 = 3;
        const NUM_TGS: u32 = 17;
        const SHARDS: u32 = 4;
        const VOCAB: u32 = 200;
        const ov = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS }, .int32);
        const pm1 = try allocZero(&arena, &.{ M, SHARDS, 4 }, .float32);
        const pm2 = try allocZero(&arena, &.{ M, SHARDS, 4 }, .float32);
        fillF32Rand(ov, 6100, 10.0);
        for (oi.hostSlice(i32).?, 0..) |*iv, i| iv.* = @intCast((i * 11) % VOCAB);
        fillSentinel(pm1, 0xA5);
        fillSentinel(pm2, 0x5A);

        const v1_ins = [_]qs.Tensor{ ov, oi };
        const v1_outs = [_]qs.Tensor{pm1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "SHARDS", .value = .{ .int = @intCast(SHARDS) } },
        };
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1223-1224`): (shards * 256, M, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, "lmh_s7", &.{ "out_v", "out_i" }, &.{"pmass"}, "#define HINT8_STEP 7\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ SHARDS * 256, M, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS7Spec = .{ .vocab = VOCAB, .shards = SHARDS };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS7Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor) !void {
                _ = try pd.encodeLmhS7(c.dev, &c.pipelines, enc, s, a0, a1, a2);
            }
        }.go, .{ &ctx, sp, ov, oi, pm2 });
        try expectBitExact("lmh_s7", pm1, pm2);
    }

    // 3. STEP 9: HINT8 -> symmetric Q4-G64 weight conversion (1/1 graph)
    {
        try arena.reset();
        const N: u32 = 200;
        const K: u32 = 512;
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const wq4_1 = try allocZero(&arena, &.{ N, K / 2 }, .uint8);
        const ws4_1 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        const wq4_2 = try allocZero(&arena, &.{ N, K / 2 }, .uint8);
        const ws4_2 = try allocZero(&arena, &.{ N, K / 64 }, .float16);
        fillI8Rand(wq, 6110);
        fillPosF32Rand(ws, 6111, 0.05);
        fillSentinel(wq4_1, 0xA5);
        fillSentinel(ws4_1, 0xA5);
        fillSentinel(wq4_2, 0x5A);
        fillSentinel(ws4_2, 0x5A);

        const v1_ins = [_]qs.Tensor{ wq, ws };
        const v1_outs = [_]qs.Tensor{ wq4_1, ws4_1 };
        const total_g: u32 = N * (K / 64);
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1400-1401`): (ceil(total_g/256)*256, 1, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, "lmh_s9", &.{ "wq", "ws" }, &.{ "wq_q4", "ws_q4" }, "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &.{});
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((total_g + 255) / 256) * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeLmhS9(c.dev, &c.pipelines, enc, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, wq, ws, wq4_2, ws4_2 });
        try expectBitExact("lmh_s9_q", wq4_1, wq4_2);
        try expectBitExact("lmh_s9_s", ws4_1, ws4_2);
    }

    // 4. STEP 10: ALL 6 graphs in LMH_S10_TABLE (incl. M=16, VOCAB=203 tail, softcap=+inf)
    for (pg.LMH_S10_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 5;
        const VOCAB: u32 = if (idx % 2 == 1) 203 else 200;
        const K: u32 = 512;
        const NUM_TGS: u32 = (VOCAB + 31) / 32;
        const has_mask: bool = (idx % 2) == 0;
        const logit_dt = logit_dts[idx % 3];
        const softcap: f32 = if (idx == 5) std.math.inf(f32) else if ((idx % 2) == 0) 30.0 else 0.0;
        const sc = pd.softcapBits(softcap);

        const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq_q4 = try allocZero(&arena, &.{ VOCAB, K / 2 }, .uint8);
        const ws_q4 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov1 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const oi1 = try allocZero(&arena, &.{ M, NUM_TGS }, .int32);
        const ov2 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const oi2 = try allocZero(&arena, &.{ M, NUM_TGS }, .int32);
        fillFloatByDType(x_rot, 6200 + idx * 5, 1.0);
        fillU8Rand(wq_q4, 6201 + idx * 5);
        fillF16Rand(ws_q4, 6202 + idx * 5, 0.05);
        fillMaskSparse(mask, 6203 + idx * 5);
        fillSentinel(ov1, 0xA5);
        fillSentinel(oi1, 0xA5);
        fillSentinel(ov2, 0x5A);
        fillSentinel(oi2, 0x5A);

        const v1_ins = [_]qs.Tensor{ x_rot, wq_q4, ws_q4, mask };
        const v1_outs = [_]qs.Tensor{ ov1, oi1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } },
            .{ .name = "XT", .value = .{ .dtype = x_dt } },
            .{ .name = "TY", .value = .{ .dtype = logit_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "lmh_s10_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1473-1474`): (num_tgs * 256, 1, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i" }, "#define HINT8_STEP 10\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS10Spec = .{ .vocab = VOCAB, .has_mask = has_mask, .logit_dt = logit_dt, .softcap = softcap };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS10Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                _ = try pd.encodeLmhS10(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
            }
        }.go, .{ &ctx, sp, x_rot, wq_q4, ws_q4, mask, ov2, oi2 });
        try expectBitExact(name, ov1, ov2);
        try expectBitExact(name, oi1, oi2);
    }

    // 5. STEP 12: ALL 6 graphs in LMH_S12_TABLE (incl. M=16, VOCAB=203 tail)
    for (pg.LMH_S12_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const M: u32 = if (entry.max_m == 1) 1 else if (idx % 2 == 0) 16 else 4;
        const VOCAB: u32 = if (idx % 2 == 1) 203 else 200;
        const K: u32 = 512;
        const TOPK: u32 = 5;
        const NUM_TGS: u32 = (VOCAB + 31) / 32;
        const has_mask: bool = (idx % 2) == 1;
        const logit_dt = logit_dts[idx % 3];
        const softcap: f32 = if ((idx % 2) == 0) 25.0 else 0.0;
        const sc = pd.softcapBits(softcap);

        const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
        const wq_q4 = try allocZero(&arena, &.{ VOCAB, K / 2 }, .uint8);
        const ws_q4 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov1 = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .float32);
        const oi1 = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .int32);
        const om1 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const os1 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const ov2 = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .float32);
        const oi2 = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .int32);
        const om2 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const os2 = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        fillFloatByDType(x_rot, 6300 + idx * 5, 1.0);
        fillU8Rand(wq_q4, 6301 + idx * 5);
        fillF16Rand(ws_q4, 6302 + idx * 5, 0.05);
        fillMaskSparse(mask, 6303 + idx * 5);
        fillSentinel(ov1, 0xA5);
        fillSentinel(oi1, 0xA5);
        fillSentinel(om1, 0xA5);
        fillSentinel(os1, 0xA5);
        fillSentinel(ov2, 0x5A);
        fillSentinel(oi2, 0x5A);
        fillSentinel(om2, 0x5A);
        fillSentinel(os2, 0x5A);

        const v1_ins = [_]qs.Tensor{ x_rot, wq_q4, ws_q4, mask };
        const v1_outs = [_]qs.Tensor{ ov1, oi1, om1, os1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = @intCast(M) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } },
            .{ .name = "XT", .value = .{ .dtype = x_dt } },
            .{ .name = "TY", .value = .{ .dtype = logit_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "lmh_s12_{d}", .{idx});
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1571-1572`): (num_tgs * 256, 1, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q4", "ws_q4", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, "#define HINT8_STEP 12\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS12Spec = .{ .vocab = VOCAB, .topk = TOPK, .has_mask = has_mask, .logit_dt = logit_dt, .softcap = softcap };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS12Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor) !void {
                _ = try pd.encodeLmhS12(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }.go, .{ &ctx, sp, x_rot, wq_q4, ws_q4, mask, ov2, oi2, om2, os2 });
        try expectBitExact(name, ov1, ov2);
        try expectBitExact(name, oi1, oi2);
        try expectBitExact(name, om1, om2);
        try expectBitExact(name, os1, os2);
    }

    // 6. STEP 13: Q4-G64 Top-K Pass 2 (1/1 graph)
    {
        try arena.reset();
        const M: u32 = 3;
        const NUM_TGS: u32 = 12;
        const TOPK: u32 = 6;
        const VOCAB: u32 = 384;
        const ov = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS, TOPK }, .int32);
        const om = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const os = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const id1 = try allocZero(&arena, &.{ M, TOPK }, .int32);
        const lp1 = try allocZero(&arena, &.{ M, TOPK }, .float32);
        const id2 = try allocZero(&arena, &.{ M, TOPK }, .int32);
        const lp2 = try allocZero(&arena, &.{ M, TOPK }, .float32);
        // Populate sorted-descending per-TG top-K entries matching STEP 12 output contract
        const ovs = ov.hostSlice(f32).?;
        const ois = oi.hostSlice(i32).?;
        for (0..M) |m_i| {
            for (0..NUM_TGS) |tg_i| {
                for (0..TOPK) |k_i| {
                    const idx_f = (m_i * NUM_TGS + tg_i) * TOPK + k_i;
                    ovs[idx_f] = 10.0 - @as(f32, @floatFromInt(k_i)) * 0.7 - @as(f32, @floatFromInt((tg_i * 5 + m_i * 3) % 11)) * 0.13;
                    ois[idx_f] = @intCast((tg_i * 32 + k_i) % VOCAB);
                }
            }
        }
        fillF32Rand(om, 6350, 5.0);
        fillPosF32Rand(os, 6351, 3.0);
        fillSentinel(id1, 0xA5);
        fillSentinel(lp1, 0xA5);
        fillSentinel(id2, 0x5A);
        fillSentinel(lp2, 0x5A);

        const v1_ins = [_]qs.Tensor{ ov, oi, om, os };
        const v1_outs = [_]qs.Tensor{ id1, lp1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
        };
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1618-1619`): (256, M, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, "lmh_s13", &.{ "out_v", "out_i", "out_max", "out_sum" }, &.{ "top_ids", "top_lps" }, "#define HINT8_STEP 13\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ 256, M, 1 }, [3]u32{ 256, 1, 1 } });

        const sp: pd.LmhS13Spec = .{ .vocab = VOCAB, .topk = TOPK };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS13Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                _ = try pd.encodeLmhS13(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
            }
        }.go, .{ &ctx, sp, ov, oi, om, os, id2, lp2 });
        try expectBitExact("lmh_s13_ids", id1, id2);
        try expectBitExact("lmh_s13_lps", lp1, lp2);
    }

    // 7. STEP 15: ALL 4 graphs in LMH_S15_TABLE (W2A16 x BN=64/128 x LSE=0/1; W2A8 removed as unused),
    //    testing M=70 (> 64!) plus TOP_K_P1=1 (`TOP_K_P1_IS_1=1`), HAS_MASK=1, SOFTCAP=30.0, vocab=200 tail!
    for (pg.LMH_S15_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const M: u32 = 70; // > 64: tests multi-chunk M loop on both BN=64 & BN=128 W2A16!
        const VOCAB: u32 = 200;
        const K: u32 = 256;
        const NUM_TGS: u32 = (VOCAB + entry.bn - 1) / entry.bn;
        const topk_p1: u32 = if (!entry.need_lse and (idx % 4 == 0)) 1 else 4;
        const has_mask: bool = (idx % 2) == 1;
        const logit_dt = logit_dts[idx % 3];
        const softcap: f32 = if ((idx % 2) == 0) 30.0 else 0.0;
        const sc = pd.softcapBits(softcap);

        const x_in = try allocZero(&arena, &.{ M, K }, .float16);
        const wq_q2 = try allocZero(&arena, &.{ VOCAB, K / 4 }, .uint8);
        const ws_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const wb_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov1 = if (topk_p1 == 1 and !entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else try allocZero(&arena, &.{ M, NUM_TGS, topk_p1 }, .float32);
        const oi1 = if (topk_p1 == 1 and !entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .int32) else try allocZero(&arena, &.{ M, NUM_TGS, topk_p1 }, .int32);
        const ov2 = if (topk_p1 == 1 and !entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else try allocZero(&arena, &.{ M, NUM_TGS, topk_p1 }, .float32);
        const oi2 = if (topk_p1 == 1 and !entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .int32) else try allocZero(&arena, &.{ M, NUM_TGS, topk_p1 }, .int32);
        const om1: ?qs.Tensor = if (entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;
        const os1: ?qs.Tensor = if (entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;
        const om2: ?qs.Tensor = if (entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;
        const os2: ?qs.Tensor = if (entry.need_lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;

        fillF16Rand(x_in, 6400 + idx * 7, 1.0);
        fillU8Rand(wq_q2, 6402 + idx * 7);
        fillF16Rand(ws_q2, 6403 + idx * 7, 0.04);
        fillF16Rand(wb_q2, 6404 + idx * 7, 0.04);
        fillMaskSparse(mask, 6405 + idx * 7);
        fillSentinel(ov1, 0xA5);
        fillSentinel(oi1, 0xA5);
        fillSentinel(ov2, 0x5A);
        fillSentinel(oi2, 0x5A);
        if (entry.need_lse) {
            fillSentinel(om1.?, 0xA5);
            fillSentinel(os1.?, 0xA5);
            fillSentinel(om2.?, 0x5A);
            fillSentinel(os2.?, 0x5A);
        }

        const v1_mode_def: []const u8 = if (entry.bn == 64) "#define Q2_WIDE_NAX_M128_BN64 1\n" else "#define Q2_WIDE_NAX_M128 1\n";
        const eff_k1: u32 = @intFromBool(!entry.need_lse and topk_p1 == 1);
        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n{s}#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n", .{
            v1_mpp, v1_mode_def, @intFromBool(entry.need_lse), eff_k1,
        });
        defer alloc.free(hdr);

        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "lmh_s15_{d}", .{idx});
        const v1_ins = [_]qs.Tensor{ x_in, wq_q2, ws_q2, wb_q2, mask };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(topk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = logit_dt } },
        };
        const v1_tg_x: u32 = if (entry.bn == 128) 256 else 128; // Q2_WIDE_NAX_M128 uses NSG=8 (256); BN64 uses NSG=4 (128)
        if (entry.need_lse) {
            const v1_outs = [_]qs.Tensor{ ov1, oi1, om1.?, os1.? };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * v1_tg_x, 1, 1 }, [3]u32{ v1_tg_x, 1, 1 } });
        } else {
            const v1_outs = [_]qs.Tensor{ ov1, oi1 };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * v1_tg_x, 1, 1 }, [3]u32{ v1_tg_x, 1, 1 } });
        }

        const sp: pd.LmhS15Spec = .{
            .bn = entry.bn,
            .need_lse = entry.need_lse,
            .vocab = VOCAB,
            .topk_p1 = topk_p1,
            .has_mask = has_mask,
            .logit_dt = logit_dt,
            .softcap = softcap,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS15Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: ?qs.Tensor, a8: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7, a8);
            }
        }.go, .{ &ctx, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov2, oi2, om2, os2 });
        try expectBitExact(name, ov1, ov2);
        try expectBitExact(name, oi1, oi2);
        if (entry.need_lse) {
            try expectBitExact(name, om1.?, om2.?);
            try expectBitExact(name, os1.?, os2.?);
        }
    }

    // 7b. STEP 15 Q2_WIDE_NAX 4-tile M-chunk parity vs verbatim v1 `#define Q2_WIDE_NAX 1` (M=64 & M=70, LSE=0/1)
    for ([_]struct { m: u32, need_lse: bool, topk_p1: u32, has_mask: bool }{
        .{ .m = 64, .need_lse = false, .topk_p1 = 4, .has_mask = true },
        .{ .m = 70, .need_lse = true, .topk_p1 = 4, .has_mask = false },
        .{ .m = 64, .need_lse = false, .topk_p1 = 1, .has_mask = false },
    }, 0..) |cs, cidx| {
        try arena.reset();
        const VOCAB: u32 = 200;
        const K: u32 = 512;
        const NUM_TGS: u32 = (VOCAB + 127) / 128;
        const topk1 = (!cs.need_lse and cs.topk_p1 == 1);
        const x_in = try allocZero(&arena, &.{ cs.m, K }, .float16);
        const wq_q2 = try allocZero(&arena, &.{ VOCAB, K / 4 }, .uint8);
        const ws_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const wb_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov1 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .float32, 0xA5);
        const oi1 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .int32, 0xA5) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .int32, 0xA5);
        const ov2 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .float32, 0x5A);
        const oi2 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .int32, 0x5A) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .int32, 0x5A);
        const om1: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else null;
        const os1: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else null;
        const om2: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else null;
        const os2: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else null;

        fillF16Rand(x_in, 6460 + cidx * 7, 1.0);
        fillU8Rand(wq_q2, 6461 + cidx * 7);
        fillF16Rand(ws_q2, 6462 + cidx * 7, 0.04);
        fillF16Rand(wb_q2, 6463 + cidx * 7, 0.04);
        fillMaskSparse(mask, 6464 + cidx * 7);

        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_NAX 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n", .{
            v1_mpp, @intFromBool(cs.need_lse), @intFromBool(topk1),
        });
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x_in, wq_q2, ws_q2, wb_q2, mask };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(cs.has_mask) } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(cs.topk_p1) } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "lmh_s15_q2_wide_nax_{d}", .{cidx});
        if (cs.need_lse) {
            const v1_outs = [_]qs.Tensor{ ov1, oi1, om1.?, os1.? };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });
        } else {
            const v1_outs = [_]qs.Tensor{ ov1, oi1 };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 128, 1, 1 }, [3]u32{ 128, 1, 1 } });
        }

        const sp: pd.LmhS15Spec = .{
            .bn = 128,
            .need_lse = cs.need_lse,
            .vocab = VOCAB,
            .topk_p1 = cs.topk_p1,
            .has_mask = cs.has_mask,
            .logit_dt = .bfloat16,
            .softcap = 0.0,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS15Spec, a0: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor, a8: ?qs.Tensor, a9: ?qs.Tensor) !void {
                _ = try pd.encodeLmhS15(c.dev, &c.pipelines, enc, s, a0, a2, a3, a4, a5, a6, a7, a8, a9);
            }
        }.go, .{ &ctx, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov2, oi2, om2, os2 });
        try expectBitExact(name, ov1, ov2);
        try expectBitExact(name, oi1, oi2);
        if (cs.need_lse) {
            try expectBitExact(name, om1.?, om2.?);
            try expectBitExact(name, os1.?, os2.?);
        }
    }

    // 7c. STEP 15 SIMT GEMV (`q2Top32GemvKernel`, M=1..16, STAGE_X=0, SUM64_TG=0|1) &
    //     WideGemv (`q2Top32WideGemvKernel`, M=17..128, WIDE_REG_W=0|1, SUM64_TG=0|1): ALL 6 graphs in LMH_S15_GEMV_TABLE
    {
        const S15GemvCase = struct {
            name: []const u8,
            m: u32,
            k: u32,
            sum64_tg: bool,
            wide_reg_w: bool,
            need_lse: bool,
            topk_p1: u32,
            has_mask: bool,
            logit_dt: qs.DType,
            softcap: f32,
        };
        const cases = [_]S15GemvCase{
            // tm1 (M=1, DS4.1 K=4096 SUM64_TG=0, both LSE=0/1 and TOP_K_P1=1/4)
            .{ .name = "s15_gemv_tm1_k4096_k1", .m = 1, .k = 4096, .sum64_tg = false, .wide_reg_w = false, .need_lse = false, .topk_p1 = 1, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 },
            .{ .name = "s15_gemv_tm1_k4096_lse", .m = 1, .k = 4096, .sum64_tg = false, .wide_reg_w = false, .need_lse = true, .topk_p1 = 4, .has_mask = true, .logit_dt = .bfloat16, .softcap = 30.0 },
            // tm8 M=4..16 (qwen4_hint8 K=2048 SUM64_TG=1 + DS4.1 K=4096 SUM64_TG=0)
            .{ .name = "s15_gemv_m4_k2048_s64_k4", .m = 4, .k = 2048, .sum64_tg = true, .wide_reg_w = false, .need_lse = false, .topk_p1 = 4, .has_mask = true, .logit_dt = .bfloat16, .softcap = 0.0 },
            .{ .name = "s15_gemv_m16_k2048_s64_lse", .m = 16, .k = 2048, .sum64_tg = true, .wide_reg_w = false, .need_lse = true, .topk_p1 = 4, .has_mask = false, .logit_dt = .float16, .softcap = 30.0 },
            .{ .name = "s15_gemv_m11_k4096_s0_k1", .m = 11, .k = 4096, .sum64_tg = false, .wide_reg_w = false, .need_lse = false, .topk_p1 = 1, .has_mask = true, .logit_dt = .float32, .softcap = 0.0 },
            // tm8 WideGemv M=17..128 WIDE_REG_W=0 (DS4.1 K=4096 SUM64_TG=0)
            .{ .name = "s15_wide_w0_m17_k4096_nolse", .m = 17, .k = 4096, .sum64_tg = false, .wide_reg_w = false, .need_lse = false, .topk_p1 = 4, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 },
            .{ .name = "s15_wide_w0_m70_k4096_lse", .m = 70, .k = 4096, .sum64_tg = false, .wide_reg_w = false, .need_lse = true, .topk_p1 = 4, .has_mask = true, .logit_dt = .bfloat16, .softcap = 30.0 },
            // widereg WideGemv M=17..128 WIDE_REG_W=1 (qwen4 K=2048 SUM64_TG=1, LSE=0/1 & TOP_K_P1=1/4)
            .{ .name = "s15_wide_w1_m17_k2048_k1", .m = 17, .k = 2048, .sum64_tg = true, .wide_reg_w = true, .need_lse = false, .topk_p1 = 1, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 },
            .{ .name = "s15_wide_w1_m64_k2048_k4", .m = 64, .k = 2048, .sum64_tg = true, .wide_reg_w = true, .need_lse = false, .topk_p1 = 4, .has_mask = true, .logit_dt = .float16, .softcap = 0.0 },
            .{ .name = "s15_wide_w1_m70_k2048_lse", .m = 70, .k = 2048, .sum64_tg = true, .wide_reg_w = true, .need_lse = true, .topk_p1 = 4, .has_mask = true, .logit_dt = .bfloat16, .softcap = 30.0 },
        };
        for (cases, 0..) |cs, cidx| {
            try arena.reset();
            const VOCAB: u32 = 200;
            const NUM_TGS: u32 = (VOCAB + 127) / 128;
            const topk1 = (!cs.need_lse and cs.topk_p1 == 1);
            const sc = pd.softcapBits(cs.softcap);

            const x_in = try allocZero(&arena, &.{ cs.m, cs.k }, .float16);
            const wq_q2 = try allocZero(&arena, &.{ VOCAB, cs.k / 4 }, .uint8);
            const ws_q2 = try allocZero(&arena, &.{ VOCAB, cs.k / 64 }, .float16);
            const wb_q2 = try allocZero(&arena, &.{ VOCAB, cs.k / 64 }, .float16);
            const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
            const ov1 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .float32, 0xA5);
            const oi1 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .int32, 0xA5) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .int32, 0xA5);
            const ov2 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .float32, 0x5A);
            const oi2 = if (topk1) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .int32, 0x5A) else try allocSentinel(&arena, &.{ cs.m, NUM_TGS, cs.topk_p1 }, .int32, 0x5A);
            const om1: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else null;
            const os1: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0xA5) else null;
            const om2: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else null;
            const os2: ?qs.Tensor = if (cs.need_lse) try allocSentinel(&arena, &.{ cs.m, NUM_TGS }, .float32, 0x5A) else null;

            fillF16Rand(x_in, 6500 + cidx * 7, 1.0);
            fillU8Rand(wq_q2, 6501 + cidx * 7);
            fillF16Rand(ws_q2, 6502 + cidx * 7, 0.04);
            fillF16Rand(wb_q2, 6503 + cidx * 7, 0.04);
            fillMaskSparse(mask, 6504 + cidx * 7);

            const is_wide = cs.m > 16;
            const hdr = if (is_wide)
                try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 1\n#define WIDE_REG_W {d}\n#define SUM64_TG {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n", .{
                    @intFromBool(cs.wide_reg_w), @intFromBool(cs.sum64_tg), @intFromBool(cs.need_lse), @intFromBool(topk1),
                })
            else
                try std.fmt.allocPrint(alloc, "#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_M 0\n#define STAGE_X 0\n#define SUM64_TG {d}\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 {d}\n", .{
                    @intFromBool(cs.sum64_tg), @intFromBool(cs.need_lse), @intFromBool(topk1),
                });
            defer alloc.free(hdr);

            const v1_ins = [_]qs.Tensor{ x_in, wq_q2, ws_q2, wb_q2, mask };
            var targs_buf: [10]qmlx.custom_kernel.TemplateBinding = undefined;
            var nt: usize = 0;
            if (!is_wide) {
                targs_buf[nt] = .{ .name = "BM", .value = .{ .int = @intCast(cs.m) } };
                nt += 1;
            } else if (cs.wide_reg_w) {
                targs_buf[nt] = .{ .name = "WIDE_CAP", .value = .{ .int = if (cs.m <= 80) 80 else 128 } };
                nt += 1;
            }
            targs_buf[nt] = .{ .name = "HAS_MASK", .value = .{ .int = @intFromBool(cs.has_mask) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(cs.topk_p1) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } };
            nt += 1;
            targs_buf[nt] = .{ .name = "XT", .value = .{ .dtype = .float16 } };
            nt += 1;
            targs_buf[nt] = .{ .name = "TY", .value = .{ .dtype = cs.logit_dt } };
            nt += 1;
            const targs = targs_buf[0..nt];

            // Exact v1 grid (`src/w8a8/hint8_decode.zig:1945,2002-2003`): (num_tgs * 256, 1, 1), tg (256, 1, 1).
            if (cs.need_lse) {
                const v1_outs = [_]qs.Tensor{ ov1, oi1, om1.?, os1.? };
                var c1 = try compileV1(alloc, &ctx, cs.name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i", "out_max", "out_sum" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, targs);
                defer c1.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });
            } else {
                const v1_outs = [_]qs.Tensor{ ov1, oi1 };
                var c1 = try compileV1(alloc, &ctx, cs.name, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, targs);
                defer c1.deinit(alloc);
                try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ NUM_TGS * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });
            }

            const sp: pd.LmhS15GemvSpec = .{
                .need_lse = cs.need_lse,
                .sum64_tg = cs.sum64_tg,
                .wide_reg_w = cs.wide_reg_w,
                .vocab = VOCAB,
                .topk_p1 = cs.topk_p1,
                .has_mask = cs.has_mask,
                .logit_dt = cs.logit_dt,
                .softcap = cs.softcap,
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS15GemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: ?qs.Tensor, a8: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS15Gemv(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7, a8);
                }
            }.go, .{ &ctx, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov2, oi2, om2, os2 });
            try expectBitExact(cs.name, ov1, ov2);
            try expectBitExact(cs.name, oi1, oi2);
            if (cs.need_lse) {
                try expectBitExact(cs.name, om1.?, om2.?);
                try expectBitExact(cs.name, os1.?, os2.?);
            }
        }
    }

    // 8. STEP 16: Q2-G64 fast greedy argmax merge (1/1 graph)
    {
        try arena.reset();
        const M: u32 = 4;
        const NUM_TGS: u32 = 300;
        const VOCAB: u32 = 200;
        const ov = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS }, .int32);
        const id1 = try allocZero(&arena, &.{M}, .int32);
        const id2 = try allocZero(&arena, &.{M}, .int32);
        fillF32Rand(ov, 6500, 12.0);
        for (oi.hostSlice(i32).?, 0..) |*iv, i| iv.* = @intCast((i * 17) % VOCAB);
        fillSentinel(id1, 0xA5);
        fillSentinel(id2, 0x5A);

        const v1_ins = [_]qs.Tensor{ ov, oi };
        const v1_outs = [_]qs.Tensor{id1};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
        };
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:2281-2282`): (256, M, 1), tg (256, 1, 1).
        var c1 = try compileV1(alloc, &ctx, "lmh_s16", &.{ "out_v", "out_i" }, &.{"top_ids"}, "#define HINT8_STEP 16\n#define IS_ROW_MODE 0\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ 256, M, 1 }, [3]u32{ 256, 1, 1 } });

        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, v: u32, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor) !void {
                _ = try pd.encodeLmhS16(c.dev, &c.pipelines, enc, v, a0, a1, a2);
            }
        }.go, .{ &ctx, VOCAB, ov, oi, id2 });
        try expectBitExact("lmh_s16", id1, id2);
    }

    // 9. STEP 17: ALL 9 graphs in LMH_S17_TABLE (f16/bf16/f32 x lse/topk/greedy)
    //    Includes: real K_LOC=8 per-thread overflow (NUM_TGS=640 -> 10 candidates per thread > 8,
    //    with the 9th candidate in thread 0's stride given a dominant HINT8 weight row so any
    //    K_LOC>=9 implementation ranks it #1 and fails bit-exact parity!), non-finite `out_sum`
    //    (`+INF`/`NaN`) testing `isfinite(bs)`, `RERANK_K=16` greedy, `IS_ROW_MODE=1`, and
    //    softcap > 0 / +inf / -0.0f.
    for (pg.LMH_S17_TABLE, 0..) |entry, idx| {
        const rk_list: []const u32 = if (entry.mode == .greedy) &.{ 32, 16 } else &.{32};
        for (rk_list) |rk| {
            try arena.reset();
            const x_dt = fusionDtToQs(entry.x_dt);
            const M: u32 = 2;
            const VOCAB: u32 = 200;
            const K: u32 = 256;
            const NUM_TGS: u32 = 640; // 640 * 4 = 2560 cands -> 10 per thread (> K_LOC=8!)
            const TOPK_P1: u32 = 4;
            const TOPK: u32 = 8;
            const is_row: bool = ((idx + rk) % 2) == 1;
            const logit_dt = logit_dts[idx % 3];
            const softcap: f32 = if (idx == 4 and rk == 32) std.math.inf(f32) else if ((idx % 3) == 0) 30.0 else if ((idx % 3) == 1) -0.0 else 0.0;
            const sc = pd.softcapBits(softcap);

            const x_rot = try allocZero(&arena, &.{ M, K }, x_dt);
            const wq = try allocZero(&arena, &.{ VOCAB, K }, .int8);
            const ws = if (is_row) try allocZero(&arena, &.{VOCAB}, .float32) else try allocZero(&arena, &.{ K / 256, VOCAB }, .float32);
            const ov = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .float32);
            const oi = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .int32);
            const om: ?qs.Tensor = if (entry.mode == .lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;
            const os: ?qs.Tensor = if (entry.mode == .lse) try allocZero(&arena, &.{ M, NUM_TGS }, .float32) else null;
            const id1 = if (entry.mode == .greedy) try allocZero(&arena, &.{M}, .int32) else try allocZero(&arena, &.{ M, TOPK }, .int32);
            const id2 = if (entry.mode == .greedy) try allocZero(&arena, &.{M}, .int32) else try allocZero(&arena, &.{ M, TOPK }, .int32);
            const lp1: ?qs.Tensor = if (entry.mode == .greedy) null else try allocZero(&arena, &.{ M, TOPK }, .float32);
            const lp2: ?qs.Tensor = if (entry.mode == .greedy) null else try allocZero(&arena, &.{ M, TOPK }, .float32);

            fillFloatByDType(x_rot, 6600 + idx * 10 + rk, 1.0);
            fillI8Rand(wq, 6601 + idx * 10 + rk);
            fillPosF32Rand(ws, 6602 + idx * 10 + rk, 0.04);
            fillF32Rand(ov, 6603 + idx * 10 + rk, 2.0);
            const ois = oi.hostSlice(i32).?;
            const ovs = ov.hostSlice(f32).?;
            for (ois, 0..) |*iv, i| iv.* = @intCast((i * 13) % VOCAB);
            // Plant 10 very high Q2 scores inside thread 0's stride (slot 0..9 -> pos = slot * 256).
            // Slots 2..9 (scores 52..59) fill K_LOC=8; slots 0..1 (scores 50..51) are dropped by K_LOC=8.
            // Give slot 1's token (id_drop=177) a huge positive HINT8 weight & scale so K_LOC>=9 would win #1!
            const id_drop: usize = 177;
            for (wq.hostSlice(i8).?[id_drop * K .. (id_drop + 1) * K]) |*wv| wv.* = 127;
            ws.hostSlice(f32).?[id_drop] = 500.0;
            switch (x_dt) {
                .float16 => {
                    for (x_rot.hostSlice(f16).?[0..K]) |*xv| xv.* = @floatCast(@as(f32, 0.5));
                },
                .bfloat16 => {
                    for (x_rot.hostSlice(u16).?[0..K]) |*xv| xv.* = qs.f32ToBf16(0.5);
                },
                .float32 => {
                    for (x_rot.hostSlice(f32).?[0..K]) |*xv| xv.* = 0.5;
                },
                else => unreachable,
            }
            for (0..M) |m_i| {
                for (0..10) |slot| {
                    const pos = m_i * (NUM_TGS * TOPK_P1) + slot * 256;
                    ovs[pos] = 50.0 + @as(f32, @floatFromInt(slot));
                    ois[pos] = if (slot == 1) @intCast(id_drop) else @intCast((slot * 19 + m_i * 7) % (VOCAB - 30));
                }
            }
            if (entry.mode == .lse) {
                fillF32Rand(om.?, 6604 + idx * 10, 4.0);
                fillPosF32Rand(os.?, 6605 + idx * 10, 5.0);
                // Plant +INF and NaN in `out_sum` to verify `isfinite(bs)` bit-exact match with v1!
                const oss = os.?.hostSlice(f32).?;
                oss[3] = std.math.inf(f32);
                oss[7] = std.math.nan(f32);
                oss[NUM_TGS + 5] = std.math.inf(f32);
            }
            fillSentinel(id1, 0xA5);
            fillSentinel(id2, 0x5A);
            if (lp1) |l| fillSentinel(l, 0xA5);
            if (lp2) |l| fillSentinel(l, 0x5A);

            const mode_defs: []const u8 = switch (entry.mode) {
                .lse => "#define NEED_LSE 1\n",
                .topk => "#define NEED_LSE 0\n#define RETURN_TOPK 1\n",
                .greedy => if (rk == 16) "#define NEED_LSE 0\n#define RERANK_K 16\n" else "#define NEED_LSE 0\n",
            };
            const hdr = try std.fmt.allocPrint(alloc, "#define HINT8_STEP 17\n#define IS_ROW_MODE {d}\n{s}", .{
                @intFromBool(is_row), mode_defs,
            });
            defer alloc.free(hdr);
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
                .{ .name = "TOP_K_P1", .value = .{ .int = @intCast(TOPK_P1) } },
                .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.cap)) } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = @as(i32, @bitCast(sc.inv_cap)) } },
                .{ .name = "XT", .value = .{ .dtype = x_dt } },
                .{ .name = "TY", .value = .{ .dtype = logit_dt } },
            };
            var lbl: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&lbl, "lmh_s17_{d}_rk{d}", .{ idx, rk });
            // Exact v1 grid (`src/w8a8/hint8_decode.zig:2133-2134`): (256, M, 1), tg (256, 1, 1).
            switch (entry.mode) {
                .lse => {
                    const v1_ins = [_]qs.Tensor{ x_rot, wq, ws, ov, oi, om.?, os.? };
                    const v1_outs = [_]qs.Tensor{ id1, lp1.? };
                    var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" }, &.{ "top_ids", "top_lps" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
                    defer c1.deinit(alloc);
                    try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ 256, M, 1 }, [3]u32{ 256, 1, 1 } });
                },
                .topk => {
                    const v1_ins = [_]qs.Tensor{ x_rot, wq, ws, ov, oi };
                    const v1_outs = [_]qs.Tensor{ id1, lp1.? };
                    var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws", "out_v", "out_i" }, &.{ "top_ids", "top_lps" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
                    defer c1.deinit(alloc);
                    try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ 256, M, 1 }, [3]u32{ 256, 1, 1 } });
                },
                .greedy => {
                    const v1_ins = [_]qs.Tensor{ x_rot, wq, ws, ov, oi };
                    const v1_outs = [_]qs.Tensor{id1};
                    var c1 = try compileV1(alloc, &ctx, name, &.{ "x_rot", "wq", "ws", "out_v", "out_i" }, &.{"top_ids"}, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
                    defer c1.deinit(alloc);
                    try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ 256, M, 1 }, [3]u32{ 256, 1, 1 } });
                },
            }

            const sp: pd.LmhS17Spec = .{
                .mode = entry.mode,
                .vocab = VOCAB,
                .num_tgs = NUM_TGS,
                .topk_p1 = TOPK_P1,
                .topk = TOPK,
                .rerank_k = rk,
                .is_row_mode = is_row,
                .logit_dt = logit_dt,
                .softcap = softcap,
            };
            try runOne(&ctx, struct {
                fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS17Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: ?qs.Tensor, a6: ?qs.Tensor, a7: qs.Tensor, a8: ?qs.Tensor) !void {
                    _ = try pd.encodeLmhS17(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7, a8);
                }
            }.go, .{ &ctx, sp, x_rot, wq, ws, ov, oi, om, os, id2, lp2 });
            try expectBitExact(name, id1, id2);
            if (lp1) |l1| try expectBitExact(name, l1, lp2.?);
        }
    }

    // 10. STEP 19: ALL 9 graphs in LMH_S19_TABLE ((bf16,f16,f32) x (bf16,f16,f32)), H_BLK in {64, 128, 256}
    for (pg.LMH_S19_TABLE, 0..) |entry, idx| {
        try arena.reset();
        const x_dt = fusionDtToQs(entry.x_dt);
        const out_dt = fusionDtToQs(entry.out_dt);
        const h_blk: u32 = switch (idx % 3) {
            0 => 64,
            1 => 128,
            else => 256,
        };
        const M: u32 = 3;
        const K: u32 = 1024;
        const nb: u32 = K / h_blk;

        const x = try allocZero(&arena, &.{ M, K }, x_dt);
        const xr1 = try allocZero(&arena, &.{ M, K }, out_dt);
        const xq1 = try allocZero(&arena, &.{ M, K }, .int8);
        const xs1 = try allocZero(&arena, &.{ K / 64, M, 2 }, .float32);
        const xr2 = try allocZero(&arena, &.{ M, K }, out_dt);
        const xq2 = try allocZero(&arena, &.{ M, K }, .int8);
        const xs2 = try allocZero(&arena, &.{ K / 64, M, 2 }, .float32);
        fillFloatByDType(x, 6700 + idx * 5, 2.0);
        // Set row 2 to exact zeros to verify sequential +0.0f lsum & 0.0f amax behavior
        if (x_dt == .float32) {
            for (x.hostSlice(f32).?[2 * K .. 3 * K]) |*v| v.* = -0.0;
        }
        fillSentinel(xr1, 0xA5);
        fillSentinel(xq1, 0xA5);
        fillSentinel(xs1, 0xA5);
        fillSentinel(xr2, 0x5A);
        fillSentinel(xq2, 0x5A);
        fillSentinel(xs2, 0x5A);

        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 19\n#define IS_ROW_MODE 0\n", .{sign_lut.SIGN_LUT_HEADER});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{x};
        const v1_outs = [_]qs.Tensor{ xr1, xq1, xs1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "H_BLK", .value = .{ .int = @intCast(h_blk) } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(v1InvSqrtBits(h_blk))) } },
            .{ .name = "OT", .value = .{ .dtype = out_dt } },
        };
        var lbl: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "lmh_s19_{d}_h{d}", .{ idx, h_blk });
        // Exact v1 grid (`src/w8a8/hint8_decode.zig:1819-1820`): (ceil(nb/4)*128, M, 1), tg (128, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{"x"}, &.{ "x_rot", "xq", "xs_sum" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((nb + 3) / 4) * 128, M, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: pd.LmhS19Spec = .{ .h_blk = h_blk };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS19Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeLmhS19(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x, xr2, xq2, xs2 });
        try expectBitExact(name, xr1, xr2);
        try expectBitExact(name, xq1, xq2);
        try expectBitExact(name, xs1, xs2);
    }
}

test "gpu-pkg-e-parity: 5e Family 5 real compiled kernel-code mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const pd = nax_int8.pkg_e_dispatch;
    var mut_cache = qs.PipelineCache.init(alloc);
    defer mut_cache.deinit();

    // Mutant 1: MoeCoop (`NaxInt8MoeCore::run_v1_coop_fg`) sign flip on scale product
    {
        try arena.reset();
        const xq = try allocZero(&arena, &.{ 16, 256 }, .int8);
        const xs = try allocZero(&arena, &.{ 1, 16 }, .float32);
        const w = try allocZero(&arena, &.{ 1, 128, 256 }, .int8);
        const ws = try allocZero(&arena, &.{ 1, 128, 1 }, .float32);
        const tiles = try allocZero(&arena, &.{ 1, 4 }, .uint32);
        const tcount = try allocZero(&arena, &.{1}, .uint32);
        const y_ok = try allocSentinel(&arena, &.{ 16, 128 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 16, 128 }, .bfloat16, 0x5A);
        fillI8Rand(xq, 6800);
        fillPosF32Rand(xs, 6801, 0.04);
        fillI8Rand(w, 6802);
        fillPosF32Rand(ws, 6803, 0.04);
        const ts = tiles.hostSlice(u32).?;
        ts[0] = 0;
        ts[1] = 0;
        ts[2] = 16;
        ts[3] = 0;
        tcount.hostSlice(u32).?[0] = 1;
        const sp: pd.MoeCoopSpec = .{ .fg = 256, .mapped = false, .n = 128, .k = 256, .max_tiles = 1, .xs_rows = 16 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeMoeCoop(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, null, a6);
            }
        }.go, .{ &ctx, sp, xq, xs, w, ws, tiles, tcount, y_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(200, 128);
        try fc.putUint32(201, 256);
        try fc.putUint32(202, 256);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.MOE_COOP_BUNDLES[0],
            &fc,
            "xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g]",
            "-xs_t[int(idx[1]) * KG + g] * ws_t[int(idx[0]) * KG + g]",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.MoeCoopSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeMoeCoopWithPso(enc, pso, s, a0, a1, a2, a3, a4, a5, null, a6);
            }
        }.go, .{ pso_mut, sp, xq, xs, w, ws, tiles, tcount, y_mut });
        try expectNotEqualBytes("moe_coop_code_mutant", y_ok, y_mut);
    }

    // Mutant 2: MoeGemv (`Hint8MoeV1GemvCore`) sign flip on block scale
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
            alloc,
            ctx.dev,
            &mut_cache,
            pd.MOE_GEMV_BUNDLES[0],
            &fc,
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

    // Mutant 3: LmhS17 (`Q2Top32RerankBlkCore::run_rerank_ext`) drop `isfinite(bs)` check -> caught by +INF `out_sum`!
    {
        try arena.reset();
        const M: u32 = 1;
        const VOCAB: u32 = 64;
        const K: u32 = 256;
        const NUM_TGS: u32 = 4;
        const TOPK_P1: u32 = 4;
        const TOPK: u32 = 4;
        const x_rot = try allocZero(&arena, &.{ M, K }, .float16);
        const wq = try allocZero(&arena, &.{ VOCAB, K }, .int8);
        const ws = try allocZero(&arena, &.{ 1, VOCAB }, .float32);
        const ov = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .int32);
        const om = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const os = try allocZero(&arena, &.{ M, NUM_TGS }, .float32);
        const id_ok = try allocSentinel(&arena, &.{ M, TOPK }, .int32, 0xA5);
        const lp_ok = try allocSentinel(&arena, &.{ M, TOPK }, .float32, 0xA5);
        const id_mut = try allocSentinel(&arena, &.{ M, TOPK }, .int32, 0x5A);
        const lp_mut = try allocSentinel(&arena, &.{ M, TOPK }, .float32, 0x5A);
        fillF16Rand(x_rot, 6820, 1.0);
        fillI8Rand(wq, 6821);
        fillPosF32Rand(ws, 6822, 0.04);
        fillF32Rand(ov, 6823, 3.0);
        for (oi.hostSlice(i32).?, 0..) |*iv, i| iv.* = @intCast((i * 3) % VOCAB);
        fillF32Rand(om, 6824, 2.0);
        fillPosF32Rand(os, 6825, 2.0);
        os.hostSlice(f32).?[1] = std.math.inf(f32);

        const sp: pd.LmhS17Spec = .{ .mode = .lse, .vocab = VOCAB, .num_tgs = NUM_TGS, .topk_p1 = TOPK_P1, .topk = TOPK, .rerank_k = 32, .is_row_mode = false, .logit_dt = .bfloat16, .softcap = 0.0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS17Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor, a8: qs.Tensor) !void {
                _ = try pd.encodeLmhS17(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, a7, a8);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, ov, oi, om, os, id_ok, lp_ok });

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, VOCAB);
        try fc.putUint32(206, K);
        try fc.putUint32(209, 0);
        try fc.putUint32(217, VOCAB);
        try fc.putUint32(218, NUM_TGS);
        try fc.putUint32(220, TOPK);
        try fc.putUint32(221, TOPK_P1);
        try fc.putUint32(223, 0);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S17_BUNDLES[0],
            &fc,
            "if (isfinite(bm) && isfinite(bs) && bs > 0.0f)",
            "if (isfinite(bm) && bs > 0.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS17Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor, a7: qs.Tensor, a8: qs.Tensor) !void {
                _ = try pd.encodeLmhS17WithPso(enc, pso, s, a0, a1, a2, a3, a4, a5, a6, a7, a8);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, ov, oi, om, os, id_mut, lp_mut });
        try expectNotEqualBytes("lmh_s17_isfinite_bs_mutant", lp_ok, lp_mut);
    }

    // Mutant 4: LmhS19 (`Q2W2A8RotQuantCore`) scale factor corruption `0.5f * scale` -> `0.25f * scale`
    {
        try arena.reset();
        const x = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const xr1 = try allocSentinel(&arena, &.{ 2, 512 }, .float16, 0xA5);
        const xq1 = try allocSentinel(&arena, &.{ 2, 512 }, .int8, 0xA5);
        const xs1 = try allocSentinel(&arena, &.{ 8, 2, 2 }, .float32, 0xA5);
        const xr2 = try allocSentinel(&arena, &.{ 2, 512 }, .float16, 0x5A);
        const xq2 = try allocSentinel(&arena, &.{ 2, 512 }, .int8, 0x5A);
        const xs2 = try allocSentinel(&arena, &.{ 8, 2, 2 }, .float32, 0x5A);
        fillBf16Rand(x, 6830, 1.5);
        const sp: pd.LmhS19Spec = .{ .h_blk = 256 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS19Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeLmhS19(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3);
            }
        }.go, .{ &ctx, sp, x, xr1, xq1, xs1 });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, 512);
        try fc.putUint32(208, 256);
        try fc.putUint32(214, quant.pkg_e_dispatch.invSqrtBits(256));
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S19_BUNDLES[1],
            &fc,
            "float2(0.5f * scale, finite_g ? lsum : 0.0f)",
            "float2(0.25f * scale, finite_g ? lsum : 0.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS19Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeLmhS19WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x, xr2, xq2, xs2 });
        try expectNotEqualBytes("lmh_s19_scale_mutant", xs1, xs2);
    }

    // Mutant 5: LmhS17 K_LOC=8 real mutant (shrink K_LOC 8 -> 7 drops 8th candidate in thread 0's stride!)
    {
        try arena.reset();
        const M: u32 = 1;
        const VOCAB: u32 = 200;
        const K: u32 = 256;
        const NUM_TGS: u32 = 640; // 10 candidates per thread
        const TOPK_P1: u32 = 4;
        const TOPK: u32 = 4;
        const x_rot = try allocZero(&arena, &.{ M, K }, .float16);
        const wq = try allocZero(&arena, &.{ VOCAB, K }, .int8);
        const ws = try allocZero(&arena, &.{ 1, VOCAB }, .float32);
        const ov = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS, TOPK_P1 }, .int32);
        const id_ok = try allocSentinel(&arena, &.{ M, TOPK }, .int32, 0xA5);
        const lp_ok = try allocSentinel(&arena, &.{ M, TOPK }, .float32, 0xA5);
        const id_mut = try allocSentinel(&arena, &.{ M, TOPK }, .int32, 0x5A);
        const lp_mut = try allocSentinel(&arena, &.{ M, TOPK }, .float32, 0x5A);
        for (x_rot.hostSlice(f16).?) |*xv| xv.* = @floatCast(@as(f32, 0.5));
        fillI8Rand(wq, 6841);
        fillPosF32Rand(ws, 6842, 0.02);
        fillF32Rand(ov, 6843, 1.0);
        const ois = oi.hostSlice(i32).?;
        const ovs = ov.hostSlice(f32).?;
        for (ois, 0..) |*iv, i| iv.* = @intCast((i * 5) % 150);
        // Slot 2 is the 8th highest in thread 0 (kept by K_LOC=8, dropped by K_LOC=7). Give it huge HINT8 weight!
        const id_8th: usize = 185;
        for (wq.hostSlice(i8).?[id_8th * K .. (id_8th + 1) * K]) |*wv| wv.* = 127;
        ws.hostSlice(f32).?[id_8th] = 500.0;
        for (0..10) |slot| {
            const pos = slot * 256;
            ovs[pos] = 50.0 + @as(f32, @floatFromInt(slot));
            ois[pos] = if (slot == 2) @intCast(id_8th) else @intCast((slot * 11) % 150);
        }
        const sp: pd.LmhS17Spec = .{ .mode = .topk, .vocab = VOCAB, .num_tgs = NUM_TGS, .topk_p1 = TOPK_P1, .topk = TOPK, .rerank_k = 32, .is_row_mode = false, .logit_dt = .bfloat16, .softcap = 0.0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS17Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS17(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, null, null, a5, a6);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, ov, oi, id_ok, lp_ok });
        try std.testing.expectEqual(@as(i32, @intCast(id_8th)), id_ok.hostSlice(i32).?[0]);

        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, VOCAB);
        try fc.putUint32(206, K);
        try fc.putUint32(209, 0);
        try fc.putUint32(217, VOCAB);
        try fc.putUint32(218, NUM_TGS);
        try fc.putUint32(220, TOPK);
        try fc.putUint32(221, TOPK_P1);
        try fc.putUint32(223, 0);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S17_BUNDLES[1],
            &fc,
            "if (fv > lv7 || (fv == lv7 && iv < li7))",
            "if (fv > lv6 || (fv == lv6 && iv < li6))",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS17Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS17WithPso(enc, pso, s, a0, a1, a2, a3, a4, null, null, a5, a6);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, ov, oi, id_mut, lp_mut });
        try expectNotEqualBytes("lmh_s17_kloc8_mutant", id_ok, id_mut);
    }

    // Mutant 6: NaxInt8GemvCore STEP 2 (`GEMV_S2_BUNDLES[0]`) negate dot fold
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .float16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillF16Rand(x_rot, 6850, 1.0);
        fillI8Rand(wq, 6851);
        fillPosF32Rand(ws, 6852, 0.04);
        const sp: pd.GemvStep2Spec = .{ .b_blk = 256, .is_row_mode = false, .nsg = 4, .fast_mode = 0 };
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
            alloc,
            ctx.dev,
            &mut_cache,
            pd.GEMV_S2_BUNDLES[0],
            &fc,
            "return (tnx_fc_n8g_row != 0u) ? (acc + d) : metal::fma(d, ws, acc);",
            "return (tnx_fc_n8g_row != 0u) ? (acc - d) : metal::fma(-d, ws, acc);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, y_mut });
        try expectNotEqualBytes("gemv_s2_code_mutant", y_ok, y_mut);
    }

    // Mutant 7: NaxInt8GenericGemvCore SMEM_X (`GEMV_SMEMX_BUNDLES[0]`) negate dot fold
    {
        try arena.reset();
        const x_rot = try allocZero(&arena, &.{ 1, 512 }, .bfloat16);
        const wq = try allocZero(&arena, &.{ 64, 512 }, .int8);
        const ws = try allocZero(&arena, &.{ 2, 64 }, .float32);
        const y_ok = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0xA5);
        const y_mut = try allocSentinel(&arena, &.{ 1, 64 }, .bfloat16, 0x5A);
        fillBf16Rand(x_rot, 6860, 1.0);
        fillI8Rand(wq, 6861);
        fillPosF32Rand(ws, 6862, 0.04);
        const sp: pd.GemvStep2Spec = .{ .b_blk = 256, .is_row_mode = false, .nsg = 4, .fast_mode = 3 };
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
            alloc,
            ctx.dev,
            &mut_cache,
            pd.GEMV_SMEMX_BUNDLES[0],
            &fc,
            "return (tnx_fc_n8g_row != 0u) ? (acc + d) : metal::fma(d, ws, acc);",
            "return (tnx_fc_n8g_row != 0u) ? (acc - d) : metal::fma(-d, ws, acc);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.GemvStep2Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor) !void {
                _ = try pd.encodeGemvStep2WithPso(enc, pso, s, a0, a1, a2, a3);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, y_mut });
        try expectNotEqualBytes("gemv_smemx_code_mutant", y_ok, y_mut);
    }

    // Mutant 8: Hint8BlockArgmaxCore STEP 6 (`LMH_S6_BUNDLES[0]`) invert argmax comparator
    {
        try arena.reset();
        const VOCAB: u32 = 128;
        const K: u32 = 512;
        const NUM_TGS: u32 = 8;
        const x_rot = try allocZero(&arena, &.{ 1, K }, .float16);
        const wq = try allocZero(&arena, &.{ VOCAB, K }, .int8);
        const ws = try allocZero(&arena, &.{ 2, VOCAB }, .float32);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov_ok = try allocSentinel(&arena, &.{ 1, NUM_TGS }, .float32, 0xA5);
        const oi_ok = try allocSentinel(&arena, &.{ 1, NUM_TGS }, .int32, 0xA5);
        const ov_mut = try allocSentinel(&arena, &.{ 1, NUM_TGS }, .float32, 0x5A);
        const oi_mut = try allocSentinel(&arena, &.{ 1, NUM_TGS }, .int32, 0x5A);
        fillF16Rand(x_rot, 6870, 1.0);
        fillI8Rand(wq, 6871);
        fillPosF32Rand(ws, 6872, 0.04);
        const sp: pd.LmhS6Spec = .{ .b_blk = 256, .vocab = VOCAB, .is_row_mode = false, .has_mask = false, .fast_mode = 0, .logit_dt = .bfloat16, .softcap = 0.0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS6Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                _ = try pd.encodeLmhS6(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5);
            }
        }.go, .{ &ctx, sp, x_rot, wq, ws, mask, ov_ok, oi_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(205, VOCAB);
        try fc.putUint32(206, K);
        try fc.putUint32(208, 256);
        try fc.putUint32(209, 0);
        try fc.putUint32(211, 0);
        try fc.putUint32(217, VOCAB);
        try fc.putUint32(222, 0);
        try fc.putUint32(223, 0);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S6_BUNDLES[0],
            &fc,
            "if (ov > gmx || (ov == gmx && oi < gid))",
            "if (ov < gmx || (ov == gmx && oi < gid))",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS6Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor) !void {
                _ = try pd.encodeLmhS6WithPso(enc, pso, s, a0, a1, a2, a3, a4, a5);
            }
        }.go, .{ pso_mut, sp, x_rot, wq, ws, mask, ov_mut, oi_mut });
        try expectNotEqualBytes("lmh_s6_code_mutant", oi_ok, oi_mut);
    }

    // Mutant 9: Q2G64NaxSmallMCore STEP 15 (`LMH_S15_BUNDLES[0]`) negate score in reduction
    {
        try arena.reset();
        const M: u32 = 4;
        const VOCAB: u32 = 128;
        const K: u32 = 256;
        const NUM_TGS: u32 = 2;
        const x_in = try allocZero(&arena, &.{ M, K }, .float16);
        const wq_q2 = try allocZero(&arena, &.{ VOCAB, K / 4 }, .uint8);
        const ws_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const wb_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov_ok = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .float32, 0xA5);
        const oi_ok = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .int32, 0xA5);
        const ov_mut = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .float32, 0x5A);
        const oi_mut = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .int32, 0x5A);
        fillF16Rand(x_in, 6880, 1.0);
        fillU8Rand(wq_q2, 6881);
        fillF16Rand(ws_q2, 6882, 0.04);
        fillF16Rand(wb_q2, 6883, 0.04);
        const sp: pd.LmhS15Spec = .{ .bn = 64, .need_lse = false, .vocab = VOCAB, .topk_p1 = 4, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS15Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS15(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, null, null);
            }
        }.go, .{ &ctx, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov_ok, oi_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, K);
        try fc.putUint32(217, VOCAB);
        try fc.putUint32(218, NUM_TGS);
        try fc.putUint32(221, 4);
        try fc.putUint32(222, 0);
        try fc.putUint32(223, 0);
        try fc.putUint32(225, 0);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S15_BUNDLES[0],
            &fc,
            "const float sc = scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col];",
            "const float sc = -scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col];",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15Spec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS15WithPso(enc, pso, s, a0, a1, a2, a3, a4, a5, a6, null, null);
            }
        }.go, .{ pso_mut, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov_mut, oi_mut });
        try expectNotEqualBytes("lmh_s15_code_mutant", ov_ok, ov_mut);
    }

    // Mutant 10: Q2G64GemvTop32Core extended STEP 15 SIMT GEMV (`LMH_S15_GEMV_BUNDLES[2]`) negate FMA scale
    {
        try arena.reset();
        const M: u32 = 4;
        const VOCAB: u32 = 200;
        const K: u32 = 512;
        const NUM_TGS: u32 = 2;
        const x_in = try allocZero(&arena, &.{ M, K }, .float16);
        const wq_q2 = try allocZero(&arena, &.{ VOCAB, K / 4 }, .uint8);
        const ws_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const wb_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{VOCAB}, .uint8);
        const ov_ok = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .float32, 0xA5);
        const oi_ok = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .int32, 0xA5);
        const ov_mut = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .float32, 0x5A);
        const oi_mut = try allocSentinel(&arena, &.{ M, NUM_TGS, 4 }, .int32, 0x5A);
        fillF16Rand(x_in, 6890, 1.0);
        fillU8Rand(wq_q2, 6891);
        fillF16Rand(ws_q2, 6892, 0.04);
        fillF16Rand(wb_q2, 6893, 0.04);
        const sp: pd.LmhS15GemvSpec = .{ .need_lse = false, .sum64_tg = true, .wide_reg_w = false, .vocab = VOCAB, .topk_p1 = 4, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: pd.LmhS15GemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS15Gemv(c.dev, &c.pipelines, enc, s, a0, a1, a2, a3, a4, a5, a6, null, null);
            }
        }.go, .{ &ctx, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov_ok, oi_ok });
        var fc: qs.FnConstants = .none;
        try fc.putUint32(206, K);
        try fc.putUint32(216, 1);
        try fc.putUint32(217, VOCAB);
        try fc.putUint32(218, NUM_TGS);
        try fc.putUint32(221, 4);
        try fc.putUint32(222, 0);
        try fc.putUint32(223, 0);
        try fc.putUint32(225, 0);
        const pso_mut = try compileMutatedKernel(
            alloc,
            ctx.dev,
            &mut_cache,
            pd.LMH_S15_GEMV_BUNDLES[2],
            &fc,
            "acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));",
            "acc[ml] = fma(-d, qs_f, fma(sx, qb_f, acc[ml]));",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: pd.LmhS15GemvSpec, a0: qs.Tensor, a1: qs.Tensor, a2: qs.Tensor, a3: qs.Tensor, a4: qs.Tensor, a5: qs.Tensor, a6: qs.Tensor) !void {
                _ = try pd.encodeLmhS15GemvWithPso(enc, pso, s, a0, a1, a2, a3, a4, a5, a6, null, null);
            }
        }.go, .{ pso_mut, sp, x_in, wq_q2, ws_q2, wb_q2, mask, ov_mut, oi_mut });
        try expectNotEqualBytes("lmh_s15_gemv_code_mutant", ov_ok, ov_mut);
    }
}

// ============================================================================
// -Dmicrobench Paired A/B/B/A Speed Gate
// ============================================================================

test "gpu-pkg-e-abba: standard -Dmicrobench paired speed gate" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};

    // Row 1: bf16_moe S1 (M=1, K=2048, INTER=512, TOPK=8, E=16)
    {
        try arena.reset();
        const M: u32 = 1;
        const K: u32 = 2048;
        const INTER: u32 = 512;
        const TOPK: u32 = 8;
        const E: u32 = 16;
        const x = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const w = try allocZero(&arena, &.{ E, 2 * INTER, K }, .bfloat16);
        const inds = try allocZero(&arena, &.{ M, TOPK }, .uint32);
        const out_y = try allocZero(&arena, &.{ M * TOPK, INTER }, .bfloat16);
        fillBf16Rand(x, 8100, 0.5);
        fillBf16Rand(w, 8101, 0.25);
        fillExpertInds(inds, E, 8102);

        const v1_ins = [_]qs.Tensor{ x, w, inds };
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "IND_T", .value = .{ .dtype = .uint32 } },
            .{ .name = "INTER", .value = .{ .int = @intCast(INTER) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
        };
        var c1 = try compileV1(alloc, &ctx, "ab_bf16_moe_s1", &.{ "X", "W", "INDS" }, &.{"ACT"}, "#define BF16_MOE_MODE 1\n", v1_bf16_moe, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const v1_grid = [3]u32{ ((INTER + 7) / 8) * 256, M * TOPK, 1 };
        const sp: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{ .x = x, .w = w, .inds = inds, .act = out_y, .num_experts = E, .inter = INTER, .topk = TOPK };
        const Ctx1 = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: nax_bf16.bf16_moe_decode.S1SwigluSpec };
        const rctx = Ctx1{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "01_bf16_moe_s1_m1_k2048_i512", rctx, struct {
            fn f(a: Ctx1, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx1, enc: *qs.Encoder) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS1Swiglu(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("act", out_y)}, cfg);
    }

    // Row 2: bf16_moe S2 shared (M=1, K_OUT=2048, INTER=512, TOPK=8, E=16)
    {
        try arena.reset();
        const M: u32 = 1;
        const KO: u32 = 2048;
        const INTER: u32 = 512;
        const TOPK: u32 = 8;
        const E: u32 = 16;
        const act = try allocZero(&arena, &.{ M * TOPK, INTER }, .bfloat16);
        const w_dn = try allocZero(&arena, &.{ E, KO, INTER }, .bfloat16);
        const inds = try allocZero(&arena, &.{M * TOPK}, .uint32);
        const scores = try allocZero(&arena, &.{M * TOPK}, .float32);
        const shared = try allocZero(&arena, &.{ M, KO }, .bfloat16);
        const gate_t = try allocZero(&arena, &.{M}, .float32);
        const out_y = try allocZero(&arena, &.{ M, KO }, .bfloat16);
        fillBf16Rand(act, 8200, 0.5);
        fillBf16Rand(w_dn, 8201, 0.25);
        fillExpertInds(inds, E, 8202);
        fillF32Rand(scores, 8203, 0.8);
        fillBf16Rand(shared, 8204, 0.5);
        fillF32Rand(gate_t, 8205, 1.0);

        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores, shared, gate_t };
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "IND_T", .value = .{ .dtype = .uint32 } },
            .{ .name = "ST", .value = .{ .dtype = .float32 } },
            .{ .name = "K_OUT", .value = .{ .int = @intCast(KO) } },
            .{ .name = "INTER", .value = .{ .int = @intCast(INTER) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
        };
        var c2 = try compileV1(alloc, &ctx, "ab_bf16_moe_s2_sh", &.{ "ACT", "W_DN", "INDS", "SCORES", "SHARED", "GATE" }, &.{"OUT"}, "#define BF16_MOE_MODE 2\n#define WITH_SHARED 1\n", v1_bf16_moe, &v1_ins, &v1_outs, &targs);
        defer c2.deinit(alloc);
        const v1_grid = [3]u32{ ((KO + 7) / 8) * 256, M, 1 };
        const sp: nax_bf16.bf16_moe_decode.S2WsumSpec = .{ .act = act, .w_dn = w_dn, .inds = inds, .scores = scores, .shared = shared, .gate = gate_t, .out = out_y, .num_experts = E, .topk = TOPK };
        const Ctx2 = struct { ctx: *qs.Context, c2: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: nax_bf16.bf16_moe_decode.S2WsumSpec };
        const rctx = Ctx2{ .ctx = &ctx, .c2 = c2, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "02_bf16_moe_s2_shared_m1_ko2048_i512", rctx, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c2, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2Wsum(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("out", out_y)}, cfg);
    }

    // Row 3: PLE Mode 3 V2 GateNorm write (M=4, HC=4, H=2048)
    {
        try arena.reset();
        const M: u32 = 4;
        const HC: u32 = 4;
        const H: u32 = 2048;
        const j_out = try allocZero(&arena, &.{ M, (HC + 1) * H }, .bfloat16);
        const st = try allocZero(&arena, &.{ M, HC * H }, .bfloat16);
        const nk = try allocZero(&arena, &.{ HC, H }, .bfloat16);
        const nq = try allocZero(&arena, &.{ HC, H }, .bfloat16);
        const nc = try allocZero(&arena, &.{ HC, H }, .bfloat16);
        const po = try allocZero(&arena, &.{ M, H }, .bfloat16);
        const pi = try allocZero(&arena, &.{ M, HC }, .bfloat16);
        const sgv = try allocZero(&arena, &.{ M, HC * H }, .bfloat16);
        const gvn = try allocZero(&arena, &.{ M, HC * H }, .bfloat16);
        fillBf16Rand(j_out, 8300, 0.5);
        fillBf16Rand(st, 8301, 0.5);
        fillBf16Rand(nk, 8302, 0.3);
        fillBf16Rand(nq, 8303, 0.3);
        fillBf16Rand(nc, 8304, 0.3);
        fillBf16Rand(po, 8305, 0.4);
        fillBf16Rand(pi, 8306, 0.4);

        const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
        const v1_ins = [_]qs.Tensor{ j_out, st, nk, nq, nc, po, pi };
        const v1_outs = [_]qs.Tensor{ sgv, gvn };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HC", .value = .{ .int = @intCast(HC) } },
            .{ .name = "HIDDEN", .value = .{ .int = @intCast(H) } },
            .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
        };
        var c3 = try compileV1(alloc, &ctx, "ab_ple_gn_v2_wr", &.{ "j_out", "stream_in", "norm_key", "norm_query", "norm_conv", "prev_out", "prev_inj" }, &.{ "stream_gv", "gvn" }, "#define PLE_MODE 3\n#define HAS_JOINED 1\n#define HAS_WRITE 1\n", v1_ple, &v1_ins, &v1_outs, &targs);
        defer c3.deinit(alloc);
        const sp: hc.ple_ext.PleGateNormV2Spec = .{ .j_out = j_out, .stream_in = st, .norm_key = nk, .norm_query = nq, .norm_conv = nc, .prev_out = po, .prev_inj = pi, .stream_gv = sgv, .gvn = gvn, .hc = HC, .hidden = H, .eps = 1e-6 };
        const Ctx3 = struct { ctx: *qs.Context, c3: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: hc.ple_ext.PleGateNormV2Spec };
        const rctx = Ctx3{ .ctx = &ctx, .c3 = c3, .ins = &v1_ins, .outs = &v1_outs, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "03_ple_gn_v2_write_m4_h2048", rctx, struct {
            fn f(a: Ctx3, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c3, a.ins, a.outs, .{ HC * 256, M, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx3, enc: *qs.Encoder) !void {
                _ = try hc.ple_ext.encodePleGateNormV2(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{ harness.parityBuffer("sgv", sgv), harness.parityBuffer("gvn", gvn) }, cfg);
    }

    // Row 4: QuantGeneral H=256 B=256 EMIT_ROT=bf16 (M=64, K=2048)
    {
        try arena.reset();
        const M: u32 = 64;
        const K: u32 = 2048;
        const x = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const sgn = try allocZero(&arena, &.{K}, .float32);
        const q = try allocZero(&arena, &.{ M, K }, .int8);
        const s = try allocZero(&arena, &.{ K / 256, M }, .float32);
        const xr = try allocZero(&arena, &.{ M, K }, .bfloat16);
        fillBf16Rand(x, 8400, 2.0);
        fillSignTable(sgn);
        const v1_ins = [_]qs.Tensor{ x, sgn };
        const v1_outs = [_]qs.Tensor{ q, s, xr };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "H", .value = .{ .int = 256 } },
            .{ .name = "B", .value = .{ .int = 256 } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(v1InvSqrtBits(256))) } },
            .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
        };
        var c4 = try compileV1(alloc, &ctx, "ab_qgen_rot_m64_k2048", &.{ "x", "sgn" }, &.{ "q", "s", "x_rot" }, "#define QUANT_FAST 0\n#define EMIT_ROT 1\n", v1_w8a8_quant, &v1_ins, &v1_outs, &targs);
        defer c4.deinit(alloc);
        const sp: quant.QuantGenSpec = .{ .x = x, .sgn = sgn, .q = q, .s = s, .x_rot = xr, .meta = .{ .h_val = 256, .b_val = 256 } };
        const Ctx4 = struct { ctx: *qs.Context, c4: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: quant.QuantGenSpec };
        const rctx = Ctx4{ .ctx = &ctx, .c4 = c4, .ins = &v1_ins, .outs = &v1_outs, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "04_quant_gen_rot_m64_k2048", rctx, struct {
            fn f(a: Ctx4, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c4, a.ins, a.outs, .{ M * 256, 1, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx4, enc: *qs.Encoder) !void {
                _ = try quant.encodeQuantGeneral(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{ harness.parityBuffer("q", q), harness.parityBuffer("s", s), harness.parityBuffer("xr", xr) }, cfg);
    }

    // Row 5: Hint8RotGeneral H=128 f16->bf16 (M=16, K=2048)
    {
        try arena.reset();
        const M: u32 = 16;
        const K: u32 = 2048;
        const x = try allocZero(&arena, &.{ M, K }, .float16);
        const xr = try allocZero(&arena, &.{ M, K }, .bfloat16);
        fillF16Rand(x, 8500, 2.0);
        const v1_ins = [_]qs.Tensor{x};
        const v1_outs = [_]qs.Tensor{xr};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "H_BLK", .value = .{ .int = 128 } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(v1InvSqrtBits(128))) } },
            .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        };
        var c5 = try compileV1(alloc, &ctx, "ab_rot_h128_m16_k2048", &.{"x"}, &.{"x_rot"}, "#define HINT8_STEP 1\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c5.deinit(alloc);
        const sp: quant.Hint8RotGeneralSpec = .{ .x = x, .x_rot = xr, .h_blk = 128 };
        const Ctx5 = struct { ctx: *qs.Context, c5: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: quant.Hint8RotGeneralSpec };
        const rctx = Ctx5{ .ctx = &ctx, .c5 = c5, .ins = &v1_ins, .outs = &v1_outs, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "05_quant_rot_h128_f16_bf16_m16_k2048", rctx, struct {
            fn f(a: Ctx5, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c5, a.ins, a.outs, .{ ((K / 128 + 3) / 4) * 128, M, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx5, enc: *qs.Encoder) !void {
                _ = try quant.encodeHint8RotGeneral(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("xr", xr)}, cfg);
    }

    // Row 6: W8A8FoldSmem layout S (M=256, N=2048, K=2048, FB=256, WROW=0, bf16)
    {
        try arena.reset();
        const M: u32 = 256;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const x = try allocZero(&arena, &.{ M, K }, .int8);
        const w = try allocZero(&arena, &.{ N, K }, .int8);
        const xs = try allocZero(&arena, &.{ K / 256, M }, .float32);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillI8Rand(x, 8600);
        fillI8Rand(w, 8601);
        fillPosF32Rand(xs, 8602, 0.02);
        fillPosF32Rand(ws, 8603, 0.02);
        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define WROW 0\n", .{v1_mpp});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "FB", .value = .{ .int = 256 } },
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        };
        var c6 = try compileV1(alloc, &ctx, "ab_fold_smem_m256_n2048_k2048", &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_w8a8_fold, &v1_ins, &v1_outs, &targs);
        defer c6.deinit(alloc);
        const sp: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y, .meta = .{ .fb = 256, .wrow = false } };
        const Ctx6 = struct { ctx: *qs.Context, c6: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec };
        const rctx = Ctx6{ .ctx = &ctx, .c6 = c6, .ins = &v1_ins, .outs = &v1_outs, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "06_w8a8_fold_smem_m256_n2048_k2048", rctx, struct {
            fn f(a: Ctx6, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c6, a.ins, a.outs, .{ ((N + 127) / 128) * 256, (M + 63) / 64, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx6, enc: *qs.Encoder) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8FoldSmem(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 7: DenseNarrowFused (M=8, N=2048, K=2048, bf16->bf16)
    {
        try arena.reset();
        const M: u32 = 8;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const x = try allocZero(&arena, &.{ M, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{N}, .float32);
        const y = try allocZero(&arena, &.{ M, N }, .bfloat16);
        fillBf16Rand(x, 8700, 1.5);
        fillI8Rand(wq, 8701);
        fillPosF32Rand(ws, 8702, 0.02);
        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define NARROW_OP 3\n#define NSG 4\n", .{v1_mpp});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "MAX_M", .value = .{ .int = 8 } },
        };
        var c7 = try compileV1(alloc, &ctx, "ab_narrow_fused_m8_n2048_k2048", &.{ "x", "wq", "ws" }, &.{"y"}, defs, v1_hint8_decode_narrow, &v1_ins, &v1_outs, &targs);
        defer c7.deinit(alloc);
        const sp: dense_int8.pkg_e_dispatch.NarrowFusedSpec = .{ .x = x, .wq = wq, .ws = ws, .y = y };
        const Ctx7 = struct { ctx: *qs.Context, c7: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: dense_int8.pkg_e_dispatch.NarrowFusedSpec };
        const rctx = Ctx7{ .ctx = &ctx, .c7 = c7, .ins = &v1_ins, .outs = &v1_outs, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "07_narrow_fused_m8_n2048_k2048", rctx, struct {
            fn f(a: Ctx7, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c7, a.ins, a.outs, .{ (N / 64) * 128, 1, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx7, enc: *qs.Encoder) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseNarrowFused(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 8: hint8_moe mode 3 coop (M=64, N=1024, K=2048, FG=256, dir, bf16)
    {
        try arena.reset();
        const pd = nax_int8.pkg_e_dispatch;
        const E: u32 = 4;
        const N: u32 = 1024;
        const K: u32 = 2048;
        const KG: u32 = K / 256;
        const TOTAL: u32 = 64;
        const xq = try allocZero(&arena, &.{ TOTAL, K }, .int8);
        const xs = try allocZero(&arena, &.{ KG, TOTAL }, .float32);
        const w = try allocZero(&arena, &.{ E, N, K }, .int8);
        const ws = try allocZero(&arena, &.{ E, N, KG }, .float32);
        const tiles = try allocZero(&arena, &.{ 1, 4 }, .uint32);
        const tcount = try allocZero(&arena, &.{1}, .uint32);
        const rmap = try allocZero(&arena, &.{8}, .uint32);
        const y = try allocZero(&arena, &.{ TOTAL, N }, .bfloat16);
        fillI8Rand(xq, 8800);
        fillPosF32Rand(xs, 8801, 0.02);
        fillI8Rand(w, 8802);
        fillPosF32Rand(ws, 8803, 0.02);
        const ts = tiles.hostSlice(u32).?;
        ts[0] = 0;
        ts[1] = 0;
        ts[2] = 64;
        ts[3] = 0;
        tcount.hostSlice(u32).?[0] = 1;
        const hdr = try std.fmt.allocPrint(alloc, "#define KERNEL_MODE 3\n{s}\n", .{v1_mpp});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ xq, w, xs, ws, tiles, tcount, rmap };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "FG", .value = .{ .int = 256 } },
            .{ .name = "MAP", .value = .{ .int = 0 } },
        };
        var c8 = try compileV1(alloc, &ctx, "ab_h8_moe_coop", &.{ "XQ", "W", "XS", "WS", "TILES", "TCOUNT", "RMAP" }, &.{"Y"}, hdr, v1_hint8_moe, &v1_ins, &v1_outs, &targs);
        defer c8.deinit(alloc);
        const sp: pd.MoeCoopSpec = .{ .fg = 256, .mapped = false, .n = N, .k = K, .max_tiles = 1, .xs_rows = TOTAL };
        const Ctx8 = struct { ctx: *qs.Context, c8: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.MoeCoopSpec, xq: qs.Tensor, xs: qs.Tensor, w: qs.Tensor, ws: qs.Tensor, tiles: qs.Tensor, tcount: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx8{ .ctx = &ctx, .c8 = c8, .ins = &v1_ins, .outs = &v1_outs, .sp = sp, .xq = xq, .xs = xs, .w = w, .ws = ws, .tiles = tiles, .tcount = tcount, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "08_hint8_moe_coop_dir_m64_n1024_k2048", rctx, struct {
            fn f(a: Ctx8, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c8, a.ins, a.outs, .{ (N / 128) * 256, 1, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx8, enc: *qs.Encoder) !void {
                _ = try pd.encodeMoeCoop(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xq, a.xs, a.w, a.ws, a.tiles, a.tcount, null, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 9: hint8_moe mode 4 gemv (M=1, TOPK=8, N=1024, K=2048, bf16)
    {
        try arena.reset();
        const pd = nax_int8.pkg_e_dispatch;
        const E: u32 = 16;
        const N: u32 = 1024;
        const K: u32 = 2048;
        const TOPK: u32 = 8;
        const x_rot = try allocZero(&arena, &.{ 1, K }, .float32);
        const w = try allocZero(&arena, &.{ E, N, K }, .int8);
        const ws = try allocZero(&arena, &.{ E, N, K / 256 }, .float32);
        const inds = try allocZero(&arena, &.{TOPK}, .uint32);
        const y = try allocZero(&arena, &.{ TOPK, N }, .bfloat16);
        fillF32Rand(x_rot, 8900, 1.0);
        fillI8Rand(w, 8901);
        fillPosF32Rand(ws, 8902, 0.02);
        fillExpertInds(inds, E, 8903);
        const v1_ins = [_]qs.Tensor{ x_rot, w, ws, inds };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 1 } },
        };
        var c9 = try compileV1(alloc, &ctx, "ab_h8_moe_gemv", &.{ "X_ROT", "W", "WS", "INDS" }, &.{"Y"}, "#define KERNEL_MODE 4\n", v1_hint8_moe, &v1_ins, &v1_outs, &targs);
        defer c9.deinit(alloc);
        const sp: pd.MoeGemvSpec = .{ .total_pairs = TOPK, .n = N, .k = K, .topk = TOPK, .is_stage1 = true };
        const Ctx9 = struct { ctx: *qs.Context, c9: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.MoeGemvSpec, x: qs.Tensor, w: qs.Tensor, ws: qs.Tensor, inds: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx9{ .ctx = &ctx, .c9 = c9, .ins = &v1_ins, .outs = &v1_outs, .sp = sp, .x = x_rot, .w = w, .ws = ws, .inds = inds, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "09_hint8_moe_gemv_s1_m1_n1024_k2048", rctx, struct {
            fn f(a: Ctx9, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c9, a.ins, a.outs, .{ (N / 8) * 256, TOPK, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx9, enc: *qs.Encoder) !void {
                _ = try pd.encodeMoeGemv(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.x, a.w, a.ws, a.inds, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 10: hint8_gemv STEP 2 PAIR1 (M=1, N=2048, K=2048, bf16->bf16)
    {
        try arena.reset();
        const pd = nax_int8.pkg_e_dispatch;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const x_rot = try allocZero(&arena, &.{ 1, K }, .bfloat16);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{ K / 256, N }, .float32);
        const y = try allocZero(&arena, &.{ 1, N }, .bfloat16);
        fillBf16Rand(x_rot, 9000, 1.0);
        fillI8Rand(wq, 9001);
        fillPosF32Rand(ws, 9002, 0.02);
        const v1_ins = [_]qs.Tensor{ x_rot, wq, ws };
        const v1_outs = [_]qs.Tensor{y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = 1 } },
            .{ .name = "B_BLK", .value = .{ .int = 256 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c10 = try compileV1(alloc, &ctx, "ab_h8_gemv_s2", &.{ "x_rot", "wq", "ws" }, &.{"y"}, "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 1\n#define GEMV_SMEM_X 0\n", v1_hint8_gemv, &v1_ins, &v1_outs, &targs);
        defer c10.deinit(alloc);
        const sp: pd.GemvStep2Spec = .{ .b_blk = 256, .is_row_mode = false, .nsg = 4, .fast_mode = 2 };
        const Ctx10 = struct { ctx: *qs.Context, c10: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.GemvStep2Spec, x: qs.Tensor, w: qs.Tensor, ws: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx10{ .ctx = &ctx, .c10 = c10, .ins = &v1_ins, .outs = &v1_outs, .sp = sp, .x = x_rot, .w = wq, .ws = ws, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "10_hint8_gemv_s2_pair1_m1_n2048_k2048", rctx, struct {
            fn f(a: Ctx10, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c10, a.ins, a.outs, .{ (N / 8) * 128, 1, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx10, enc: *qs.Encoder) !void {
                _ = try pd.encodeGemvStep2(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.x, a.w, a.ws, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 11: Q4-G64 affine STEP 18 staged+sum64 (M=1, N=2048, K=2048, bf16)
    {
        try arena.reset();
        const pd = nax_int8.pkg_e_dispatch;
        const N: u32 = 2048;
        const K: u32 = 2048;
        const x_rot = try allocZero(&arena, &.{ 1, K }, .bfloat16);
        const w = try allocZero(&arena, &.{ N, K / 8 }, .uint32);
        const scales = try allocZero(&arena, &.{ N, K / 64 }, .bfloat16);
        const biases = try allocZero(&arena, &.{ N, K / 64 }, .bfloat16);
        const y = try allocZero(&arena, &.{ 1, N }, .bfloat16);
        fillBf16Rand(x_rot, 9100, 1.0);
        fillU32Rand(w, 9101);
        fillBf16Rand(scales, 9102, 0.04);
        fillBf16Rand(biases, 9103, 0.04);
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
        var c11 = try compileV1(alloc, &ctx, "ab_q4aff_s18", &.{ "x_rot", "w", "scales", "biases" }, &.{"y"}, "#define HINT8_STEP 18\n#define STAGE_X 1\n#define SUM64_TG 1\n", v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c11.deinit(alloc);
        const sp: pd.Q4AffineS18Spec = .{ .stage_x = true, .sum64_tg = true };
        const Ctx11 = struct { ctx: *qs.Context, c11: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.Q4AffineS18Spec, x: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor };
        const rctx = Ctx11{ .ctx = &ctx, .c11 = c11, .ins = &v1_ins, .outs = &v1_outs, .sp = sp, .x = x_rot, .w = w, .sc = scales, .bi = biases, .y = y };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "11_q4_g64_affine_s18_stg_m1_n2048_k2048", rctx, struct {
            fn f(a: Ctx11, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c11, a.ins, a.outs, .{ (N / 16) * 128, 1, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx11, enc: *qs.Encoder) !void {
                _ = try pd.encodeQ4AffineS18(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.x, a.w, a.sc, a.bi, a.y);
            }
        }.f, &.{harness.parityBuffer("y", y)}, cfg);
    }

    // Row 12: Q2-G64 W2A16 NAX LM-head STEP 15 BN=64 (M=16, VOCAB=4096, K=2048, no LSE)
    {
        try arena.reset();
        const pd = nax_int8.pkg_e_dispatch;
        const M: u32 = 16;
        const VOCAB: u32 = 4096;
        const K: u32 = 2048;
        const NUM_TGS: u32 = VOCAB / 64;
        const x_rot = try allocZero(&arena, &.{ M, K }, .float16);
        const wq_q2 = try allocZero(&arena, &.{ VOCAB, K / 4 }, .uint8);
        const ws_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const wb_q2 = try allocZero(&arena, &.{ VOCAB, K / 64 }, .float16);
        const mask = try allocZero(&arena, &.{1}, .uint8);
        const ov = try allocZero(&arena, &.{ M, NUM_TGS, 4 }, .float32);
        const oi = try allocZero(&arena, &.{ M, NUM_TGS, 4 }, .int32);
        fillF16Rand(x_rot, 9200, 1.0);
        fillU8Rand(wq_q2, 9202);
        fillF16Rand(ws_q2, 9203, 0.04);
        fillF16Rand(wb_q2, 9204, 0.04);
        const hdr = try std.fmt.allocPrint(alloc, "{s}\n#define HINT8_STEP 15\n#define IS_ROW_MODE 0\n#define Q2_WIDE_NAX_M128_BN64 1\n#define NEED_LSE 0\n#define TOP_K_P1_IS_1 0\n", .{v1_mpp});
        defer alloc.free(hdr);
        const v1_ins = [_]qs.Tensor{ x_rot, wq_q2, ws_q2, wb_q2, mask };
        const v1_outs = [_]qs.Tensor{ ov, oi };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
            .{ .name = "VOCAB", .value = .{ .int = @intCast(VOCAB) } },
            .{ .name = "NUM_TGS", .value = .{ .int = @intCast(NUM_TGS) } },
            .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
            .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
            .{ .name = "XT", .value = .{ .dtype = .float16 } },
            .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
        };
        var c12 = try compileV1(alloc, &ctx, "ab_q2_s15_w2a16", &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, &.{ "out_v", "out_i" }, hdr, v1_hint8_decode, &v1_ins, &v1_outs, &targs);
        defer c12.deinit(alloc);
        const sp: pd.LmhS15Spec = .{ .bn = 64, .need_lse = false, .vocab = VOCAB, .topk_p1 = 4, .has_mask = false, .logit_dt = .bfloat16, .softcap = 0.0 };
        const Ctx12 = struct { ctx: *qs.Context, c12: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, sp: pd.LmhS15Spec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, wb: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor };
        const rctx = Ctx12{ .ctx = &ctx, .c12 = c12, .ins = &v1_ins, .outs = &v1_outs, .sp = sp, .xr = x_rot, .wq = wq_q2, .ws = ws_q2, .wb = wb_q2, .m = mask, .ov = ov, .oi = oi };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "12_q2_lmh_s15_w2a16_bn64_m16_v4096_k2048", rctx, struct {
            fn f(a: Ctx12, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c12, a.ins, a.outs, .{ NUM_TGS * 128, 1, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx12, enc: *qs.Encoder) !void {
                _ = try pd.encodeLmhS15(a.ctx.dev, &a.ctx.pipelines, enc, a.sp, a.xr, a.wq, a.ws, a.wb, a.m, a.ov, a.oi, null, null);
            }
        }.f, &.{ harness.parityBuffer("ov", ov), harness.parityBuffer("oi", oi) }, cfg);
    }

    try gate.finish(12, "pkg-e-gate");
    try harness.doneSpeedGate();
}
