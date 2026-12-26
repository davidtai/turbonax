// SPDX-License-Identifier: Apache-2.0
//! Package E Comprehensive GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate (`tests/gpu_pkg_e_gate.zig`).
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim v1 Metal sources across 100% of registered
//! Package E graphs (looping over each dispatcher's single-owner graph table), with v1 launch
//! grids taken directly from the v1 wrapper in `src/` (with file:line citations) and real
//! compiled kernel-code mutants per family.

const std = @import("std");
const qs = @import("quicksilver");
const harness = @import("gpu_gate_harness.zig");
const gen = @import("turbonax_fusion_generated");
const nax_bf16 = @import("turbonax_nax_bf16");
const hc = @import("turbonax_hc");

const v1_bf16_moe = @embedFile("v1_bf16_moe_metal");
const v1_ple = @embedFile("v1_ple_metal");

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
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
    targs: []const qs.custom_kernel.TemplateBinding,
) !CompiledV1 {
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var g = try qs.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer g.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = g.fn_name_z,
        .msl_source = g.source,
        .math_mode = .mlx_safe,
    });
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
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev, &ctx.pipelines, enc, compiled.pso, compiled.gen.shape_infos,
        inputs, outputs, grid_threads, tg_threads, null,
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
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "IND_T", .value = .{ .dtype = ind_dt } },
        .{ .name = "INTER", .value = .{ .int = @intCast(inter) } },
        .{ .name = "K", .value = .{ .int = @intCast(k) } },
        .{ .name = "K_TOP", .value = .{ .int = @intCast(topk) } },
    };
    var c1 = try compileV1(
        alloc, ctx, "v1_bf16_moe_s1",
        &.{ "X", "W", "INDS" }, &.{"ACT"},
        "#define BF16_MOE_MODE 1\n", v1_bf16_moe,
        &v1_ins, &v1_outs, &targs,
    );
    defer c1.deinit(alloc);
    try runOne(ctx, dispatchV1, .{ ctx, c1, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });

    const s1_spec: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{
        .x = x, .w = w, .inds = inds, .act = act_v2,
        .num_experts = experts, .inter = inter, .topk = topk,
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
    const inds = try allocZero(arena, &.{ m * topk }, row.ind_dtype);
    const scores = try allocZero(arena, &.{ m * topk }, row.score_dtype);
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
    const targs = [_]qs.custom_kernel.TemplateBinding{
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
            alloc, ctx, "v1_bf16_moe_s2_sh",
            &.{ "ACT", "W_DN", "INDS", "SCORES", "SHARED", "GATE" }, &.{"OUT"},
            "#define BF16_MOE_MODE 2\n#define WITH_SHARED 1\n", v1_bf16_moe,
            &v1_ins, &v1_outs, &targs,
        );
        defer c2.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c2, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });
    } else {
        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores };
        var c2 = try compileV1(
            alloc, ctx, "v1_bf16_moe_s2_pl",
            &.{ "ACT", "W_DN", "INDS", "SCORES" }, &.{"OUT"},
            "#define BF16_MOE_MODE 2\n#define WITH_SHARED 0\n", v1_bf16_moe,
            &v1_ins, &v1_outs, &targs,
        );
        defer c2.deinit(alloc);
        try runOne(ctx, dispatchV1, .{ ctx, c2, &v1_ins, &v1_outs, v1_grid_threads, v1_tg });
    }

    const s2_spec: nax_bf16.bf16_moe_decode.S2WsumSpec = .{
        .act = act, .w_dn = w_dn, .inds = inds, .scores = scores,
        .shared = sh_opt, .gate = gt_opt, .out = out_v2,
        .num_experts = experts, .topk = topk,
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

    // 1c. S2 general K-loop (INTER=768 != 512, TOPK=4 <= 16) and TOPK>16 no-SMEM fallback (TOPK=20)
    try arena.reset();
    try runBf16MoeS2Case(alloc, &ctx, &arena, "bf16_moe_s2_general_inter768", nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[0], 2, 261, 768, 4, 6, 3100);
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
        const act_ok = try allocZero(&arena, &.{ 8, 256 }, .bfloat16);
        const act_mut = try allocZero(&arena, &.{ 8, 256 }, .bfloat16);
        fillBf16Rand(x, 4100, 0.5);
        fillBf16Rand(w, 4101, 0.25);
        fillExpertInds(inds, 4, 4102);

        const sp: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{
            .x = x, .w = w, .inds = inds, .act = act_ok,
            .num_experts = 4, .inter = 256, .topk = 4,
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
            alloc, ctx.dev, &mut_cache,
            nax_bf16.bf16_moe_decode.S1_GRAPH_TABLE[0].bundle,
            &fc, "metal::exp(-g)", "metal::exp(g)",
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
        const out_ok = try allocZero(&arena, &.{ 2, 256 }, .bfloat16);
        const out_mut = try allocZero(&arena, &.{ 2, 256 }, .bfloat16);
        fillBf16Rand(act, 4200, 0.5);
        fillBf16Rand(w_dn, 4201, 0.25);
        fillExpertInds(inds, 4, 4202);
        fillF32Rand(scores, 4203, 0.8);

        const sp: nax_bf16.bf16_moe_decode.S2WsumSpec = .{
            .act = act, .w_dn = w_dn, .inds = inds, .scores = scores, .out = out_ok,
            .num_experts = 4, .topk = 4,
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
            alloc, ctx.dev, &mut_cache,
            nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[0].bundle,
            &fc, "metal::fma(expert_total, sc_tg[t], tok_acc)", "metal::fma(expert_total, -sc_tg[t], tok_acc)",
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
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "HC", .value = .{ .int = @intCast(hc_cnt) } },
                .{ .name = "HIDDEN", .value = .{ .int = @intCast(test_h) } },
                .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
            };
            var c1 = try compileV1(alloc, &ctx, "v1_ple_gn_sep", &.{ "key_in", "val_in", "stream_in", "norm_key", "norm_query", "norm_conv" }, &.{ "gv", "gvn" }, "#define PLE_MODE 1\n#define HAS_JOINED 0\n", v1_ple, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ hc_cnt * 256, m_rows, 1 }, [3]u32{ 256, 1, 1 } });

            const sp: hc.ple_ext.PleGateNormUnjoinedSpec = .{
                .key_in = key_in, .val_in = val_in, .stream_in = stream_in,
                .norm_key = nk, .norm_query = nq, .norm_conv = nc,
                .gv = gv_v2, .gvn = gvn_v2, .hc = hc_cnt, .hidden = test_h, .eps = 1e-6,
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
            const targs = [_]qs.custom_kernel.TemplateBinding{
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
                .j_out = j_out, .stream_in = stream_in, .norm_key = nk, .norm_query = nq, .norm_conv = nc,
                .prev_out = po_opt, .prev_inj = pi_opt, .stream_gv = sgv_v2, .gvn = gvn_v2,
                .hc = hc_cnt, .hidden = test_h, .eps = 1e-6,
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
        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 2\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define SKIP_NEW_STATE 1\n#define FORK_TREE {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.has_fork) },
        );
        defer alloc.free(hdr);
        var in_names_buf: [7][]const u8 = undefined;
        var in_t_buf: [7]qs.Tensor = undefined;
        var ni: usize = 0;
        in_names_buf[ni] = "prev_state"; in_t_buf[ni] = if (row.has_prev) prev_s else gvn; ni += 1;
        in_names_buf[ni] = "gvn"; in_t_buf[ni] = gvn; ni += 1;
        in_names_buf[ni] = "gv"; in_t_buf[ni] = gv; ni += 1;
        in_names_buf[ni] = "stream_in"; in_t_buf[ni] = st; ni += 1;
        in_names_buf[ni] = "conv_w"; in_t_buf[ni] = cw; ni += 1;
        if (row.has_map) { in_names_buf[ni] = "row_map"; in_t_buf[ni] = rm; ni += 1; }
        if (row.has_fork) { in_names_buf[ni] = "lane_modes"; in_t_buf[ni] = lm; ni += 1; }

        // v1 launch grid from src/qwen4/ple.zig:462: (ceil((c_tot/4)/256)*256, seq_len, batch), TG=(256,1,1)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const v1_outs = [_]qs.Tensor{out_v1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
            .gvn = gvn, .gv = gv, .stream_in = st, .conv_w = cw,
            .row_map = if (row.has_map) rm else null,
            .lane_modes = if (row.has_fork) lm else null,
            .out = out_v2, .k_size = k_size, .dilation = dilation,
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: hc.ple_ext.PleDilatedConvOutOnlySpec) !void {
                _ = try hc.ple_ext.encodePleDilatedConvOutOnly(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(row.id, out_v1, out_v2);
    }

    // 2d. ALL 4 Mode 4 V2 DilatedConv graphs (`np`/`p` x `k4`/`k8`)
    for (hc.ple_ext.C4_TABLE, 0..) |row, idx| {
        try arena.reset();
        const batch: u32 = 2;
        const k_size: u32 = if (row.k_max == 4) 4 else 6;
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

        // v1 launch grid from src/qwen4/ple.zig:654: (ceil((c_tot/4)/256)*256, dilation*ceil(seq_len/(32*dilation)), batch)
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const n_blk = (seq_len + 32 * dilation - 1) / (32 * dilation);
        const v1_ins = [_]qs.Tensor{ if (row.has_prev) prev_s else gvn, gvn, sgv, cw };
        const v1_outs = [_]qs.Tensor{ out_v1, ns_v1 };
        const hdr = if (row.has_prev) "#define PLE_MODE 4\n#define HAS_PREV 1\n" else "#define PLE_MODE 4\n#define HAS_PREV 0\n";
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
            .gvn = gvn, .stream_gv = sgv, .conv_w = cw,
            .out = out_v2, .new_state = ns_v2, .k_size = k_size, .dilation = dilation,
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
        const hdr = try std.fmt.allocPrint(alloc,
            "#define PLE_MODE 6\n#define HAS_PREV {d}\n#define ROW_MAP {d}\n#define PATH_PACK {d}\n",
            .{ @intFromBool(row.has_prev), @intFromBool(row.has_map), @intFromBool(row.path_pack) },
        );
        defer alloc.free(hdr);
        const v1_ins3 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl };
        const v1_ins4 = [_]qs.Tensor{ if (row.has_prev) prev_c else gvn, gvn, pl, rm };
        const v1_outs = [_]qs.Tensor{nc_v1};
        const n_tg_x = ((c_tot / 4) + 255) / 256;
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "C_TOT", .value = .{ .int = @intCast(c_tot) } },
            .{ .name = "STATE_LEN", .value = .{ .int = @intCast(state_len) } },
        };
        // v1 launch grid from src/qwen4/ple.zig:553: (ceil((c_tot/4)/256)*256, state_len, batch), TG=(256,1,1)
        var c6 = if (row.has_map)
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens", "row_map" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins4, &v1_outs, &targs)
        else
            try compileV1(alloc, &ctx, row.id, &.{ "prev_conv", "gvn", "path_lens" }, &.{"next_conv"}, hdr, v1_ple, &v1_ins3, &v1_outs, &targs);
        defer c6.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c6, if (row.has_map) &v1_ins4 else &v1_ins3, &v1_outs, [3]u32{ n_tg_x * 256, state_len, batch }, [3]u32{ 256, 1, 1 } });

        const sp: hc.ple_ext.PleCommitBatchSpec = .{
            .prev_conv = if (row.has_prev) prev_c else null,
            .gvn = gvn, .path_lens = pl,
            .row_map = if (row.has_map) rm else null,
            .next_conv = nc_v2, .path_pack = row.path_pack,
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
        const gv_ok = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const gvn_ok = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const gv_mut = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        const gvn_mut = try allocZero(&arena, &.{ 2, 4 * 512 }, .bfloat16);
        fillBf16Rand(key_in, 7900, 0.5);
        fillBf16Rand(val_in, 7901, 0.5);
        fillBf16Rand(st_in, 7902, 0.5);
        fillBf16Rand(nk, 7903, 0.3);
        fillBf16Rand(nq, 7904, 0.3);
        fillBf16Rand(nc, 7905, 0.3);

        const sp_ok: hc.ple_ext.PleGateNormUnjoinedSpec = .{
            .key_in = key_in, .val_in = val_in, .stream_in = st_in,
            .norm_key = nk, .norm_query = nq, .norm_conv = nc,
            .gv = gv_ok, .gvn = gvn_ok, .hc = 4, .hidden = 512, .eps = 1e-6,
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
            alloc, ctx.dev, &mut_cache, hc.ple_ext.GN_SEP_TABLE[0].bundle,
            &fc, "metal::exp(-g_signed)", "metal::exp(g_signed)",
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
        const inds = try allocZero(&arena, &.{ M * TOPK }, .uint32);
        const scores = try allocZero(&arena, &.{ M * TOPK }, .float32);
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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

    try gate.finish(3, "pkg-e-gate");
    try harness.doneSpeedGate();
}
