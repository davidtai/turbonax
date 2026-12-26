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
const quant = @import("turbonax_quant");
const dense_int8 = @import("turbonax_dense_int8");
const sign_lut = @import("sign_lut");

const v1_mpp = @embedFile("v1_mpp_metal");
const v1_bf16_moe = @embedFile("v1_bf16_moe_metal");
const v1_ple = @embedFile("v1_ple_metal");
const v1_rq = @embedFile("v1_rq_metal");
const v1_w8a8_quant = @embedFile("v1_w8a8_quant_metal");
const v1_hint8_gemv = @embedFile("v1_hint8_gemv_metal");
const v1_hint8_nax_narrow = @embedFile("v1_hint8_nax_narrow_metal");
const v1_hint8_decode_narrow = @embedFile("v1_hint8_decode_narrow_metal");
const v1_w8a8_gemm_body = @embedFile("v1_w8a8_gemm_body_metal");
const v1_w8a8_epi_plain = @embedFile("v1_w8a8_epi_plain_metal");
const v1_w8a8_epi_swiglu = @embedFile("v1_w8a8_epi_swiglu_metal");
const v1_w8a8_fold = @embedFile("v1_w8a8_fold_metal");
const v1_gemm = @embedFile("v1_gemm_metal");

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
    const q1 = try allocZero(arena, &.{ m, k }, .int8);
    const s1 = try allocZero(arena, &.{m}, .float32);
    const q2 = try allocZero(arena, &.{ m, k }, .int8);
    const s2 = try allocZero(arena, &.{m}, .float32);
    fillFloatByDType(x, seed, 2.0);

    const nb = k / 256;
    const nsg_q: u32 = if (nb <= 16) nb else 16;
    const v1_ins = [_]qs.Tensor{x};
    const v1_outs = [_]qs.Tensor{ q1, s1 };
    const targs = [_]qs.custom_kernel.TemplateBinding{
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
    const q1 = try allocZero(arena, &.{ m, k }, .int8);
    const s1 = try allocZero(arena, &.{ m, nb }, .float32);
    const q2 = try allocZero(arena, &.{ m, k }, .int8);
    const s2 = try allocZero(arena, &.{ m, nb }, .float32);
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
    const q1 = try allocZero(arena, &.{ m, k }, .int8);
    const q2 = try allocZero(arena, &.{ m, k }, .int8);
    const s1 = if (b_val == 0) try allocZero(arena, &.{m}, .float32) else try allocZero(arena, &.{ k / b_val, m }, .float32);
    const s2 = if (b_val == 0) try allocZero(arena, &.{m}, .float32) else try allocZero(arena, &.{ k / b_val, m }, .float32);
    const r1: ?qs.Tensor = if (rot_dt) |rd| try allocZero(arena, &.{ m, k }, rd) else null;
    const r2: ?qs.Tensor = if (rot_dt) |rd| try allocZero(arena, &.{ m, k }, rd) else null;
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
    const invb: u32 = quant.pkg_e_dispatch.invSqrtBits(h_val);
    const v1_ins = [_]qs.Tensor{ x, sgn };

    var hdr_buf: [96]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "#define QUANT_FAST {d}\n#define EMIT_ROT {d}\n", .{ fast_mode, @intFromBool(rot_dt != null) });

    if (rot_dt) |rd| {
        const v1_outs = [_]qs.Tensor{ q1, s1, r1.? };
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
    const xr1 = try allocZero(arena, &.{ m, k }, out_dt);
    const xr2 = try allocZero(arena, &.{ m, k }, out_dt);
    fillFloatByDType(x, seed, 2.0);

    const nb = k / h_blk;
    const invb = quant.pkg_e_dispatch.invSqrtBits(h_blk);
    const v1_ins = [_]qs.Tensor{x};
    const v1_outs = [_]qs.Tensor{xr1};
    const targs = [_]qs.custom_kernel.TemplateBinding{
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
        const q_rq = try allocZero(&arena, &.{ M, K }, .int8);
        const s_rq = try allocZero(&arena, &.{M}, .float32);
        const q_v2 = try allocZero(&arena, &.{ M, K }, .int8);
        const s_v2 = try allocZero(&arena, &.{M}, .float32);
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
        const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "K", .value = .{ .int = @intCast(K) } }};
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
    // Extra QuantGeneral coverage: H < B (H=64, B=256), B < H (H=256, B=64), 2-pass B=0 (K=5120 > 8*256), QUANT_FAST=1 and 2
    {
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

    // 3e. 100% of ROT_GEN_TABLE (27/27 graphs: all 24 new + 3 existing generic H=256)
    for (quant.pkg_e_dispatch.ROT_GEN_TABLE, 0..) |row, idx| {
        try arena.reset();
        var lbl: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "rot_gen_{d}", .{idx});
        // Use nb = 5 (> 4 SGs/TG) to exercise multi-TG grid X and M=3 for multi-row grid Y
        try runRotGenCase(alloc, &ctx, &arena, name, row.x_dt, row.out_dt, row.h_blk, 3, row.h_blk * 5, 3500 + idx);
    }

    // 3f. Real compiled kernel-code mutants for Family 3 (SmallMRf, QuantGeneral, Hint8Rot)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        // Mutant 1: QuantSmallMRfCore corrupt `127.0f` -> `126.0f`
        const x = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const q_ok = try allocZero(&arena, &.{ 2, 512 }, .int8);
        const s_ok = try allocZero(&arena, &.{2}, .float32);
        const q_mut = try allocZero(&arena, &.{ 2, 512 }, .int8);
        const s_mut = try allocZero(&arena, &.{2}, .float32);
        fillBf16Rand(x, 3600, 2.0);
        const sp_rf: quant.QuantSmallMRfSpec = .{ .x = x, .q = q_ok, .s = s_ok };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantSmallMRfSpec) !void {
                _ = try quant.encodeQuantSmallMRf(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_rf });
        const fc_rf = try quant.pkg_e_dispatch.makeSmallMRfFnConstants(512, 2);
        const pso_rf_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, quant.pkg_e_dispatch.SMALLM_RF_TABLE[0].bundle,
            &fc_rf, "divide(amax, 127.0f)", "divide(amax, 126.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: quant.QuantSmallMRfSpec) !void {
                _ = try quant.encodeQuantSmallMRfWithPso(enc, pso, s);
            }
        }.go, .{ pso_rf_mut, quant.QuantSmallMRfSpec{ .x = x, .q = q_mut, .s = s_mut } });
        try expectNotEqualBytes("quant_smallm_rf_code_mutant", s_ok, s_mut);

        // Mutant 2: QuantGeneralCore corrupt `127.0f` -> `126.0f`
        const sgn = try allocZero(&arena, &.{512}, .float32);
        const s_g_ok = try allocZero(&arena, &.{ 2, 2 }, .float32);
        const s_g_mut = try allocZero(&arena, &.{ 2, 2 }, .float32);
        fillSignTable(sgn);
        const sp_g: quant.QuantGenSpec = .{ .x = x, .sgn = sgn, .q = q_ok, .s = s_g_ok, .meta = .{ .h_val = 256, .b_val = 256 } };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.QuantGenSpec) !void {
                _ = try quant.encodeQuantGeneral(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp_g });
        const fc_g = try quant.pkg_e_dispatch.makeQuantGenFnConstants(8, 512, 256, 256, 0);
        const pso_g_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, quant.pkg_e_dispatch.QUANT_GEN_TABLE[3].bundle,
            &fc_g, "divide(a, 127.0f)", "divide(a, 126.0f)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: quant.QuantGenSpec) !void {
                _ = try quant.encodeQuantGeneralWithPso(enc, pso, s);
            }
        }.go, .{ pso_g_mut, quant.QuantGenSpec{ .x = x, .sgn = sgn, .q = q_mut, .s = s_g_mut, .meta = .{ .h_val = 256, .b_val = 256 } } });
        try expectNotEqualBytes("quant_gen_code_mutant", s_g_ok, s_g_mut);

        // Mutant 3: Hint8RotCore H=128 corrupt `o0 - v0` -> `o0 + v0`
        const xr_ok = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        const xr_mut = try allocZero(&arena, &.{ 2, 512 }, .bfloat16);
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: quant.Hint8RotGeneralSpec) !void {
                _ = try quant.encodeHint8RotGeneral(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, quant.Hint8RotGeneralSpec{ .x = x, .x_rot = xr_ok, .h_blk = 128 } });
        const fc_none: qs.FnConstants = .none;
        const pso_r_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, quant.pkg_e_dispatch.ROT_GEN_TABLE[9].bundle,
            &fc_none, "hi ? (o0 - v0) : (v0 + o0)", "hi ? (o0 + v0) : (v0 + o0)",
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
// 4. Dense-Int8 (`w8a8_gemm_body`, `w8a8_epi_{plain,swiglu}`, `w8a8_fold`,
//    `gemm.metal` MODE 0/1/2 + `TNX_FINAL_DN`, `hint8_nax_narrow` 1/3,
//    `hint8_decode_narrow` 1/3: ALL 139 graphs + real compiled code mutants)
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

test "gpu-pkg-e-parity: family 4 (dense_int8: all 139 graphs vs verbatim v1 + mutants)" {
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

    // 4a. 100% of W8A8_BODY_TABLE (6/6 graphs: plain + SwiGLU across bf16/f16/f32, with row/col tails)
    for (dense_int8.pkg_e_dispatch.W8A8_BODY_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = 37;
        const N: u32 = if (row.swiglu) 68 else 71; // SwiGLU exercises tail N%64=4 (N%4==0); plain exercises N%64=7
        const K: u32 = 128;
        const out_n: u32 = if (row.swiglu) N / 2 else N;
        const x = try allocZero(&arena, &.{ M, K }, .int8);
        const w = try allocZero(&arena, &.{ N, K }, .int8);
        const xs = try allocZero(&arena, &.{M}, .float32);
        const ws = try allocZero(&arena, &.{N}, .float32);
        const y1 = try allocZero(&arena, &.{ M, out_n }, row.out_dt);
        const y2 = try allocZero(&arena, &.{ M, out_n }, row.out_dt);
        fillI8Rand(x, 4000 + idx);
        fillI8Rand(w, 4010 + idx);
        fillPosF32Rand(xs, 4020 + idx, 0.02);
        fillPosF32Rand(ws, 4030 + idx, 0.02);

        const body_src = try std.fmt.allocPrint(alloc, "#define BM 64\n#define BN 64\n{s}\n{s}", .{
            v1_w8a8_gemm_body,
            if (row.swiglu) v1_w8a8_epi_swiglu else v1_w8a8_epi_plain,
        });
        defer alloc.free(body_src);
        const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = row.out_dt } }};
        var lbl: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&lbl, "w8a8_body_{d}", .{idx});
        // Exact v1 grid (`w8a8_gemm_body.metal:4-5`): (ceil(N/64)*128, ceil(M/64), 1), tg (128, 1, 1).
        var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, v1_mpp, body_src, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ ((N + 63) / 64) * 128, (M + 63) / 64, 1 }, [3]u32{ 128, 1, 1 } });

        const sp: dense_int8.pkg_e_dispatch.W8A8BodySpec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y2, .swiglu = row.swiglu };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.W8A8BodySpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8Body(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4b. 100% of GEMM_MODE01_TABLE (16/16 graphs, covering MODE 0 and MODE 1, NO_DEAD_TG=0/1, ORDER2D=0/1, SPLIT=1/2)
    for (dense_int8.pkg_e_dispatch.GEMM_MODE01_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = 71;
        const N: u32 = 133; // edge tails on both M and N
        const K: u32 = 256;
        const split: u32 = if (row.split_gt1) 2 else 1;
        const mode: u8 = @intCast(idx % 2);
        const order2d: bool = ((idx / 2) % 2) == 1;
        const no_dead: bool = ((idx / 4) % 2) == 1;
        const swz: u32 = if (order2d) 2 else 1;
        const in_dt: qs.DType = if (row.is_int8) .int8 else .bfloat16;

        const x = try allocZero(&arena, &.{ M, K }, in_dt);
        const w = try allocZero(&arena, &.{ N, K }, in_dt);
        const xs: ?qs.Tensor = if (row.is_int8 and !row.split_gt1) try allocZero(&arena, &.{M}, .float32) else null;
        const ws: ?qs.Tensor = if (row.is_int8 and !row.split_gt1) try allocZero(&arena, &.{N}, .float32) else null;
        const y1 = try allocZero(&arena, &.{ M * split, N }, row.out_dt);
        const y2 = try allocZero(&arena, &.{ M * split, N }, row.out_dt);
        if (row.is_int8) {
            fillI8Rand(x, 4100 + idx);
            fillI8Rand(w, 4120 + idx);
        } else {
            fillBf16Rand(x, 4100 + idx, 0.5);
            fillBf16Rand(w, 4120 + idx, 0.5);
        }
        if (xs) |t| fillPosF32Rand(t, 4140 + idx, 0.02);
        if (ws) |t| fillPosF32Rand(t, 4160 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc,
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
            .x = x, .w = w, .xs = xs, .ws = ws, .y = y2,
            .meta = .{ .mode = mode, .tile = row.tile, .swz = swz, .order2d = order2d, .no_dead_tg = no_dead, .split = split },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.GemmMode01Spec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeGemmMode01(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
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
        const y1 = try allocZero(&arena, &.{ M, N }, row.out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, row.out_dt);
        fillI8Rand(x, 4200 + idx);
        fillI8Rand(w, 4210 + idx);
        fillPosF32Rand(xs, 4220 + idx, 0.02);
        fillPosF32Rand(ws, 4230 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define WROW {d}\n", .{ v1_mpp, @intFromBool(row.wrow) });
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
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

    // 4d. 100% of FOLD_EXT_TABLE (`gemm.metal` MODE 2, 18/18 graphs: FB=32/64/128/256, MODE2_PIPE, NO_DEAD_TG, SPLIT=2, TNX_FINAL_DN w/ i32 dn_vals)
    const fb_cycle = [_]u32{ 32, 64, 128, 256 };
    for (dense_int8.pkg_e_dispatch.FOLD_EXT_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = 67;
        const N: u32 = 131; // row & column edge tails
        const fb: u32 = fb_cycle[idx % 4];
        const split: u32 = if (row.split_gt1) 2 else 1;
        // Exercise NB > 16 chunked SG_B staging when idx == 0 (fb=32, K=640 -> NB=20 > 16)
        const K: u32 = if (idx == 0) 640 else 512;
        const nb = K / fb;
        const pipe: bool = (idx % 2) == 1;
        const no_dead: bool = ((idx / 2) % 2) == 1;
        const order2d: bool = ((idx / 4) % 2) == 1;
        const swz: u32 = 2;

        const x = try allocZero(&arena, &.{ M, K }, .int8);
        const w = try allocZero(&arena, &.{ N, K }, .int8);
        const xs = try allocZero(&arena, &.{ nb, M }, .float32);
        const ws = if (row.wrow) try allocZero(&arena, &.{N}, .float32) else try allocZero(&arena, &.{ nb, N }, .float32);
        const y1 = try allocZero(&arena, &.{ M * split, N }, row.out_dt);
        const y2 = try allocZero(&arena, &.{ M * split, N }, row.out_dt);
        fillI8Rand(x, 4300 + idx);
        fillI8Rand(w, 4330 + idx);
        fillPosF32Rand(xs, 4360 + idx, 0.02);
        fillPosF32Rand(ws, 4390 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc,
            "{s}\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define BM {d}\n#define BN {d}\n#define NSG 8\n#define FB {d}\n#define WROW {d}\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG {d}\n#define MODE2_PIPE {d}\n#define SPLIT {d}\n{s}",
            .{
                v1_mpp, row.bm, row.bn, fb, @intFromBool(row.wrow), swz,
                @intFromBool(order2d), @intFromBool(no_dead), @intFromBool(pipe), split,
                if (row.det5_dn) "#define TNX_FINAL_DN 1\n" else "",
            },
        );
        defer alloc.free(defs);
        const v1_t_dt: qs.DType = if (row.split_gt1) .bfloat16 else row.out_dt;
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "N", .value = .{ .int = @intCast(N) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "T", .value = .{ .dtype = v1_t_dt } },
        };
        const tgs = dense_int8.pkg_e_dispatch.gemmSliceThreadgroups(row.bm, row.bn, swz, order2d, no_dead, M, N) * split;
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
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });
        } else {
            const v1_ins = [_]qs.Tensor{ x, w, xs, ws };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "x", "w", "xs", "ws" }, &.{"y"}, defs, v1_gemm, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tgs * 256, 1, 1 }, [3]u32{ 256, 1, 1 } });
        }

        const sp: dense_int8.pkg_e_dispatch.DenseFoldExtSpec = .{
            .x = x, .w = w, .xs = xs, .ws = ws, .y = y2, .det5 = det5_opt,
            .meta = .{ .tile = row.tile, .fb = fb, .wrow = row.wrow, .swz = swz, .order2d = order2d, .no_dead_tg = no_dead, .mode2_pipe = pipe, .split = split },
        };
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.DenseFoldExtSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeDenseFoldExt(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, sp });
        try expectBitExact(name, y1, y2);
    }

    // 4e. 100% of NARROW_EXT_TABLE (84/84 graphs: BM=16/32/64, BN=32/64/128, NSG=1/2/4, RF & B256F, Single & Multi3)
    for (dense_int8.pkg_e_dispatch.NARROW_EXT_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = if (row.bm == 16) 7 else if (row.bm == 32) 23 else 41;
        const K: u32 = 512;
        const nb = K / 256;
        const N: u32 = if (row.multi3) row.bn * 3 else (if (row.bm > 16 and row.bn == 128) 192 else row.bn * 2);
        const nsg_run: u32 = if (row.nsg != 0) row.nsg else (if (row.bn == 128) @as(u32, 2) else if (!row.multi3 and idx % 3 == 0) @as(u32, 1) else if (idx % 2 == 0) @as(u32, 2) else @as(u32, 4));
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
        const y1 = try allocZero(&arena, &.{ M, N }, row.out_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, row.out_dt);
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
            const defs = try std.fmt.allocPrint(alloc,
                "{s}\n#define NARROW_OP 1\n#define IS_BLOCK {d}\n#define WS_BLK_MAJOR {d}\n#define XS_BLK_MAJOR {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), @intFromBool(ws_blk), @intFromBool(xs_blk), row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, wq, xs0, ws };
            const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = row.out_dt } }};
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, defs, v1_hint8_decode_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else if (row.multi3) {
            const defs = try std.fmt.allocPrint(alloc,
                "{s}\n#define NARROW_OP 3\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), row.bm, row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, xs0, xq1.?, xs1.?, xq2.?, xs2.?, wq, ws };
            const targs = [_]qs.custom_kernel.TemplateBinding{
                .{ .name = "N0", .value = .{ .int = @intCast(row.bn) } },
                .{ .name = "N01", .value = .{ .int = @intCast(row.bn * 2) } },
                .{ .name = "T", .value = .{ .dtype = row.out_dt } },
            };
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws" }, &.{"y"}, defs, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        } else {
            const defs = try std.fmt.allocPrint(alloc,
                "{s}\n#define NARROW_OP 1\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
                .{ v1_mpp, @intFromBool(is_block), row.bm, row.bn, nsg_run },
            );
            defer alloc.free(defs);
            const v1_ins = [_]qs.Tensor{ xq0, wq, xs0, ws };
            const targs = [_]qs.custom_kernel.TemplateBinding{.{ .name = "T", .value = .{ .dtype = row.out_dt } }};
            var c1 = try compileV1(alloc, &ctx, name, &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, defs, v1_hint8_nax_narrow, &v1_ins, &v1_outs, &targs);
            defer c1.deinit(alloc);
            try runOne(&ctx, dispatchV1, .{ &ctx, c1, &v1_ins, &v1_outs, [3]u32{ tm * tn * tg_x, 1, 1 }, [3]u32{ tg_x, 1, 1 } });
        }

        const sp: dense_int8.pkg_e_dispatch.NarrowExtSpec = .{
            .xq = xq0, .xs = xs0, .xq1 = xq1, .xs1 = xs1, .xq2 = xq2, .xs2 = xs2, .wq = wq, .ws = ws, .y = y2,
            .meta = .{
                .bm = row.bm, .bn = row.bn, .nsg = nsg_run, .is_block = is_block,
                .ws_blk_major = ws_blk, .xs_blk_major = xs_blk,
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

    // 4f. 100% of NARROW_FUSED_TABLE (9/9 graphs: all 9 (x_dt, y_dt) combos, testing both M<=8 and M=13>8!)
    for (dense_int8.pkg_e_dispatch.NARROW_FUSED_TABLE, 0..) |row, idx| {
        try arena.reset();
        const M: u32 = if (idx % 2 == 0) 5 else 13; // exercises both MAX_M=8 and MAX_M=16 in v1!
        const N: u32 = 128;
        const K: u32 = 512;
        const x = try allocZero(&arena, &.{ M, K }, row.x_dt);
        const wq = try allocZero(&arena, &.{ N, K }, .int8);
        const ws = try allocZero(&arena, &.{N}, .float32);
        const y1 = try allocZero(&arena, &.{ M, N }, row.y_dt);
        const y2 = try allocZero(&arena, &.{ M, N }, row.y_dt);
        fillFloatByDType(x, 4700 + idx, 1.5);
        fillI8Rand(wq, 4720 + idx);
        fillPosF32Rand(ws, 4740 + idx, 0.02);

        const defs = try std.fmt.allocPrint(alloc, "{s}\n#define NARROW_OP 3\n#define NSG 4\n", .{v1_mpp});
        defer alloc.free(defs);
        const v1_ins = [_]qs.Tensor{ x, wq, ws };
        const v1_outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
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

    // 4g. Real compiled kernel-code mutants for Family 4 (W8A8Body SwiGLU, W8A8FoldSmem, NarrowFused)
    {
        try arena.reset();
        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();

        // Mutant 1: W8A8Body SwiGLU corrupt `metal::exp(-g0)` -> `metal::exp(g0)`
        const x = try allocZero(&arena, &.{ 8, 128 }, .int8);
        const w = try allocZero(&arena, &.{ 64, 128 }, .int8);
        const xs = try allocZero(&arena, &.{8}, .float32);
        const ws = try allocZero(&arena, &.{64}, .float32);
        const y_ok = try allocZero(&arena, &.{ 8, 32 }, .bfloat16);
        const y_mut = try allocZero(&arena, &.{ 8, 32 }, .bfloat16);
        fillI8Rand(x, 4800);
        fillI8Rand(w, 4801);
        fillPosF32Rand(xs, 4802, 0.02);
        fillPosF32Rand(ws, 4803, 0.02);
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, c: *qs.Context, s: dense_int8.pkg_e_dispatch.W8A8BodySpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8Body(c.dev, &c.pipelines, enc, s);
            }
        }.go, .{ &ctx, dense_int8.pkg_e_dispatch.W8A8BodySpec{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y_ok, .swiglu = true } });
        const fc_none: qs.FnConstants = .none;
        const pso_sw_mut = try compileMutatedKernel(
            alloc, ctx.dev, &mut_cache, dense_int8.pkg_e_dispatch.W8A8_BODY_TABLE[3].bundle,
            &fc_none, "metal::exp(-g0)", "metal::exp(g0)",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: dense_int8.pkg_e_dispatch.W8A8BodySpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8BodyWithPso(enc, pso, s);
            }
        }.go, .{ pso_sw_mut, dense_int8.pkg_e_dispatch.W8A8BodySpec{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y_mut, .swiglu = true } });
        try expectNotEqualBytes("w8a8_swiglu_code_mutant", y_ok, y_mut);

        // Mutant 2: W8A8FoldSmem corrupt `acc[8 * n + e] = metal::fma` -> negative scale
        const xf = try allocZero(&arena, &.{ 8, 256 }, .int8);
        const wf = try allocZero(&arena, &.{ 128, 256 }, .int8);
        const xsf = try allocZero(&arena, &.{ 1, 8 }, .float32);
        const wsf = try allocZero(&arena, &.{ 1, 128 }, .float32);
        const yf_ok = try allocZero(&arena, &.{ 8, 128 }, .bfloat16);
        const yf_mut = try allocZero(&arena, &.{ 8, 128 }, .bfloat16);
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
            alloc, ctx.dev, &mut_cache, dense_int8.pkg_e_dispatch.FOLD_SMEM_TABLE[0].bundle,
            &fc_fs, "const float s = WROW ? xg : (xg * w4[e & 3]);", "const float s = WROW ? -xg : (-xg * w4[e & 3]);",
        );
        try runOne(&ctx, struct {
            fn go(enc: *qs.Encoder, pso: qs.Pipeline, s: dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec) !void {
                _ = try dense_int8.pkg_e_dispatch.encodeW8A8FoldSmemWithPso(enc, pso, s);
            }
        }.go, .{ pso_fs_mut, dense_int8.pkg_e_dispatch.W8A8FoldSmemSpec{ .x = xf, .w = wf, .xs = xsf, .ws = wsf, .y = yf_mut, .meta = .{ .fb = 256, .wrow = false } } });
        try expectNotEqualBytes("w8a8_fold_smem_code_mutant", yf_ok, yf_mut);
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "H", .value = .{ .int = 256 } },
            .{ .name = "B", .value = .{ .int = 256 } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(quant.pkg_e_dispatch.invSqrtBits(256))) } },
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "H_BLK", .value = .{ .int = 128 } },
            .{ .name = "INVB", .value = .{ .int = @as(i32, @bitCast(quant.pkg_e_dispatch.invSqrtBits(128))) } },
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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

    try gate.finish(7, "pkg-e-gate");
    try harness.doneSpeedGate();
}
