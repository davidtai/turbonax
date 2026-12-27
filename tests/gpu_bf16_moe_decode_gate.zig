// SPDX-License-Identifier: Apache-2.0
//! BF16 MoE Decode GPU 0-ULP Parity, Mutant & `-Dmicrobench` Speed Gate (`tests/gpu_bf16_moe_decode_gate.zig`).
//!
//! Verifies 0-ULP bit-for-bit parity against verbatim `src/w8a8/bf16_moe.metal` across all 3
//! served `groups/nax_bf16` BF16 MoE decode graphs (S1 SwiGLU + S2 plain/shared), with v1
//! launch grids taken directly from `src/w8a8/bf16_moe.zig`, dual-sentinel outputs, real
//! compiled kernel-code mutants, and 12 standard `-Dmicrobench` paired A/B/B/A speed rows
//! (`M = 1..4` x `{S1, S2 plain, S2 shared}` at Qwen4 served `E=256, K=K_OUT=2048, INTER=512, TOPK=8`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const harness = @import("gpu_gate_harness.zig");
const gen = @import("turbonax_fusion_generated");
const nax_bf16 = @import("turbonax_nax_bf16");

// v1's kernel text, kept unchanged as the bit reference (`ref/v1/ORIGIN.txt`, `v1_reference_test.zig`).
const v1_bf16_moe = @embedFile("ref/v1/w8a8/bf16_moe.metal");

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
    return try mut_cache.getOrCompileLangFc(dev, .msl, mutated, bundle.fn_name_z, bundle.math_mode, fc);
}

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

test "gpu-bf16-moe-decode-parity: ALL 3 served graphs + tails + INTER=512 + TOPK>16 + kernel mutants" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    // 1a. S1 graph (u32 inds): M=1..4 with column tail (INTER=261, INTER%8 != 0)
    for (nax_bf16.bf16_moe_decode.S1_GRAPH_TABLE, 0..) |row, idx| {
        try arena.reset();
        try runBf16MoeS1Case(alloc, &ctx, &arena, row.id, row.ind_dtype, 1, 512, 261, 4, 6, 100 + idx * 10);
        try arena.reset();
        try runBf16MoeS1Case(alloc, &ctx, &arena, row.id, row.ind_dtype, 4, 512, 261, 4, 6, 200 + idx * 10);
    }

    // 1b. Both S2 graphs (plain u32/bf16 + shared u32/bf16/bf16):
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
    try runBf16MoeS2Case(alloc, &ctx, &arena, "bf16_moe_s2_topk20_fallback", nax_bf16.bf16_moe_decode.S2_GRAPH_TABLE[1], 2, 261, 256, 20, 24, 3200);

    // 1d. Fail-closed FnConstants.none refusal
    try expectFcNoneFailsClosed(&ctx, gen.nax_bf16_moe_dec_s1_u32_metal_fn, gen.nax_bf16_moe_dec_s1_u32_metal_msl, gen.nax_bf16_moe_dec_s1_u32_metal_math_mode);
    try expectFcNoneFailsClosed(&ctx, gen.nax_bf16_moe_dec_s2_plain_u32_bf16_metal_fn, gen.nax_bf16_moe_dec_s2_plain_u32_bf16_metal_msl, gen.nax_bf16_moe_dec_s2_plain_u32_bf16_metal_math_mode);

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
        const scores = try allocZero(&arena, &.{8}, .bfloat16);
        const out_ok = try allocSentinel(&arena, &.{ 2, 256 }, .bfloat16, 0xA5);
        const out_mut = try allocSentinel(&arena, &.{ 2, 256 }, .bfloat16, 0x5A);
        fillBf16Rand(act, 4200, 0.5);
        fillBf16Rand(w_dn, 4201, 0.25);
        fillExpertInds(inds, 4, 4202);
        fillBf16Rand(scores, 4203, 0.8);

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

test "gpu-bf16-moe-decode-abba: standard -Dmicrobench paired speed gate" {
    try harness.initSpeedGate();
    errdefer harness.unwindSpeedGate();

    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    // Served Qwen4 BF16 MoE dimensions: E=256, K=K_OUT=2048, INTER=512, TOPK=8
    // (S1 W is 256*1024*2048*2 = 1024 MiB; S2 W_DN is 256*2048*512*2 = 512 MiB).
    var arena = try ctx.createArena(1152 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};

    const K: u32 = 2048;
    const KO: u32 = 2048;
    const INTER: u32 = 512;
    const TOPK: u32 = 8;
    const E: u32 = 256;

    // Rows 1-4: bf16_moe Stage 1 (M=1, 2, 3, 4)
    const s1_rows = [_]struct { label: []const u8, m: u32, seed: u64 }{
        .{ .label = "01_bf16_moe_s1_m1_k2048_i512", .m = 1, .seed = 8100 },
        .{ .label = "02_bf16_moe_s1_m2_k2048_i512", .m = 2, .seed = 8120 },
        .{ .label = "03_bf16_moe_s1_m3_k2048_i512", .m = 3, .seed = 8140 },
        .{ .label = "04_bf16_moe_s1_m4_k2048_i512", .m = 4, .seed = 8160 },
    };
    for (s1_rows) |row| {
        try arena.reset();
        const x = try allocZero(&arena, &.{ row.m, K }, .bfloat16);
        const w = try allocZero(&arena, &.{ E, 2 * INTER, K }, .bfloat16);
        const inds = try allocZero(&arena, &.{ row.m, TOPK }, .uint32);
        const out_y = try allocZero(&arena, &.{ row.m * TOPK, INTER }, .bfloat16);
        fillBf16Rand(x, row.seed, 0.5);
        fillBf16Rand(w, row.seed + 1, 0.25);
        fillExpertInds(inds, E, row.seed + 2);

        const v1_ins = [_]qs.Tensor{ x, w, inds };
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "IND_T", .value = .{ .dtype = .uint32 } },
            .{ .name = "INTER", .value = .{ .int = @intCast(INTER) } },
            .{ .name = "K", .value = .{ .int = @intCast(K) } },
            .{ .name = "K_TOP", .value = .{ .int = @intCast(TOPK) } },
        };
        var c1 = try compileV1(alloc, &ctx, row.label, &.{ "X", "W", "INDS" }, &.{"ACT"}, "#define BF16_MOE_MODE 1\n", v1_bf16_moe, &v1_ins, &v1_outs, &targs);
        defer c1.deinit(alloc);
        const v1_grid = [3]u32{ ((INTER + 7) / 8) * 256, row.m * TOPK, 1 };
        const sp: nax_bf16.bf16_moe_decode.S1SwigluSpec = .{ .x = x, .w = w, .inds = inds, .act = out_y, .num_experts = E, .inter = INTER, .topk = TOPK };
        const Ctx1 = struct { ctx: *qs.Context, c1: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: nax_bf16.bf16_moe_decode.S1SwigluSpec };
        const rctx = Ctx1{ .ctx = &ctx, .c1 = c1, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx1, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c1, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx1, enc: *qs.Encoder) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS1Swiglu(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("act", out_y)}, cfg);
    }

    // Rows 5-8: bf16_moe Stage 2 without shared (M=1, 2, 3, 4, scores=bf16)
    const s2_plain_rows = [_]struct { label: []const u8, m: u32, seed: u64 }{
        .{ .label = "05_bf16_moe_s2_plain_m1_ko2048_i512", .m = 1, .seed = 8200 },
        .{ .label = "06_bf16_moe_s2_plain_m2_ko2048_i512", .m = 2, .seed = 8220 },
        .{ .label = "07_bf16_moe_s2_plain_m3_ko2048_i512", .m = 3, .seed = 8240 },
        .{ .label = "08_bf16_moe_s2_plain_m4_ko2048_i512", .m = 4, .seed = 8260 },
    };
    for (s2_plain_rows) |row| {
        try arena.reset();
        const act = try allocZero(&arena, &.{ row.m * TOPK, INTER }, .bfloat16);
        const w_dn = try allocZero(&arena, &.{ E, KO, INTER }, .bfloat16);
        const inds = try allocZero(&arena, &.{ row.m * TOPK }, .uint32);
        const scores = try allocZero(&arena, &.{ row.m * TOPK }, .bfloat16);
        const out_y = try allocZero(&arena, &.{ row.m, KO }, .bfloat16);
        fillBf16Rand(act, row.seed, 0.5);
        fillBf16Rand(w_dn, row.seed + 1, 0.25);
        fillExpertInds(inds, E, row.seed + 2);
        fillBf16Rand(scores, row.seed + 3, 0.8);

        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores };
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "IND_T", .value = .{ .dtype = .uint32 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K_OUT", .value = .{ .int = @intCast(KO) } },
            .{ .name = "INTER", .value = .{ .int = @intCast(INTER) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
        };
        var c2 = try compileV1(alloc, &ctx, row.label, &.{ "ACT", "W_DN", "INDS", "SCORES" }, &.{"OUT"}, "#define BF16_MOE_MODE 2\n#define WITH_SHARED 0\n", v1_bf16_moe, &v1_ins, &v1_outs, &targs);
        defer c2.deinit(alloc);
        const v1_grid = [3]u32{ ((KO + 7) / 8) * 256, row.m, 1 };
        const sp: nax_bf16.bf16_moe_decode.S2WsumSpec = .{ .act = act, .w_dn = w_dn, .inds = inds, .scores = scores, .shared = null, .gate = null, .out = out_y, .num_experts = E, .topk = TOPK };
        const Ctx2 = struct { ctx: *qs.Context, c2: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: nax_bf16.bf16_moe_decode.S2WsumSpec };
        const rctx = Ctx2{ .ctx = &ctx, .c2 = c2, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c2, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2Wsum(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("out", out_y)}, cfg);
    }

    // Rows 9-12: bf16_moe Stage 2 with shared (M=1, 2, 3, 4, scores=bf16, gate=bf16)
    const s2_sh_rows = [_]struct { label: []const u8, m: u32, seed: u64 }{
        .{ .label = "09_bf16_moe_s2_shared_m1_ko2048_i512", .m = 1, .seed = 8300 },
        .{ .label = "10_bf16_moe_s2_shared_m2_ko2048_i512", .m = 2, .seed = 8320 },
        .{ .label = "11_bf16_moe_s2_shared_m3_ko2048_i512", .m = 3, .seed = 8340 },
        .{ .label = "12_bf16_moe_s2_shared_m4_ko2048_i512", .m = 4, .seed = 8360 },
    };
    for (s2_sh_rows) |row| {
        try arena.reset();
        const act = try allocZero(&arena, &.{ row.m * TOPK, INTER }, .bfloat16);
        const w_dn = try allocZero(&arena, &.{ E, KO, INTER }, .bfloat16);
        const inds = try allocZero(&arena, &.{ row.m * TOPK }, .uint32);
        const scores = try allocZero(&arena, &.{ row.m * TOPK }, .bfloat16);
        const shared = try allocZero(&arena, &.{ row.m, KO }, .bfloat16);
        const gate_t = try allocZero(&arena, &.{row.m}, .bfloat16);
        const out_y = try allocZero(&arena, &.{ row.m, KO }, .bfloat16);
        fillBf16Rand(act, row.seed, 0.5);
        fillBf16Rand(w_dn, row.seed + 1, 0.25);
        fillExpertInds(inds, E, row.seed + 2);
        fillBf16Rand(scores, row.seed + 3, 0.8);
        fillBf16Rand(shared, row.seed + 4, 0.5);
        fillBf16Rand(gate_t, row.seed + 5, 1.0);

        const v1_ins = [_]qs.Tensor{ act, w_dn, inds, scores, shared, gate_t };
        const v1_outs = [_]qs.Tensor{out_y};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "IND_T", .value = .{ .dtype = .uint32 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K_OUT", .value = .{ .int = @intCast(KO) } },
            .{ .name = "INTER", .value = .{ .int = @intCast(INTER) } },
            .{ .name = "TOPK", .value = .{ .int = @intCast(TOPK) } },
        };
        var c2 = try compileV1(alloc, &ctx, row.label, &.{ "ACT", "W_DN", "INDS", "SCORES", "SHARED", "GATE" }, &.{"OUT"}, "#define BF16_MOE_MODE 2\n#define WITH_SHARED 1\n", v1_bf16_moe, &v1_ins, &v1_outs, &targs);
        defer c2.deinit(alloc);
        const v1_grid = [3]u32{ ((KO + 7) / 8) * 256, row.m, 1 };
        const sp: nax_bf16.bf16_moe_decode.S2WsumSpec = .{ .act = act, .w_dn = w_dn, .inds = inds, .scores = scores, .shared = shared, .gate = gate_t, .out = out_y, .num_experts = E, .topk = TOPK };
        const Ctx2 = struct { ctx: *qs.Context, c2: CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, sp: nax_bf16.bf16_moe_decode.S2WsumSpec };
        const rctx = Ctx2{ .ctx = &ctx, .c2 = c2, .ins = &v1_ins, .outs = &v1_outs, .grid = v1_grid, .sp = sp };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row.label, rctx, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                try dispatchV1(enc, a.ctx, a.c2, a.ins, a.outs, a.grid, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(a: Ctx2, enc: *qs.Encoder) !void {
                _ = try nax_bf16.bf16_moe_decode.encodeBf16MoeS2Wsum(a.ctx.dev, &a.ctx.pipelines, enc, a.sp);
            }
        }.f, &.{harness.parityBuffer("out", out_y)}, cfg);
    }

    try gate.finish(12, "bf16_moe_decode");
    try harness.doneSpeedGate();
}
