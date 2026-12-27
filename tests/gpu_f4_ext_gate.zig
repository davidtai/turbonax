// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Code Mutants & Paired A/B/B/A Speed Gate for F4-B (`groups/dense_int8/`, 32 live-caller graphs):
//!   - 14 `DenseFoldExt` plain/split graphs vs verbatim `src/kernels/gemm.metal` MODE 2
//!   - 4  `DenseFoldDet5Dn` (`FinalDn`) graphs vs verbatim `src/kernels/gemm.metal` MODE 2 + `TNX_FINAL_DN`
//!   - 9  `DenseNarrowExt` single-input graphs (B256F + RF, BM=16/32/64) vs verbatim `hint8_nax_narrow.metal` / `hint8_decode_narrow.metal`
//!   - 3  `DenseNarrowMulti3` graphs vs verbatim `hint8_nax_narrow.metal` NARROW_OP=3
//!   - 2  `DenseNarrowFused` (`MAX_M=8` & `MAX_M=16`) graphs vs verbatim `hint8_decode_narrow.metal` NARROW_OP=3
//!
//! Both v1 and v2 arms derive every tile, split-K, swizzle, 2D-order, BM/BN/NSG, and grid size
//! strictly from the single shared rules owner `src/dense_ext_rules.zig` (`dense.ext_rules`),
//! with runtime coverage assertions proving all 32/32 graphs are exercised.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const dense = @import("turbonax_dense_int8");
const harness = @import("gpu_gate_harness.zig");

const ext = dense.f4_ext_dispatch;
const ext_rules = dense.ext_rules;

const v1_gemm_src = @embedFile("v1_gemm_metal");
const v1_narrow_nax_src = @embedFile("v1_hint8_nax_narrow_metal");
const v1_narrow_dec_src = @embedFile("v1_hint8_decode_narrow_metal");
const v1_mpp_header = @embedFile("v1_mpp_metal");

/// Full signed int8 range `[-128, 127]` including `-128`.
fn fillI8(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(i8).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        slot.* = @bitCast(@as(u8, @truncate(r >> 56)));
    }
}

fn fillBf16(t: qs.Tensor, seed: u64) void {
    const s = t.hostSlice(u16).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        const f: f32 = (u / 65535.0) * 2.0 - 1.0;
        const bits: u32 = @bitCast(f);
        slot.* = @intCast(bits >> 16);
    }
}

fn fillPosF32(t: qs.Tensor, seed: u64, scale: f32) void {
    const s = t.hostSlice(f32).?;
    for (s, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @floatFromInt(r & 0xFFFF);
        slot.* = 0.002 + (u / 65535.0) * scale;
    }
}

fn rawBytes(t: qs.Tensor) []const u8 {
    return switch (t.dtype) {
        .bfloat16, .float16 => std.mem.sliceAsBytes(t.hostSlice(u16).?),
        .float32 => std.mem.sliceAsBytes(t.hostSlice(f32).?),
        .int32 => std.mem.sliceAsBytes(t.hostSlice(i32).?),
        .uint32 => std.mem.sliceAsBytes(t.hostSlice(u32).?),
        .int8 => std.mem.sliceAsBytes(t.hostSlice(i8).?),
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

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1Fold(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    cfg: ext_rules.tune.Config,
    out_dt: qs.DType,
    n_dim: u32,
    k_dim: u32,
    is_det5: bool,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define FB 256\n#define WROW 0\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n#define BK 64\n#define SWZ {d}\n#define ORDER2D {d}\n#define NO_DEAD_TG 0\n#define SPLIT {d}\n#define MODE2_PIPE 0\n{s}",
        .{
            cfg.bm,
            cfg.bn,
            cfg.nsg,
            cfg.swz,
            @as(u32, if (cfg.two) 1 else 0),
            cfg.split,
            if (is_det5) "#define TNX_FINAL_DN 1\n" else "",
        },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_gemm_src });
    defer allocator.free(src_full);

    const in_plain = [_][]const u8{ "x", "w", "xs", "ws" };
    const in_det5 = [_][]const u8{ "x", "w", "xs", "ws", "dn_acc", "dn_keys", "dn_vals", "dn_bloom", "dn_stat", "dn_gate" };
    const out_names = [_][]const u8{"y"};
    var name_buf: [96]u8 = undefined;
    const kname = try std.fmt.bufPrint(&name_buf, "v1_f4_fold_{s}_{d}x{d}_sg{d}_s{d}_2d{d}_sp{d}", .{
        if (is_det5) "det5" else "ext",
        cfg.bm,
        cfg.bn,
        cfg.nsg,
        cfg.swz,
        @as(u32, if (cfg.two) 1 else 0),
        cfg.split,
    });
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = if (is_det5) &in_det5 else &in_plain,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "N", .value = .{ .int = @intCast(n_dim) } },
        .{ .name = "K", .value = .{ .int = @intCast(k_dim) } },
        .{ .name = "T", .value = .{ .dtype = if (cfg.split > 1) .bfloat16 else out_dt } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1NarrowNax(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    multi3: bool,
    is_block: bool,
    bm: u32,
    bn: u32,
    nsg: u32,
    n0_split: u32,
    n01_split: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define NARROW_OP {d}\n#define IS_BLOCK {d}\n#define BM {d}\n#define BN {d}\n#define NSG {d}\n",
        .{
            @as(u32, if (multi3) 3 else 1),
            @as(u32, if (is_block) 1 else 0),
            bm,
            bn,
            nsg,
        },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_narrow_nax_src });
    defer allocator.free(src_full);

    const in_s = [_][]const u8{ "xq", "wq", "xs", "ws" };
    const in_m3 = [_][]const u8{ "xq0", "xs0", "xq1", "xs1", "xq2", "xs2", "wq", "ws" };
    const out_names = [_][]const u8{"y"};
    var name_buf: [96]u8 = undefined;
    const kname = try std.fmt.bufPrint(&name_buf, "v1_f4_narrow_{s}_blk{d}_{d}x{d}_sg{d}", .{
        if (multi3) "m3" else "nax",
        @as(u32, if (is_block) 1 else 0),
        bm,
        bn,
        nsg,
    });
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = if (multi3) &in_m3 else &in_s,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs_s = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    const targs_m3 = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "N0", .value = .{ .int = @intCast(n0_split) } },
        .{ .name = "N01", .value = .{ .int = @intCast(n01_split) } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, if (multi3) &targs_m3 else &targs_s);
    errdefer gen.deinit(allocator);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn compileV1NarrowDecB256F(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bn: u32,
    nsg: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const defs = try std.fmt.allocPrint(
        allocator,
        "#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define XS_BLK_MAJOR 0\n#define BN {d}\n#define NSG {d}\n",
        .{ bn, nsg },
    );
    defer allocator.free(defs);
    const src_full = try std.fmt.allocPrint(allocator, "{s}{s}", .{ defs, v1_narrow_dec_src });
    defer allocator.free(src_full);

    const in_s = [_][]const u8{ "xq", "wq", "xs", "ws" };
    const out_names = [_][]const u8{"y"};
    var name_buf: [64]u8 = undefined;
    const kname = try std.fmt.bufPrint(&name_buf, "v1_f4_narrow_b256f_bn{d}_sg{d}", .{ bn, nsg });
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = &in_s,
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

fn compileV1NarrowFused(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    max_m: u32,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
) !V1Compiled {
    const src_full = try std.fmt.allocPrint(allocator, "#define NARROW_OP 3\n#define NSG 4\n{s}", .{v1_narrow_dec_src});
    defer allocator.free(src_full);
    const in_s = [_][]const u8{ "x", "wq", "ws" };
    const out_names = [_][]const u8{"y"};
    var name_buf: [48]u8 = undefined;
    const kname = try std.fmt.bufPrint(&name_buf, "v1_f4_narrow_fused_m{d}", .{max_m});
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = kname,
        .input_names = &in_s,
        .output_names = &out_names,
        .source = src_full,
        .header = v1_mpp_header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "MAX_M", .value = .{ .int = @intCast(max_m) } },
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, &targs);
    errdefer gen.deinit(allocator);
    const pso = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
    return .{ .gen = gen, .pso = pso };
}

fn compileMutatedKernel(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    needle: []const u8,
    repl: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingSource;
    if (std.mem.indexOf(u8, src, needle) == null) return error.MutantNeedleNotFound;
    const mut_src = try std.mem.replaceOwned(u8, allocator, src, needle, repl);
    defer allocator.free(mut_src);
    return harness.compileRuntimeMslWithCache(dev, cache, mut_src, bundle.fn_name_z, bundle.math_mode, fc);
}

fn runFoldExtCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    label: []const u8,
    route: ext_rules.FoldRoute,
    arch: []const u8,
    out_dt_oc: qs.op_contract.DType,
    m: u32,
    n: u32,
    k: u32,
    seed: u64,
    fill_all_neg128: bool,
    covered_opt: ?*[ext.FOLD_EXT_TABLE.len]bool,
    speed_gate: ?*harness.SpeedGate,
) !void {
    try arena.reset();
    const cfg = ext_rules.foldConfigFor(arch, @intCast(m), @intCast(n), @intCast(k), route);
    const split: u32 = @intCast(cfg.split);
    const tile = ext.foldTileFromConfig(cfg) orelse return error.UnsupportedTuneTile;
    const eff_out_oc: qs.op_contract.DType = if (split > 1) .float32 else out_dt_oc;
    const ridx = ext.lookupFoldExtRowIndex(tile, split > 1, eff_out_oc) orelse return error.InvalidDType;
    const out_dt: qs.DType = @fromBackingInt(@intCast(@backingInt(eff_out_oc)));

    const nb = k / 256;
    const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
    const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(nb), @intCast(m) }, .float32);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(n) }, .float32);
    const y1 = try arena.allocTensor(&.{ @intCast(m * split), @intCast(n) }, out_dt);
    const y2 = try arena.allocTensor(&.{ @intCast(m * split), @intCast(n) }, out_dt);
    if (fill_all_neg128) {
        @memset(x.hostSlice(i8).?, -128);
        @memset(w.hostSlice(i8).?, -128);
        @memset(xs.hostSlice(f32).?, 0.001);
        @memset(ws.hostSlice(f32).?, 0.001);
    } else {
        fillI8(x, seed);
        fillI8(w, seed + 1);
        fillPosF32(xs, seed + 2, 0.02);
        fillPosF32(ws, seed + 3, 0.02);
    }

    const ins = [_]qs.Tensor{ x, w, xs, ws };
    const outs1 = [_]qs.Tensor{y1};
    var v1 = try compileV1Fold(allocator, ctx, cfg, out_dt, n, k, false, &ins, &outs1);
    defer v1.deinit(allocator);

    const tgs = ext_rules.sliceThreadgroups(cfg, m, n) * split;
    const tg_x: u32 = @intCast(cfg.nsg * 32);
    const grid_th: [3]u32 = .{ tgs * tg_x, 1, 1 };
    const tg_th: [3]u32 = .{ tg_x, 1, 1 };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, grid_th, tg_th, null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const spec: ext.FoldExtSpec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y2, .route = route };
    const pso_v2 = try ext.prewarmFoldExt(ctx.dev, &ctx.pipelines, eff_out_oc, m, n, k, route);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const res = try ext.encodeFoldExtFc(ctx.dev, &ctx.pipelines, &enc, spec);
        try std.testing.expectEqualStrings(dense.common.graphNameFromBundle(ext.FOLD_EXT_TABLE[ridx].bundle), res.graph_name);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try expectBitExact(label, y1, y2);
    if (covered_opt) |cov| cov[ridx] = true;

    if (speed_gate) |sg| {
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [4]qs.Tensor,
            spec: ext.FoldExtSpec,
            grid_th: [3]u32,
            tg_th: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try ext.encodeFoldExtWithPso(a.ctx.dev, enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("fold_ext.y", y2)};
        _ = try harness.runStandardSpeedRow(allocator, sg, ctx, label, Arm{
            .ctx = ctx,
            .v1 = &v1,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = grid_th,
            .tg_th = tg_th,
        }, Arm.encOld, Arm.encNew, &pbufs, .{});
    }
}

test "gpu-f4-ext-parity: all 32 live-caller F4-B graphs 0-ULP + K=65536 + code mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    const arch = ctx.dev.info.archName();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    var covered_fold: [ext.FOLD_EXT_TABLE.len]bool = @splat(false);
    var covered_det5: [ext.FOLD_DET5_TABLE.len]bool = @splat(false);
    var covered_narrow: [ext.NARROW_EXT_TABLE.len]bool = @splat(false);
    var covered_m3: [ext.NARROW_M3_TABLE.len]bool = @splat(false);
    var covered_fused: [2]bool = @splat(false);

    // 1. All 14 FoldExt graphs driven strictly through `ext_rules.foldConfigFor` (+ K=65536 all -128 stress)
    const FoldParityCase = struct {
        label: []const u8,
        route: ext_rules.FoldRoute,
        out_dt: qs.op_contract.DType,
        m: u32,
        n: u32,
        k: u32,
        all_neg128: bool = false,
    };
    const fold_parity_cases = [_]FoldParityCase{
        .{ .label = "fext_32x32_bf16", .route = .small_m_mode5, .out_dt = .bfloat16, .m = 101, .n = 1024, .k = 2048 },
        .{ .label = "fext_32x32_sp_f32", .route = .small_m_mode6, .out_dt = .float32, .m = 29, .n = 1024, .k = 2048 },
        .{ .label = "fext_32x64_sp_f32", .route = .small_m_mode6, .out_dt = .float32, .m = 29, .n = 2048, .k = 4096 },
        .{ .label = "fext_64x32_bf16", .route = .small_m_mode6, .out_dt = .bfloat16, .m = 131, .n = 2048, .k = 4096 },
        .{ .label = "fext_64x32_sp_f32", .route = .small_m_mode6, .out_dt = .float32, .m = 53, .n = 1024, .k = 2048 },
        .{ .label = "fext_64x64_bf16", .route = .small_m_mode6, .out_dt = .bfloat16, .m = 53, .n = 9856, .k = 2048 },
        .{ .label = "fext_64x64_sp_f32", .route = .small_m_mode6, .out_dt = .float32, .m = 53, .n = 2048, .k = 4096 },
        .{ .label = "fext_64x128_bf16_edge", .route = .block_rows, .out_dt = .bfloat16, .m = 73, .n = 143, .k = 768 },
        .{ .label = "fext_64x128_f32_edge", .route = .block_rows, .out_dt = .float32, .m = 73, .n = 143, .k = 768 },
        .{ .label = "fext_128x64_bf16", .route = .block_rows, .out_dt = .bfloat16, .m = 141, .n = 2048, .k = 512 },
        .{ .label = "fext_128x64_f32", .route = .block_rows, .out_dt = .float32, .m = 141, .n = 2048, .k = 512 },
        .{ .label = "fext_128x64_sp_f32", .route = .block_rows, .out_dt = .float32, .m = 53, .n = 256, .k = 8192 },
        .{ .label = "fext_256x64_bf16", .route = .block_rows, .out_dt = .bfloat16, .m = 2048, .n = 1024, .k = 1024 },
        .{ .label = "fext_256x64_f32", .route = .block_rows, .out_dt = .float32, .m = 2048, .n = 1024, .k = 1024 },
        .{ .label = "fext_k65536_all_neg128", .route = .block_rows, .out_dt = .bfloat16, .m = 4, .n = 64, .k = 65536, .all_neg128 = true },
    };
    for (fold_parity_cases, 0..) |c, idx| {
        try runFoldExtCase(allocator, &ctx, &arena, c.label, c.route, arch, c.out_dt, c.m, c.n, c.k, 0xB000 + idx * 17, c.all_neg128, &covered_fold, null);
    }

    // 2. All 4 FoldDet5Dn (`FinalDn`) graphs driven strictly through `ext_rules.foldConfigFor` (with planted overflow hash + bloom hit)
    const Det5Case = struct { label: []const u8, route: ext_rules.FoldRoute, m: u32 };
    const det5_parity_cases = [_]Det5Case{
        .{ .label = "det5_64x32_mode6", .route = .small_m_mode6, .m = 131 },
        .{ .label = "det5_64x64_mode7", .route = .small_m_mode7, .m = 195 },
        .{ .label = "det5_64x128_block_rows_m11", .route = .block_rows, .m = 11 },
        .{ .label = "det5_128x64_block_rows", .route = .block_rows, .m = 73 },
    };
    for (det5_parity_cases, 0..) |c, idx| {
        try arena.reset();
        const m = c.m;
        const n: u32 = 2048;
        const k: u32 = 512;
        const cfg = ext_rules.foldConfigFor(arch, @intCast(m), @intCast(n), @intCast(k), c.route);
        const ridx = ext.lookupFoldDet5RowIndex(ext.foldTileFromConfig(cfg).?).?;

        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
        const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const xs = try arena.allocTensor(&.{ 2, @intCast(m) }, .float32);
        const ws = try arena.allocTensor(&.{ 2, @intCast(n) }, .float32);
        const dn_acc = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .int32);
        const dn_keys = try arena.allocTensor(&.{524288}, .uint32);
        const dn_vals = try arena.allocTensor(&.{524288}, .int32);
        const dn_bloom = try arena.allocTensor(&.{4096}, .uint32);
        const dn_stat = try arena.allocTensor(&.{1}, .uint32);
        const dn_gate = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);

        fillI8(x, 0xC000 + idx);
        fillI8(w, 0xC100 + idx);
        fillPosF32(xs, 0xC200 + idx, 0.02);
        fillPosF32(ws, 0xC300 + idx, 0.02);
        fillBf16(dn_gate, 0xC400 + idx);
        for (dn_acc.hostSlice(i32).?, 0..) |*s, j| s.* = @as(i32, @intCast(@mod(@as(i64, @intCast(j * 131 + 7)), 100000))) - 50000;
        @memset(dn_keys.hostSlice(u32).?, 0);
        @memset(dn_vals.hostSlice(i32).?, 0);
        @memset(dn_bloom.hostSlice(u32).?, 0);
        const off_dn: u32 = 5 * n + 19;
        const bit_dn: u32 = (off_dn >> 2) & 131071;
        dn_bloom.hostSlice(u32).?[bit_dn >> 5] |= (@as(u32, 1) << @intCast(bit_dn & 31));
        const key_dn: u32 = off_dn + 1;
        const slot_dn: u32 = (key_dn *% 2654435761) & 524287;
        dn_keys.hostSlice(u32).?[slot_dn] = key_dn;
        dn_vals.hostSlice(i32).?[slot_dn] = 3;
        dn_stat.hostSlice(u32).?[0] = 1;

        const ins = [_]qs.Tensor{ x, w, xs, ws, dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate };
        const outs1 = [_]qs.Tensor{y1};
        var v1 = try compileV1Fold(allocator, &ctx, cfg, .bfloat16, n, k, true, &ins, &outs1);
        defer v1.deinit(allocator);

        const tgs = ext_rules.sliceThreadgroups(cfg, m, n);
        const tg_x: u32 = @intCast(cfg.nsg * 32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ tgs * tg_x, 1, 1 }, .{ tg_x, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        _ = try ext.prewarmFoldDet5(ctx.dev, &ctx.pipelines, m, c.route);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const res = try ext.encodeFoldDet5Fc(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x,
                .w = w,
                .xs = xs,
                .ws = ws,
                .dn_acc = dn_acc,
                .dn_keys = dn_keys,
                .dn_vals = dn_vals,
                .dn_bloom = dn_bloom,
                .dn_stat = dn_stat,
                .dn_gate = dn_gate,
                .y = y2,
                .route = c.route,
            });
            try std.testing.expectEqualStrings(dense.common.graphNameFromBundle(ext.FOLD_DET5_TABLE[ridx].bundle), res.graph_name);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitExact(c.label, y1, y2);
        covered_det5[ridx] = true;
    }

    // 3. All 9 NarrowExt single-input graphs driven strictly through `ext_rules.narrowConfigFor` (RF + B256F + b256f_small_m)
    const NarrowParityCase = struct {
        label: []const u8,
        route: ext_rules.NarrowRoute,
        m: u32,
        n: u32,
        k: u32 = 512,
        is_block: bool,
    };
    const narrow_parity_cases = [_]NarrowParityCase{
        .{ .label = "next_16x32_sg4_b256f", .route = .b256f_small_m, .m = 11, .n = 128, .is_block = true },
        .{ .label = "next_16x64_sg4_rf", .route = .default, .m = 11, .n = 128, .is_block = false },
        .{ .label = "next_16x64_sg4_blk", .route = .default, .m = 11, .n = 128, .is_block = true },
        .{ .label = "next_16x64_sg4_b256f_m24", .route = .b256f_small_m, .m = 24, .n = 2112, .is_block = true },
        .{ .label = "next_16x128_sg2_rf", .route = .dflash_batch, .m = 11, .n = 256, .is_block = false },
        .{ .label = "next_16x128_sg2_blk", .route = .dflash_batch, .m = 11, .n = 256, .is_block = true },
        .{ .label = "next_32x32_sg2_rf", .route = .dflash_batch, .m = 25, .n = 128, .is_block = false },
        .{ .label = "next_32x64_sg4_rf", .route = .default, .m = 25, .n = 128, .is_block = false },
        .{ .label = "next_32x64_sg4_blk", .route = .default, .m = 25, .n = 128, .is_block = true },
        .{ .label = "next_32x128_sg2_n2432_rf", .route = .dflash_batch, .m = 25, .n = 2432, .is_block = false },
        .{ .label = "next_64x32_sg2_rf", .route = .dflash_batch, .m = 51, .n = 128, .is_block = false },
        .{ .label = "next_64x64_sg4_blk", .route = .default, .m = 51, .n = 128, .is_block = true },
        .{ .label = "next_64x128_sg4_n2432_rf", .route = .dflash_batch, .m = 51, .n = 2432, .is_block = false },
    };
    for (narrow_parity_cases, 0..) |c, idx| {
        try arena.reset();
        const sched = ext_rules.narrowConfigFor(c.m, c.n, c.route).?;
        const ridx = ext.lookupNarrowExtRowIndex(sched.bm, sched.bn, sched.eff_nsg).?;
        const nb = c.k / 256;

        const xq = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, .int8);
        const wq = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k) }, .int8);
        const xs = if (c.is_block) try arena.allocTensor(&.{ @intCast(c.m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(c.m)}, .float32);
        const ws = if (!c.is_block)
            try arena.allocTensor(&.{@intCast(c.n)}, .float32)
        else if (sched.ws_blk_major)
            try arena.allocTensor(&.{ @intCast(nb), @intCast(c.n) }, .float32)
        else
            try arena.allocTensor(&.{ @intCast(c.n), @intCast(nb) }, .float32);
        const y1 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        fillI8(xq, 0xD000 + idx * 7);
        fillI8(wq, 0xD100 + idx * 7);
        fillPosF32(xs, 0xD200 + idx, 0.02);
        fillPosF32(ws, 0xD300 + idx, 0.02);

        const ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const outs1 = [_]qs.Tensor{y1};
        var v1 = if (sched.ws_blk_major)
            try compileV1NarrowDecB256F(allocator, &ctx, sched.bn, sched.eff_nsg, &ins, &outs1)
        else
            try compileV1NarrowNax(allocator, &ctx, false, c.is_block, sched.bm, sched.bn, sched.eff_nsg, 0, 0, &ins, &outs1);
        defer v1.deinit(allocator);

        const tgs: u32 = @intCast(ext_rules.narrowGridTgs(sched, c.m, c.n));
        const tg_x = sched.eff_nsg * 32;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ tgs * tg_x, 1, 1 }, .{ tg_x, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        _ = try ext.prewarmNarrowExt(ctx.dev, &ctx.pipelines, c.m, c.n, c.is_block, c.route);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            const res = try ext.encodeNarrowExtFc(ctx.dev, &ctx.pipelines, &enc, .{
                .xq = xq,
                .wq = wq,
                .xs = xs,
                .ws = ws,
                .y = y2,
                .route = c.route,
            });
            try std.testing.expectEqualStrings(dense.common.graphNameFromBundle(ext.NARROW_EXT_TABLE[ridx].bundle), res.graph_name);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitExact(c.label, y1, y2);
        covered_narrow[ridx] = true;
    }

    // 4. All 3 Multi3 graphs (`16x64`, `32x64`, `64x64`, both RF and B256F)
    for ([_]u32{ 11, 25, 51 }, 0..) |m, idx| {
        const n: u32 = 256;
        const k: u32 = 512;
        const nb = k / 256;
        const n0_s: u32 = 64;
        const n01_s: u32 = 192;
        const sched = ext_rules.narrowConfigFor(m, n, .default).?;
        for ([_]bool{ false, true }) |is_block| {
            try arena.reset();
            const xq0 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
            const xq1 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
            const xq2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
            const xs0 = if (is_block) try arena.allocTensor(&.{ @intCast(m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(m)}, .float32);
            const xs1 = if (is_block) try arena.allocTensor(&.{ @intCast(m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(m)}, .float32);
            const xs2 = if (is_block) try arena.allocTensor(&.{ @intCast(m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(m)}, .float32);
            const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
            const ws = if (is_block) try arena.allocTensor(&.{ @intCast(n), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(n)}, .float32);
            const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
            const blk_u: u64 = @intFromBool(is_block);
            fillI8(xq0, 0xE001 + idx + blk_u * 100);
            fillI8(xq1, 0xE011 + idx + blk_u * 100);
            fillI8(xq2, 0xE021 + idx + blk_u * 100);
            fillPosF32(xs0, 0xE101 + idx, 0.02);
            fillPosF32(xs1, 0xE111 + idx, 0.02);
            fillPosF32(xs2, 0xE121 + idx, 0.02);
            fillI8(wq, 0xE201 + idx);
            fillPosF32(ws, 0xE301 + idx, 0.02);

            const ins = [_]qs.Tensor{ xq0, xs0, xq1, xs1, xq2, xs2, wq, ws };
            const outs1 = [_]qs.Tensor{y1};
            var v1 = try compileV1NarrowNax(allocator, &ctx, true, is_block, sched.bm, 64, 4, n0_s, n01_s, &ins, &outs1);
            defer v1.deinit(allocator);
            const tgs: u32 = @intCast(ext_rules.narrowGridTgs(sched, m, n));
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ tgs * 128, 1, 1 }, .{ 128, 1, 1 }, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            _ = try ext.prewarmNarrowM3(ctx.dev, &ctx.pipelines, m, is_block);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                const res = try ext.encodeNarrowM3Fc(ctx.dev, &ctx.pipelines, &enc, .{
                    .xq0 = xq0,
                    .xs0 = xs0,
                    .xq1 = xq1,
                    .xs1 = xs1,
                    .xq2 = xq2,
                    .xs2 = xs2,
                    .wq = wq,
                    .ws = ws,
                    .y = y2,
                    .n0_split = n0_s,
                    .n01_split = n01_s,
                });
                try std.testing.expectEqualStrings(dense.common.graphNameFromBundle(ext.NARROW_M3_TABLE[idx].bundle), res.graph_name);
                enc.end();
                _ = try cb.commitAndWait();
            }
            var lbl_buf: [128]u8 = undefined;
            const label = try std.fmt.bufPrint(&lbl_buf, "m3_{d}_blk{d}", .{ idx, @as(u32, @intFromBool(is_block)) });
            try expectBitExact(label, y1, y2);
        }
        covered_m3[idx] = true;
    }

    // 5. Both NarrowFused graphs (`MAX_M=8` at M=5, `MAX_M=16` at M=13)
    for ([_]u32{ 5, 13 }, 0..) |m, idx| {
        try arena.reset();
        const n: u32 = 256;
        const k: u32 = 512;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
        const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        fillBf16(x, 0xF001 + m);
        fillI8(wq, 0xF101 + m);
        fillPosF32(ws, 0xF201 + m, 0.02);

        const ins = [_]qs.Tensor{ x, wq, ws };
        const outs1 = [_]qs.Tensor{y1};
        var v1 = try compileV1NarrowFused(allocator, &ctx, if (m <= 8) 8 else 16, &ins, &outs1);
        defer v1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, &ins, &outs1, .{ (n / 64) * 128, 1, 1 }, .{ 128, 1, 1 }, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ext.encodeNarrowFused(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .wq = wq, .ws = ws, .y = y2 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var lbl_buf: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&lbl_buf, "narrow_fused_m{d}", .{m});
        try expectBitExact(label, y1, y2);
        covered_fused[idx] = true;
    }

    // Runtime coverage gate: every single one of the 32 F4-B graphs was executed through `ext_rules`
    for (covered_fold) |ok| try std.testing.expect(ok);
    for (covered_det5) |ok| try std.testing.expect(ok);
    for (covered_narrow) |ok| try std.testing.expect(ok);
    for (covered_m3) |ok| try std.testing.expect(ok);
    for (covered_fused) |ok| try std.testing.expect(ok);

    // 6. Real compiled GPU code mutants across all 5 F4-B families
    {
        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();

        // 6a. FoldExt scale-fold mutant
        {
            try arena.reset();
            const x = try arena.allocTensor(&.{ 73, 512 }, .int8);
            const w = try arena.allocTensor(&.{ 143, 512 }, .int8);
            const xs = try arena.allocTensor(&.{ 2, 73 }, .float32);
            const ws = try arena.allocTensor(&.{ 2, 143 }, .float32);
            const y_ok = try arena.allocTensor(&.{ 73, 143 }, .bfloat16);
            const y_mut = try arena.allocTensor(&.{ 73, 143 }, .bfloat16);
            fillI8(x, 8001);
            fillI8(w, 8002);
            fillPosF32(xs, 8003, 0.02);
            fillPosF32(ws, 8004, 0.02);
            const spec: ext.FoldExtSpec = .{ .x = x, .w = w, .xs = xs, .ws = ws, .y = y_ok };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeFoldExt(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const cfg = ext_rules.foldConfigFor(arch, 73, 143, 512, .block_rows);
            const fc = try ext.makeFoldExtFnConstants(143, 512, cfg);
            const bundle = ext.FOLD_EXT_TABLE[ext.lookupFoldExtRowIndex(ext.foldTileFromConfig(cfg).?, false, .bfloat16).?].bundle;
            const pso_mut = try compileMutatedKernel(
                allocator,
                ctx.dev,
                &mut_cache,
                bundle,
                &fc,
                "acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]);",
                "acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]) + 1.0f;",
            );
            var sp_mut = spec;
            sp_mut.y = y_mut;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeFoldExtWithPso(ctx.dev, &enc, pso_mut, sp_mut);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_ext_fold_mutant", y_ok, y_mut);
        }

        // 6b. FoldDet5 overflow-hash mutant
        {
            try arena.reset();
            const m: u32 = 73;
            const n: u32 = 2048;
            const k: u32 = 512;
            const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .int8);
            const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
            const xs = try arena.allocTensor(&.{ 2, @intCast(m) }, .float32);
            const ws = try arena.allocTensor(&.{ 2, @intCast(n) }, .float32);
            const dn_acc = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .int32);
            const dn_keys = try arena.allocTensor(&.{524288}, .uint32);
            const dn_vals = try arena.allocTensor(&.{524288}, .int32);
            const dn_bloom = try arena.allocTensor(&.{4096}, .uint32);
            const dn_stat = try arena.allocTensor(&.{1}, .uint32);
            const dn_gate = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
            const y_ok = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
            const y_mut = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
            fillI8(x, 8011);
            fillI8(w, 8012);
            fillPosF32(xs, 8013, 0.02);
            fillPosF32(ws, 8014, 0.02);
            fillBf16(dn_gate, 8015);
            @memset(dn_acc.hostSlice(i32).?, 0);
            @memset(dn_keys.hostSlice(u32).?, 0);
            @memset(dn_vals.hostSlice(i32).?, 0);
            @memset(dn_bloom.hostSlice(u32).?, 0);
            const off_dn: u32 = 3 * n + 11;
            const bit_dn: u32 = (off_dn >> 2) & 131071;
            dn_bloom.hostSlice(u32).?[bit_dn >> 5] |= (@as(u32, 1) << @intCast(bit_dn & 31));
            const key_dn: u32 = off_dn + 1;
            const slot_dn: u32 = (key_dn *% 2654435761) & 524287;
            dn_keys.hostSlice(u32).?[slot_dn] = key_dn;
            dn_vals.hostSlice(i32).?[slot_dn] = 7;
            dn_stat.hostSlice(u32).?[0] = 1;

            const spec: ext.FoldDet5Spec = .{
                .x = x,
                .w = w,
                .xs = xs,
                .ws = ws,
                .dn_acc = dn_acc,
                .dn_keys = dn_keys,
                .dn_vals = dn_vals,
                .dn_bloom = dn_bloom,
                .dn_stat = dn_stat,
                .dn_gate = dn_gate,
                .y = y_ok,
            };
            _ = try ext.prewarmFoldDet5(ctx.dev, &ctx.pipelines, m, .block_rows);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeFoldDet5Fc(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const cfg = ext_rules.foldConfigFor(arch, @intCast(m), n, k, .block_rows);
            const fc = try ext.makeFoldExtFnConstants(n, k, cfg);
            const bundle = ext.FOLD_DET5_TABLE[ext.lookupFoldDet5RowIndex(ext.foldTileFromConfig(cfg).?).?].bundle;
            const pso_mut = try compileMutatedKernel(
                allocator,
                ctx.dev,
                &mut_cache,
                bundle,
                &fc,
                "routed_dn = metal::fma(float(dn_vals[slot_dn]), 32.0f, routed_dn);",
                "routed_dn = metal::fma(float(dn_vals[slot_dn]), 0.0f, routed_dn);",
            );
            var sp_mut = spec;
            sp_mut.y = y_mut;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeFoldDet5WithPso(ctx.dev, &enc, pso_mut, sp_mut);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_ext_det5_overflow_mutant", y_ok, y_mut);
        }

        // 6c. NarrowExt RF scale mutant
        {
            try arena.reset();
            const xq = try arena.allocTensor(&.{ 11, 256 }, .int8);
            const wq = try arena.allocTensor(&.{ 128, 256 }, .int8);
            const xs = try arena.allocTensor(&.{11}, .float32);
            const ws = try arena.allocTensor(&.{128}, .float32);
            const y_ok = try arena.allocTensor(&.{ 11, 128 }, .bfloat16);
            const y_mut = try arena.allocTensor(&.{ 11, 128 }, .bfloat16);
            fillI8(xq, 8021);
            fillI8(wq, 8022);
            fillPosF32(xs, 8023, 0.02);
            fillPosF32(ws, 8024, 0.02);
            const spec: ext.NarrowExtSpec = .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y_ok };
            _ = try ext.prewarmNarrowExt(ctx.dev, &ctx.pipelines, 11, 128, false, .default);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowExtFc(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const fc = try ext.makeNarrowExtFnConstants(false, false);
            const bundle = ext.NARROW_EXT_TABLE[ext.lookupNarrowExtRowIndex(16, 64, 4).?].bundle;
            const pso_mut = try compileMutatedKernel(
                allocator,
                ctx.dev,
                &mut_cache,
                bundle,
                &fc,
                "acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);",
                "acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]) + 1.0f;",
            );
            var sp_mut = spec;
            sp_mut.y = y_mut;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowExtWithPso(&enc, pso_mut, sp_mut);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_ext_narrow_rf_mutant", y_ok, y_mut);
        }

        // 6d. NarrowM3 RF scale mutant
        {
            try arena.reset();
            const xq0 = try arena.allocTensor(&.{ 11, 256 }, .int8);
            const xq1 = try arena.allocTensor(&.{ 11, 256 }, .int8);
            const xq2 = try arena.allocTensor(&.{ 11, 256 }, .int8);
            const xs0 = try arena.allocTensor(&.{11}, .float32);
            const xs1 = try arena.allocTensor(&.{11}, .float32);
            const xs2 = try arena.allocTensor(&.{11}, .float32);
            const wq = try arena.allocTensor(&.{ 192, 256 }, .int8);
            const ws = try arena.allocTensor(&.{192}, .float32);
            const y_ok = try arena.allocTensor(&.{ 11, 192 }, .bfloat16);
            const y_mut = try arena.allocTensor(&.{ 11, 192 }, .bfloat16);
            fillI8(xq0, 8031);
            fillI8(xq1, 8032);
            fillI8(xq2, 8033);
            fillPosF32(xs0, 8034, 0.02);
            fillPosF32(xs1, 8035, 0.02);
            fillPosF32(xs2, 8036, 0.02);
            fillI8(wq, 8037);
            fillPosF32(ws, 8038, 0.02);
            const spec: ext.NarrowM3Spec = .{
                .xq0 = xq0,
                .xs0 = xs0,
                .xq1 = xq1,
                .xs1 = xs1,
                .xq2 = xq2,
                .xs2 = xs2,
                .wq = wq,
                .ws = ws,
                .y = y_ok,
                .n0_split = 64,
                .n01_split = 128,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowM3(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const fc = try ext.makeNarrowExtFnConstants(false, false);
            const pso_mut = try compileMutatedKernel(
                allocator,
                ctx.dev,
                &mut_cache,
                ext.NARROW_M3_TABLE[0].bundle,
                &fc,
                "acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);",
                "acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]) + 1.0f;",
            );
            var sp_mut = spec;
            sp_mut.y = y_mut;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowM3WithPso(&enc, pso_mut, sp_mut);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_ext_narrow_m3_mutant", y_ok, y_mut);
        }

        // 6e. NarrowFused weight-scale mutant
        {
            try arena.reset();
            const x = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
            const wq = try arena.allocTensor(&.{ 128, 256 }, .int8);
            const ws = try arena.allocTensor(&.{128}, .float32);
            const y_ok = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
            const y_mut = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
            fillBf16(x, 8101);
            fillI8(wq, 8102);
            fillPosF32(ws, 8103, 0.02);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowFused(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .wq = wq, .ws = ws, .y = y_ok });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const pso_mut = try compileMutatedKernel(
                allocator,
                ctx.dev,
                &mut_cache,
                ext.NARROW_FUSED_M8_BUNDLE,
                &.none,
                "bfloat(acc[idx_] * float(b.qs__op_ws[n0 + col_]))",
                "bfloat(acc[idx_] * float(b.qs__op_ws[n0 + col_]) + 1.0f)",
            );
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ext.encodeNarrowFusedWithPso(&enc, pso_mut, .{ .x = x, .wq = wq, .ws = ws, .y = y_mut });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try expectNotEqualBytes("f4_ext_narrow_fused_mutant", y_ok, y_mut);
        }
    }
    std.debug.print("[F4-EXT-PARITY] 32/32 graphs + K=65536(-128) + B256F/RF + Multi3 + 5/5 mutants PASS\n", .{});
}

test "gpu-f4-ext-abba: real caller shapes paired A/B/B/A speed gate" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(640 * 1024 * 1024);
    defer arena.deinit();

    const arch = ctx.dev.info.archName();
    var gate: harness.SpeedGate = .{};

    // 1. FoldExt live caller shapes via `ext_rules.foldConfigFor` (10 rows)
    const FoldSpeedRow = struct {
        label: []const u8,
        route: ext_rules.FoldRoute,
        out_dt: qs.op_contract.DType,
        m: u32,
        n: u32,
        k: u32,
    };
    const fold_cases = [_]FoldSpeedRow{
        .{ .label = "ink2_fold_1024x8640x2304_128x64", .route = .block_rows, .out_dt = .bfloat16, .m = 1024, .n = 8640, .k = 2304 },
        .{ .label = "ink2_fold_2048x8640x2304_256x64", .route = .block_rows, .out_dt = .bfloat16, .m = 2048, .n = 8640, .k = 2304 },
        .{ .label = "ink2_fold_f32_2048x8640x2304_256x64", .route = .block_rows, .out_dt = .float32, .m = 2048, .n = 8640, .k = 2304 },
        .{ .label = "ds41_fold_f32_512x5120x5120_64x128", .route = .block_rows, .out_dt = .float32, .m = 512, .n = 5120, .k = 5120 },
        .{ .label = "q4_hc_down_64x256x8192_128x64_sp2", .route = .block_rows, .out_dt = .float32, .m = 64, .n = 256, .k = 8192 },
        .{ .label = "q4_smallm_32x2048x4096_32x64_sp4", .route = .small_m_mode6, .out_dt = .float32, .m = 32, .n = 2048, .k = 4096 },
        .{ .label = "q4_smallm_64x2048x4096_64x64_sp4", .route = .small_m_mode6, .out_dt = .float32, .m = 64, .n = 2048, .k = 4096 },
        .{ .label = "q4_smallm_128x2048x4096_64x32", .route = .small_m_mode6, .out_dt = .bfloat16, .m = 128, .n = 2048, .k = 4096 },
        .{ .label = "q4_smallm_256x12288x2048_64x128", .route = .small_m_mode7, .out_dt = .bfloat16, .m = 256, .n = 12288, .k = 2048 },
        .{ .label = "q4_smallm_32x1024x2048_32x32_sp4", .route = .small_m_mode6, .out_dt = .float32, .m = 32, .n = 1024, .k = 2048 },
    };
    for (fold_cases, 0..) |c, i| {
        try runFoldExtCase(allocator, &ctx, &arena, c.label, c.route, arch, c.out_dt, c.m, c.n, c.k, 0x9000 + i * 13, false, null, &gate);
    }

    // 2. FoldDet5 (`FinalDn`, Qwen4 shared-expert down 2048x512, 3 rows covering all 3 tiles)
    const det5_cases = [_]struct { label: []const u8, route: ext_rules.FoldRoute, m: u32 }{
        .{ .label = "q4_det5_128x2048x512_64x32", .route = .small_m_mode6, .m = 128 },
        .{ .label = "q4_det5_192x2048x512_64x64", .route = .small_m_mode7, .m = 192 },
        .{ .label = "q4_det5_512x2048x512_128x64", .route = .block_rows, .m = 512 },
    };
    for (det5_cases, 0..) |c, i| {
        try arena.reset();
        const n: u32 = 2048;
        const k: u32 = 512;
        const cfg = ext_rules.foldConfigFor(arch, @intCast(c.m), @intCast(n), @intCast(k), c.route);
        const x = try arena.allocTensor(&.{ @intCast(c.m), @intCast(k) }, .int8);
        const w = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const xs = try arena.allocTensor(&.{ 2, @intCast(c.m) }, .float32);
        const ws = try arena.allocTensor(&.{ 2, @intCast(n) }, .float32);
        const dn_acc = try arena.allocTensor(&.{ @intCast(c.m), @intCast(n) }, .int32);
        const dn_keys = try arena.allocTensor(&.{524288}, .uint32);
        const dn_vals = try arena.allocTensor(&.{524288}, .int32);
        const dn_bloom = try arena.allocTensor(&.{4096}, .uint32);
        const dn_stat = try arena.allocTensor(&.{1}, .uint32);
        const dn_gate = try arena.allocTensor(&.{@intCast(c.m)}, .bfloat16);
        const y = try arena.allocTensor(&.{ @intCast(c.m), @intCast(n) }, .bfloat16);
        fillI8(x, 0x9200 + i);
        fillI8(w, 0x9210 + i);
        fillPosF32(xs, 0x9220 + i, 0.02);
        fillPosF32(ws, 0x9230 + i, 0.02);
        fillBf16(dn_gate, 0x9240 + i);
        @memset(dn_acc.hostSlice(i32).?, 100);
        @memset(dn_keys.hostSlice(u32).?, 0);
        @memset(dn_vals.hostSlice(i32).?, 0);
        @memset(dn_bloom.hostSlice(u32).?, 0);
        dn_stat.hostSlice(u32).?[0] = 0;

        const ins = [_]qs.Tensor{ x, w, xs, ws, dn_acc, dn_keys, dn_vals, dn_bloom, dn_stat, dn_gate };
        const outs = [_]qs.Tensor{y};
        var v1 = try compileV1Fold(allocator, &ctx, cfg, .bfloat16, n, k, true, &ins, &outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ext.prewarmFoldDet5(ctx.dev, &ctx.pipelines, c.m, c.route);
        const tgs = ext_rules.sliceThreadgroups(cfg, c.m, n);
        const tg_x: u32 = @intCast(cfg.nsg * 32);
        const spec: ext.FoldDet5Spec = .{
            .x = x,
            .w = w,
            .xs = xs,
            .ws = ws,
            .dn_acc = dn_acc,
            .dn_keys = dn_keys,
            .dn_vals = dn_vals,
            .dn_bloom = dn_bloom,
            .dn_stat = dn_stat,
            .dn_gate = dn_gate,
            .y = y,
            .route = c.route,
        };
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [10]qs.Tensor,
            spec: ext.FoldDet5Spec,
            grid_th: [3]u32,
            tg_th: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try ext.encodeFoldDet5WithPso(a.ctx.dev, enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("det5.y", y)};
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, c.label, Arm{
            .ctx = &ctx,
            .v1 = &v1,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = .{ tgs * tg_x, 1, 1 },
            .tg_th = .{ tg_x, 1, 1 },
        }, Arm.encOld, Arm.encNew, &pbufs, .{});
    }

    // 3. NarrowExt live caller shapes via `ext_rules.narrowConfigFor` (4 rows)
    const narrow_cases = [_]struct { label: []const u8, route: ext_rules.NarrowRoute, m: u32, n: u32, k: u32, is_block: bool }{
        .{ .label = "ink2_narrow_16x2304x2304_16x64_rf", .route = .default, .m = 16, .n = 2304, .k = 2304, .is_block = false },
        .{ .label = "q4_narrow_16x2048x2048_16x32_b256f", .route = .b256f_small_m, .m = 16, .n = 2048, .k = 2048, .is_block = true },
        .{ .label = "ink2_narrow_32x2304x2304_32x64_b256f", .route = .default, .m = 32, .n = 2304, .k = 2304, .is_block = true },
        .{ .label = "ink2_df_narrow_64x6144x2304_64x128_rf", .route = .dflash_batch, .m = 64, .n = 6144, .k = 2304, .is_block = false },
    };
    for (narrow_cases, 0..) |c, i| {
        try arena.reset();
        const sched = ext_rules.narrowConfigFor(c.m, c.n, c.route).?;
        const nb = c.k / 256;
        const xq = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, .int8);
        const wq = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k) }, .int8);
        const xs = if (c.is_block) try arena.allocTensor(&.{ @intCast(c.m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(c.m)}, .float32);
        const ws = if (!c.is_block)
            try arena.allocTensor(&.{@intCast(c.n)}, .float32)
        else if (sched.ws_blk_major)
            try arena.allocTensor(&.{ @intCast(nb), @intCast(c.n) }, .float32)
        else
            try arena.allocTensor(&.{ @intCast(c.n), @intCast(nb) }, .float32);
        const y = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        fillI8(xq, 0x9300 + i);
        fillI8(wq, 0x9310 + i);
        fillPosF32(xs, 0x9320 + i, 0.02);
        fillPosF32(ws, 0x9330 + i, 0.02);
        const ins = [_]qs.Tensor{ xq, wq, xs, ws };
        const outs = [_]qs.Tensor{y};
        var v1 = if (sched.ws_blk_major)
            try compileV1NarrowDecB256F(allocator, &ctx, sched.bn, sched.eff_nsg, &ins, &outs)
        else
            try compileV1NarrowNax(allocator, &ctx, false, c.is_block, sched.bm, sched.bn, sched.eff_nsg, 0, 0, &ins, &outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ext.prewarmNarrowExt(ctx.dev, &ctx.pipelines, c.m, c.n, c.is_block, c.route);
        const tgs: u32 = @intCast(ext_rules.narrowGridTgs(sched, c.m, c.n));
        const tg_x = sched.eff_nsg * 32;
        const spec: ext.NarrowExtSpec = .{ .xq = xq, .wq = wq, .xs = xs, .ws = ws, .y = y, .route = c.route };
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [4]qs.Tensor,
            spec: ext.NarrowExtSpec,
            grid_th: [3]u32,
            tg_th: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, a.tg_th, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try ext.encodeNarrowExtWithPso(enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("next.y", y)};
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, c.label, Arm{
            .ctx = &ctx,
            .v1 = &v1,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = .{ tgs * tg_x, 1, 1 },
            .tg_th = .{ tg_x, 1, 1 },
        }, Arm.encOld, Arm.encNew, &pbufs, .{});
    }

    // 4. NarrowM3 live caller shapes (BM=16 RF + BM=64 B256F, 2 rows)
    const m3_cases = [_]struct { label: []const u8, m: u32, is_block: bool }{
        .{ .label = "ink2_narrow_m3_16x6144x2304_rf", .m = 16, .is_block = false },
        .{ .label = "ink2_narrow_m3_64x6144x2304_b256f", .m = 64, .is_block = true },
    };
    for (m3_cases, 0..) |c, i| {
        try arena.reset();
        const n: u32 = 6144;
        const k: u32 = 2304;
        const nb = k / 256;
        const sched = ext_rules.narrowConfigFor(c.m, n, .default).?;
        const xq0 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(k) }, .int8);
        const xq1 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(k) }, .int8);
        const xq2 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(k) }, .int8);
        const xs0 = if (c.is_block) try arena.allocTensor(&.{ @intCast(c.m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(c.m)}, .float32);
        const xs1 = if (c.is_block) try arena.allocTensor(&.{ @intCast(c.m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(c.m)}, .float32);
        const xs2 = if (c.is_block) try arena.allocTensor(&.{ @intCast(c.m), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(c.m)}, .float32);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const ws = if (c.is_block) try arena.allocTensor(&.{ @intCast(n), @intCast(nb) }, .float32) else try arena.allocTensor(&.{@intCast(n)}, .float32);
        const y = try arena.allocTensor(&.{ @intCast(c.m), @intCast(n) }, .bfloat16);
        fillI8(xq0, 0x9400 + i);
        fillI8(xq1, 0x9410 + i);
        fillI8(xq2, 0x9420 + i);
        fillPosF32(xs0, 0x9430 + i, 0.02);
        fillPosF32(xs1, 0x9440 + i, 0.02);
        fillPosF32(xs2, 0x9450 + i, 0.02);
        fillI8(wq, 0x9460 + i);
        fillPosF32(ws, 0x9470 + i, 0.02);
        const ins = [_]qs.Tensor{ xq0, xs0, xq1, xs1, xq2, xs2, wq, ws };
        const outs = [_]qs.Tensor{y};
        var v1 = try compileV1NarrowNax(allocator, &ctx, true, c.is_block, sched.bm, 64, 4, 2048, 4096, &ins, &outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ext.prewarmNarrowM3(ctx.dev, &ctx.pipelines, c.m, c.is_block);
        const tgs: u32 = @intCast(ext_rules.narrowGridTgs(sched, c.m, n));
        const spec: ext.NarrowM3Spec = .{
            .xq0 = xq0,
            .xs0 = xs0,
            .xq1 = xq1,
            .xs1 = xs1,
            .xq2 = xq2,
            .xs2 = xs2,
            .wq = wq,
            .ws = ws,
            .y = y,
            .n0_split = 2048,
            .n01_split = 4096,
        };
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [8]qs.Tensor,
            spec: ext.NarrowM3Spec,
            grid_th: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, .{ 128, 1, 1 }, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try ext.encodeNarrowM3WithPso(enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("m3.y", y)};
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, c.label, Arm{
            .ctx = &ctx,
            .v1 = &v1,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = .{ tgs * 128, 1, 1 },
        }, Arm.encOld, Arm.encNew, &pbufs, .{});
    }

    // 5. NarrowFused M=4 & M=16 live caller shapes (2 rows)
    for ([_]u32{ 4, 16 }) |m| {
        try arena.reset();
        const n: u32 = 2048;
        const k: u32 = 2048;
        const x = try arena.allocTensor(&.{ @intCast(m), @intCast(k) }, .bfloat16);
        const wq = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
        const ws = try arena.allocTensor(&.{@intCast(n)}, .float32);
        const y = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        fillBf16(x, 0x9500 + m);
        fillI8(wq, 0x9600 + m);
        fillPosF32(ws, 0x9700 + m, 0.02);
        const ins = [_]qs.Tensor{ x, wq, ws };
        const outs = [_]qs.Tensor{y};
        var v1 = try compileV1NarrowFused(allocator, &ctx, if (m <= 8) 8 else 16, &ins, &outs);
        defer v1.deinit(allocator);
        const bundle = if (m <= 8) ext.NARROW_FUSED_M8_BUNDLE else ext.NARROW_FUSED_M16_BUNDLE;
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
        const spec: ext.NarrowFusedSpec = .{ .x = x, .wq = wq, .ws = ws, .y = y };
        const Arm = struct {
            ctx: *qs.Context,
            v1: *const V1Compiled,
            pso_v2: qs.Pipeline,
            ins: [3]qs.Tensor,
            spec: ext.NarrowFusedSpec,
            grid_th: [3]u32,
            fn encOld(a: @This(), enc: *qs.Encoder) anyerror!void {
                const a_outs = [_]qs.Tensor{a.spec.y};
                try qmlx.custom_kernel.dispatchPsoRw(a.ctx.dev, &a.ctx.pipelines, enc, a.v1.pso, a.v1.gen.shape_infos, &a.ins, &a_outs, a.grid_th, .{ 128, 1, 1 }, null);
            }
            fn encNew(a: @This(), enc: *qs.Encoder) anyerror!void {
                _ = try ext.encodeNarrowFusedWithPso(enc, a.pso_v2, a.spec);
            }
        };
        const pbufs = [_]harness.ParityBuffer{harness.parityBuffer("nfused.y", y)};
        var lbl_buf: [64]u8 = undefined;
        const label = try std.fmt.bufPrint(&lbl_buf, "q4_narrow_fused_m{d}_2048x2048", .{m});
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, label, Arm{
            .ctx = &ctx,
            .v1 = &v1,
            .pso_v2 = pso_v2,
            .ins = ins,
            .spec = spec,
            .grid_th = .{ (n / 64) * 128, 1, 1 },
        }, Arm.encOld, Arm.encNew, &pbufs, .{});
    }

    try gate.finish(fold_cases.len + det5_cases.len + narrow_cases.len + m3_cases.len + 2, "f4_ext");
    try harness.doneSpeedGate();
    speed_done = true;
}
