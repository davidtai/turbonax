// SPDX-License-Identifier: Apache-2.0
//! Bit-exact (0-ULP) v1-vs-v2 GPU parity, deliberate-error mutants (swapped slot + dropped last row),
//! and paired A/B/B/A speed gate for Package B (`groups/bmm` and `groups/qmm_nax`):
//!   1. `BmmBf16Core`               vs verbatim `src/batched/bmm.metal`
//!   2. `VqmmNaxM16Core`            vs verbatim `src/linear/vqmm_nax.metal`
//!   3. `QmvNax2NarrowCore`         vs verbatim `src/qmm/qmv_nax2_narrow.metal`
//!   4. `Qmm2bInt8{Quant,Rotq,Gemm}` vs verbatim `src/qmm/qmm_int8*.metal`
//!   5. `LaneQmm{Narrow,Coop,TiledPrefill,Int8Quant,Int8Prefill}` vs verbatim `src/qmm/lane_qmm*.metal`

const std = @import("std");
const qs = @import("quicksilver");
const bmm = @import("turbonax_bmm");
const qmm = @import("turbonax_qmm_nax");
const v1_tune = @import("v1_tune");
const harness = @import("gpu_gate_harness.zig");

const V1_MPP = @embedFile("v1_mpp_metal");
const V1_BMM = @embedFile("v1_bmm_metal");
const V1_VQMM = @embedFile("v1_vqmm_nax_metal");
const V1_QMV2 = @embedFile("v1_qmv_nax2_narrow_metal");
const V1_Q2I8_QUANT = @embedFile("v1_qmm_int8_quant_metal");
const V1_Q2I8_ROTQ = @embedFile("v1_qmm_int8_rotq_metal");
const V1_Q2I8_GEMM = @embedFile("v1_qmm_int8_metal");
const V1_LANE_ROW_SUMS = @embedFile("v1_lane_row_sums_metal");
const V1_LANE_ROW_SUM_G = @embedFile("v1_lane_row_sum_g_metal");
const V1_LANE_NARROW_HEAD = @embedFile("v1_lane_narrow_head_metal");
const V1_LANE_NARROW_BODY = @embedFile("v1_lane_narrow_body_metal");
const V1_LANE_COOP_HEAD = @embedFile("v1_lane_coop_head_metal");
const V1_LANE_COOP_BODY = @embedFile("v1_lane_coop_body_metal");
const V1_LANE_PREFILL = @embedFile("v1_lane_prefill_metal");
const V1_LANE_I8_QUANT = @embedFile("v1_lane_int8_quant_metal");
const V1_LANE_I8_HEAD = @embedFile("v1_lane_int8_head_metal");
const V1_LANE_I8_GEMM = @embedFile("v1_lane_int8_metal");

const V1_STEEL_DEFINES = @embedFile("v1_steel_defines_h");
const V1_STEEL_TYPE_TRAITS = @embedFile("v1_steel_type_traits_h");
const V1_STEEL_INTEGRAL = @embedFile("v1_steel_integral_h");
const V1_STEEL_NAX = @embedFile("v1_steel_nax_h");

fn hasNax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn hasSteel() bool {
    return V1_STEEL_NAX.len > 0;
}

// ── Deterministic host data generators ──────────────────────────────────────

fn fillBf16Rand(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = qs.f32ToBf16(rnd.floatNorm(f32) * scale);
}

fn fillF16Rand(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = @bitCast(@as(f16, @floatCast(rnd.floatNorm(f32) * scale)));
}

fn fillF16Pos(slice: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = @bitCast(@as(f16, @floatCast(lo + (hi - lo) * rnd.float(f32))));
}

fn fillBf16Pos(slice: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = qs.f32ToBf16(lo + (hi - lo) * rnd.float(f32));
}

fn fillU32Rand(slice: []u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = rnd.int(u32);
}

fn fillTernary2b(slice: []u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*wd| {
        var v: u32 = 0;
        for (0..16) |j| v |= @as(u32, rnd.uintLessThan(u32, 3)) << @intCast(2 * j);
        wd.* = v;
    }
}

fn fillF16OutlierRand(slice: []u16, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice, 0..) |*slot, i| {
        const z = rnd.floatNorm(f32);
        const v: f32 = if (i % 97 == 0)
            std.math.clamp(3.0e3 * z, -65000.0, 65000.0)
        else if (i % 13 == 0)
            1.0e-3 * z
        else
            z;
        slot.* = @bitCast(@as(f16, @floatCast(v)));
    }
}

fn fillSigns(slice: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (slice) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
}

fn countDiffU16(a: []const u16, b: []const u16) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

fn countDiffU32(a: []const u32, b: []const u32) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

fn countDiffI8(a: []const i8, b: []const i8) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

fn expectBitEqual(label: []const u8, a: qs.Tensor, b: qs.Tensor) !void {
    try std.testing.expectEqual(a.dtype, b.dtype);
    const n = a.elemCount();
    try std.testing.expectEqual(n, b.elemCount());
    const diffs: usize = switch (a.dtype) {
        .bfloat16, .float16 => countDiffU16(a.hostSlice(u16).?[0..n], b.hostSlice(u16).?[0..n]),
        .float32, .uint32, .int32 => countDiffU32(a.hostSlice(u32).?[0..n], b.hostSlice(u32).?[0..n]),
        .int8 => countDiffI8(a.hostSlice(i8).?[0..n], b.hostSlice(i8).?[0..n]),
        else => unreachable,
    };
    if (diffs != 0) {
        std.debug.print("[pkg-b] FAIL {s}: {d}/{d} elements differ (must be 0 ULP)\n", .{ label, diffs, n });
        return error.ParityMismatch;
    }
}

fn expectAllBundlesCovered(
    comptime family: []const u8,
    bundles: []const qs.KernelBundle,
    seen: []const usize,
    start: usize,
    end: usize,
) !void {
    var missing: usize = 0;
    for (start..end) |idx| {
        if (seen[idx] == 0) {
            std.debug.print("[pkg-b-coverage FAIL {s}] uncovered served bundle [{d}] {s}\n", .{ family, idx, bundles[idx].fn_name_z });
            missing += 1;
        }
    }
    if (missing != 0) return error.UncoveredServedBundle;
}

fn countDiffTensor(a: qs.Tensor, b: qs.Tensor) usize {
    const n = a.elemCount();
    return switch (a.dtype) {
        .bfloat16, .float16 => countDiffU16(a.hostSlice(u16).?[0..n], b.hostSlice(u16).?[0..n]),
        .float32, .uint32, .int32 => countDiffU32(a.hostSlice(u32).?[0..n], b.hostSlice(u32).?[0..n]),
        .int8 => countDiffI8(a.hostSlice(i8).?[0..n], b.hostSlice(i8).?[0..n]),
        else => unreachable,
    };
}

fn fillSentinel(t: qs.Tensor, val_u16: u16) void {
    const n = t.elemCount();
    switch (t.dtype) {
        .bfloat16, .float16 => @memset(t.hostSlice(u16).?[0..n], val_u16),
        .float32, .uint32, .int32 => @memset(t.hostSlice(u32).?[0..n], (@as(u32, val_u16) << 16) | val_u16),
        .int8 => @memset(t.hostSlice(i8).?[0..n], @bitCast(@as(u8, @truncate(val_u16)))),
        else => unreachable,
    }
}

var g_v1_compile_seq: u32 = 0;

/// Compiles a standalone v1 Metal shader string (with MLX-compatible `.mlx_safe` math mode),
/// assigning a unique kernel entry symbol per invocation so `PipelineCache` never collides
/// across different `#define` shape specializations.
fn compileV1(ctx: *qs.Context, base_name: []const u8, src: []const u8) !qs.Pipeline {
    g_v1_compile_seq += 1;
    const unique = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}_{d}", .{ base_name, g_v1_compile_seq }, 0);
    defer std.testing.allocator.free(unique);
    const needle_k = try std.fmt.allocPrint(std.testing.allocator, "kernel void {s}(", .{base_name});
    defer std.testing.allocator.free(needle_k);
    const repl_k = try std.fmt.allocPrint(std.testing.allocator, "kernel void {s}(", .{unique});
    defer std.testing.allocator.free(repl_k);
    const p1 = try std.mem.replaceOwned(u8, std.testing.allocator, src, needle_k, repl_k);
    defer std.testing.allocator.free(p1);
    const needle_h = try std.fmt.allocPrint(std.testing.allocator, "host_name(\"{s}\")", .{base_name});
    defer std.testing.allocator.free(needle_h);
    const repl_h = try std.fmt.allocPrint(std.testing.allocator, "host_name(\"{s}\")", .{unique});
    defer std.testing.allocator.free(repl_h);
    const patched = try std.mem.replaceOwned(u8, std.testing.allocator, p1, needle_h, repl_h);
    defer std.testing.allocator.free(patched);
    const src_z = try std.testing.allocator.allocSentinel(u8, patched.len, 0);
    defer std.testing.allocator.free(src_z);
    @memcpy(src_z, patched);
    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = unique,
        .msl_source = src_z,
        .math_mode = .mlx_safe,
    }) catch |err| {
        std.debug.print("[compileV1 FAIL {s}] {s}\n", .{ unique, ctx.dev.vt.lastError() });
        return err;
    };
}

fn buildSteelHeader(alloc: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, "#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n");
    for ([_][]const u8{ V1_STEEL_DEFINES, V1_STEEL_TYPE_TRAITS, V1_STEEL_INTEGRAL, V1_STEEL_NAX }) |src| {
        var lines = std.mem.splitScalar(u8, src, '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "#include \"mlx/") or std.mem.startsWith(u8, line, "#pragma once")) continue;
            try out.appendSlice(alloc, line);
            try out.append(alloc, '\n');
        }
    }
    try out.appendSlice(alloc, "using namespace metal;\nusing namespace mlx::steel;\n");
    return out.toOwnedSlice(alloc);
}

// ═══════════════════════════════════════════════════════════════════════════
// 1. BMM (`BmmBf16Core` vs verbatim `src/batched/bmm.metal`)
// ═══════════════════════════════════════════════════════════════════════════

const BmmCase = struct {
    name: []const u8,
    b: u32,
    m: u32,
    n: u32,
    k: u32,
    w_layout: bmm.WLayout,
    out_layout: bmm.OutLayout,
    out_dt: qs.DType,
    cfg: bmm.Config,
    broadcast_w: bool = false,
};

fn buildV1BmmSource(alloc: std.mem.Allocator, c: BmmCase, _: u64, _: u32, x_sb: u64, x_sm: u32, x_sk: u32, w_sb: u64, w_s1: u32, w_s2: u32) ![]u8 {
    const out_t: []const u8 = switch (c.out_dt) {
        .bfloat16 => "bfloat",
        .float16 => "half",
        .float32 => "float",
        else => unreachable,
    };
    const mode: u32 = if (c.cfg.schedule == .m1_64x128_sg4) 1 else 0;
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\#define MODE {d}
        \\#define BM {d}
        \\#define BN {d}
        \\#define NSG {d}
        \\#define BK 64
        \\#define SWZ {d}
        \\#define ORDER2D {d}
        \\#define WKN {d}
        \\#define YMBN {d}
        \\using T = {s};
        \\kernel void v1_bmm(
        \\    const device bfloat* x [[buffer(0)]],
        \\    const device bfloat* w [[buffer(1)]],
        \\    device T* y [[buffer(2)]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\    constexpr int B = {d};
        \\    constexpr int N = {d};
        \\    constexpr int K = {d};
        \\    const int x_ndim = 3;
        \\    const int x_shape[3] = {{ B, {d}, K }};
        \\    const int64_t x_strides[3] = {{ {d}ll, {d}ll, {d}ll }};
        \\    const int64_t w_strides[3] = {{ {d}ll, {d}ll, {d}ll }};
        \\{s}
        \\}}
        \\
    , .{
        V1_MPP,
        mode,
        c.cfg.schedule.bm(),
        c.cfg.schedule.bn(),
        c.cfg.schedule.nsg(),
        c.cfg.swz,
        @intFromBool(c.cfg.order_2d),
        @intFromBool(c.w_layout == .kn),
        @intFromBool(c.out_layout == .mbn),
        out_t,
        c.b,
        c.n,
        c.k,
        c.m,
        x_sb,
        x_sm,
        x_sk,
        w_sb,
        w_s1,
        w_s2,
        V1_BMM,
    });
}

fn runBmmCase(ctx: *qs.Context, arena: *qs.Arena, c: BmmCase, seed: u64) !usize {
    const x_sm: u32 = c.k;
    const x_sk: u32 = 1;
    const x_sb: u64 = @as(u64, c.m) * c.k;
    const w_d1: u32 = if (c.w_layout == .nk) c.n else c.k;
    const w_d2: u32 = if (c.w_layout == .nk) c.k else c.n;
    const w_s1: u32 = w_d2;
    const w_s2: u32 = 1;
    const w_sb: u64 = if (c.broadcast_w) 0 else @as(u64, w_d1) * w_d2;
    const y_sb: u64 = if (c.out_layout == .bmn) @as(u64, c.m) * c.n else c.n;
    const y_sr: u32 = if (c.out_layout == .bmn) c.n else c.b * c.n;

    const x = try arena.allocTensor(&.{ @intCast(c.b), @intCast(c.m), @intCast(c.k) }, .bfloat16);
    const w_batches: i32 = if (c.broadcast_w) 1 else @intCast(c.b);
    const w = try arena.allocTensor(&.{ w_batches, @intCast(w_d1), @intCast(w_d2) }, .bfloat16);
    const y_v1 = try arena.allocTensor(&.{ @intCast(c.b), @intCast(c.m), @intCast(c.n) }, c.out_dt);
    const y_v2 = try arena.allocTensor(&.{ @intCast(c.b), @intCast(c.m), @intCast(c.n) }, c.out_dt);
    fillBf16Rand(x.hostSlice(u16).?, seed, 0.5);
    fillBf16Rand(w.hostSlice(u16).?, seed + 1, 0.2);
    fillSentinel(y_v1, 0x5A5A);
    fillSentinel(y_v2, 0xA5A5);

    const src = try buildV1BmmSource(std.testing.allocator, c, y_sb, y_sr, x_sb, x_sm, x_sk, w_sb, w_s1, w_s2);
    defer std.testing.allocator.free(src);
    const pso_v1 = try compileV1(ctx, "v1_bmm", src);
    const tgs_x: u32 = @intCast(bmm.threadgroupsX(c.cfg, c.m, c.n));
    const tg_x: u32 = c.cfg.schedule.nsg() * 32;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
    try enc.setTensor(x, 0);
    try enc.setTensor(w, 1);
    try enc.setTensor(y_v1, 2);
    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ tgs_x, 1, c.b }, .{ tg_x, 1, 1 });
    const res = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x,
        .w_in = w,
        .y_out = y_v2,
        .b_dim = c.b,
        .m_dim = c.m,
        .n_dim = c.n,
        .k_dim = c.k,
        .x_batch_stride = x_sb,
        .x_row_stride = x_sm,
        .x_col_stride = x_sk,
        .w_batch_stride = w_sb,
        .w_stride1 = w_s1,
        .w_stride2 = w_s2,
        .w_layout = c.w_layout,
        .out_layout = c.out_layout,
        .config = c.cfg,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try expectBitEqual(c.name, y_v1, y_v2);
    return res.bundle_index;
}

fn runBmmStridedCase(
    ctx: *qs.Context,
    arena: *qs.Arena,
    c: BmmCase,
    x: qs.Tensor,
    w: qs.Tensor,
    x_sb: u64,
    x_sm: u32,
    x_sk: u32,
    w_sb: u64,
    w_s1: u32,
    w_s2: u32,
) !usize {
    const y_sb: u64 = if (c.out_layout == .bmn) @as(u64, c.m) * c.n else c.n;
    const y_sr: u32 = if (c.out_layout == .bmn) c.n else c.b * c.n;
    const y_v1 = try arena.allocTensor(&.{ @intCast(c.b), @intCast(c.m), @intCast(c.n) }, c.out_dt);
    const y_v2 = try arena.allocTensor(&.{ @intCast(c.b), @intCast(c.m), @intCast(c.n) }, c.out_dt);
    fillSentinel(y_v1, 0x5A5A);
    fillSentinel(y_v2, 0xA5A5);

    const src = try buildV1BmmSource(std.testing.allocator, c, y_sb, y_sr, x_sb, x_sm, x_sk, w_sb, w_s1, w_s2);
    defer std.testing.allocator.free(src);
    const pso_v1 = try compileV1(ctx, "v1_bmm", src);
    const tgs_x: u32 = @intCast(bmm.threadgroupsX(c.cfg, c.m, c.n));
    const tg_x: u32 = c.cfg.schedule.nsg() * 32;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
    try enc.setTensor(x, 0);
    try enc.setTensor(w, 1);
    try enc.setTensor(y_v1, 2);
    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ tgs_x, 1, c.b }, .{ tg_x, 1, 1 });
    const res = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, .{
        .x_in = x,
        .w_in = w,
        .y_out = y_v2,
        .b_dim = c.b,
        .m_dim = c.m,
        .n_dim = c.n,
        .k_dim = c.k,
        .x_batch_stride = x_sb,
        .x_row_stride = x_sm,
        .x_col_stride = x_sk,
        .w_batch_stride = w_sb,
        .w_stride1 = w_s1,
        .w_stride2 = w_s2,
        .w_layout = c.w_layout,
        .out_layout = c.out_layout,
        .config = c.cfg,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try expectBitEqual(c.name, y_v1, y_v2);
    return res.bundle_index;
}

fn scheduleFromV1Tune(cfg: v1_tune.Config) !bmm.Schedule {
    if (cfg.mode == 0 and cfg.bm == 128 and cfg.bn == 128 and cfg.nsg == 16) return .m0_128x128_sg16;
    if (cfg.mode == 0 and cfg.bm == 256 and cfg.bn == 128 and cfg.nsg == 16) return .m0_256x128_sg16;
    if (cfg.mode == 0 and cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 4) return .m0_64x128_sg4;
    if (cfg.mode == 0 and cfg.bm == 128 and cfg.bn == 128 and cfg.nsg == 8) return .m0_128x128_sg8;
    if (cfg.mode == 1 and cfg.bm == 64 and cfg.bn == 128 and cfg.nsg == 4) return .m1_64x128_sg4;
    return error.UnexpectedV1BmmConfig;
}

/// Cross-check v2 `bmm.configForArch` directly against v1 `src/tune.zig` (`bmm_rows` + `machineKey` + `pick`)
/// at every row's `m_min` and `m_min - 1` so the two tables can never drift apart.
fn verifyBmmConfigAgainstV1Tune() !void {
    const arches = [_][]const u8{
        "applegpu_g17g",
        "applegpu_g17c",
        "applegpu_g17s",
        "applegpu_g17d",
        "applegpu_g16s",
        "applegpu_g18g",
        "paravirtual",
        "",
    };
    for (v1_tune.bmm_rows) |row| {
        const n: u32 = if (row.n == 0) 200 else @intCast(row.n);
        const k: u32 = if (row.k == 0) 192 else @intCast(row.k);
        const m_at: u32 = if (row.m_min <= 0) 1 else @intCast(row.m_min);
        const m_probes = [_]u32{ if (m_at > 1) m_at - 1 else 1, m_at };
        for (m_probes) |m| {
            for (arches) |arch| {
                const v1_cfg = v1_tune.pick(&v1_tune.bmm_rows, v1_tune.machineKey(arch), .bf16, @intCast(m), @intCast(n), @intCast(k));
                const v2_cfg = bmm.configForArch(arch, m, n, k);
                try std.testing.expectEqual(try scheduleFromV1Tune(v1_cfg), v2_cfg.schedule);
                try std.testing.expectEqual(@as(u32, @intCast(v1_cfg.swz)), v2_cfg.swz);
                try std.testing.expectEqual(v1_cfg.two, v2_cfg.order_2d);
            }
        }
    }
}

test "gpu-pkg-b-parity: 1. BmmBf16Core 0-ULP vs v1 + mutants" {
    try verifyBmmConfigAgainstV1Tune();
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    var seen: [30]usize = @splat(0);
    // 1a. Complete 5 schedules x {nk, kn} x {bf16, f16, f32} matrix (all 30 served bundles) + swizzle/2D/broadcast
    const all_scheds = [_]bmm.Schedule{ .m0_128x128_sg16, .m0_256x128_sg16, .m0_64x128_sg4, .m0_128x128_sg8, .m1_64x128_sg4 };
    const all_wl = [_]bmm.WLayout{ .nk, .kn };
    const all_dt = [_]qs.DType{ .bfloat16, .float16, .float32 };
    var m_seed: u64 = 900;
    for (all_scheds) |sc| {
        for (all_wl) |wl| {
            for (all_dt) |dt| {
                try arena.reset();
                const idx = try runBmmCase(&ctx, &arena, .{
                    .name = "bmm_matrix",
                    .b = 2,
                    .m = 70,
                    .n = 136,
                    .k = 128,
                    .w_layout = wl,
                    .out_layout = if (wl == .kn) .mbn else .bmn,
                    .out_dt = dt,
                    .cfg = .{ .schedule = sc, .swz = if (sc == .m1_64x128_sg4) 0 else 3, .order_2d = sc == .m0_64x128_sg4 },
                }, m_seed);
                seen[idx] += 1;
                m_seed += 7;
            }
        }
    }
    const cases = [_]BmmCase{
        .{ .name = "bmm_m0_128_sg16_nk_bmn_bf16", .b = 4, .m = 256, .n = 512, .k = 192, .w_layout = .nk, .out_layout = .bmn, .out_dt = .bfloat16, .cfg = .{ .schedule = .m0_128x128_sg16, .swz = 0, .order_2d = false } },
        .{ .name = "bmm_m0_256_sg16_kn_mbn_f16", .b = 4, .m = 300, .n = 256, .k = 512, .w_layout = .kn, .out_layout = .mbn, .out_dt = .float16, .cfg = .{ .schedule = .m0_256x128_sg16, .swz = 0, .order_2d = false } },
        .{ .name = "bmm_m0_64_sg4_kn_bmn_f32_2d", .b = 3, .m = 135, .n = 260, .k = 128, .w_layout = .kn, .out_layout = .bmn, .out_dt = .float32, .cfg = .{ .schedule = .m0_64x128_sg4, .swz = 3, .order_2d = true } },
        .{ .name = "bmm_m0_128_sg8_nk_mbn_bf16_bcast", .b = 5, .m = 17, .n = 37, .k = 64, .w_layout = .nk, .out_layout = .mbn, .out_dt = .bfloat16, .cfg = .{ .schedule = .m0_128x128_sg8, .swz = 3, .order_2d = false }, .broadcast_w = true },
        .{ .name = "bmm_m1_64_sg4_nk_bmn_bf16", .b = 2, .m = 70, .n = 140, .k = 128, .w_layout = .nk, .out_layout = .bmn, .out_dt = .bfloat16, .cfg = .{ .schedule = .m1_64x128_sg4, .swz = 0, .order_2d = false } },
        .{ .name = "bmm_m1_64_sg4_kn_bmn_f32", .b = 2, .m = 64, .n = 128, .k = 192, .w_layout = .kn, .out_layout = .bmn, .out_dt = .float32, .cfg = .{ .schedule = .m1_64x128_sg4, .swz = 0, .order_2d = false } },
    };
    for (cases, 0..) |c, i| {
        try arena.reset();
        seen[try runBmmCase(&ctx, &arena, c, 1000 + i * 17)] += 1;
    }

    // 1b. Exact GLM-5.3 strided and 192-row offset stacked weight views from `src/batched/batched_f64.zig`:
    //   - B = 64 heads; stacked kv_b [64, 448, 512] (head stride 229376, row stride 512)
    //   - attend_wk: strided x [M, 64 * 256] (head stride 256, row stride 16384), w_k .kn, N = 512 & edge N = 200
    //   - w_v: contiguous x [64, M, 512], w_v .nk at 192-row offset in kv_b, N = 256 & edge N = 200, .bmn & .mbn
    //   - M in {1, 300, 512, 4098}, bf16 & f16 outputs, plus Mode 1 k-loop on strided attend_wk.
    const H: u32 = 64;
    const NOPE: u32 = 192;
    const V: u32 = 256;
    const LAT: u32 = 512;
    const QW: u32 = 256;
    const KVR: u32 = NOPE + V; // 448
    const W_HEAD_STRIDE: u64 = @as(u64, KVR) * LAT; // 229376
    const X_ROW_STRIDE: u32 = H * QW; // 16384
    const WV_OFF_ELEMS: usize = @as(usize, NOPE) * LAT; // 98304
    const KVB_ELEMS: usize = @as(usize, H) * KVR * LAT;
    const WV_REM_ELEMS: usize = KVB_ELEMS - WV_OFF_ELEMS;

    const GlmCase = struct {
        name: []const u8,
        m: u32,
        n: u32,
        is_wk: bool,
        out_layout: bmm.OutLayout,
        out_dt: qs.DType,
        force_m1: bool = false,
    };
    const glm_cases = [_]GlmCase{
        .{ .name = "glm53_wk_m1_bf16", .m = 1, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wk_m300_bf16", .m = 300, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wk_m300_f16", .m = 300, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .float16 },
        .{ .name = "glm53_wk_m300_mode1", .m = 300, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16, .force_m1 = true },
        .{ .name = "glm53_wk_m512_bf16", .m = 512, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wk_m4098_bf16", .m = 4098, .n = LAT, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wk200_m300", .m = 300, .n = 200, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wk200_m512", .m = 512, .n = 200, .is_wk = true, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv_m1_bmn", .m = 1, .n = V, .is_wk = false, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv_m300_bmn", .m = 300, .n = V, .is_wk = false, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv_m300_mbn", .m = 300, .n = V, .is_wk = false, .out_layout = .mbn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv_m300_f16", .m = 300, .n = V, .is_wk = false, .out_layout = .mbn, .out_dt = .float16 },
        .{ .name = "glm53_wv_m512_mbn", .m = 512, .n = V, .is_wk = false, .out_layout = .mbn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv_m4098_mbn", .m = 4098, .n = V, .is_wk = false, .out_layout = .mbn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv200_m300", .m = 300, .n = 200, .is_wk = false, .out_layout = .bmn, .out_dt = .bfloat16 },
        .{ .name = "glm53_wv200_m512", .m = 512, .n = 200, .is_wk = false, .out_layout = .mbn, .out_dt = .bfloat16 },
    };
    for (glm_cases, 0..) |gc, gi| {
        try arena.reset();
        const kvb = try arena.allocTensor(&.{ H, KVR, LAT }, .bfloat16);
        fillBf16Rand(kvb.hostSlice(u16).?, 1500 + gi * 3, 0.2);
        if (gc.is_wk) {
            const x_proj = try arena.allocTensor(&.{ @intCast(gc.m), X_ROW_STRIDE }, .bfloat16);
            fillBf16Rand(x_proj.hostSlice(u16).?, 1600 + gi * 3, 0.5);
            const cfg = if (gc.force_m1)
                bmm.Config{ .schedule = .m1_64x128_sg4, .swz = 0, .order_2d = false }
            else
                bmm.configFor(gc.m, gc.n, NOPE);
            seen[try runBmmStridedCase(
                &ctx,
                &arena,
                .{ .name = gc.name, .b = H, .m = gc.m, .n = gc.n, .k = NOPE, .w_layout = .kn, .out_layout = gc.out_layout, .out_dt = gc.out_dt, .cfg = cfg },
                x_proj,
                kvb,
                QW,
                X_ROW_STRIDE,
                1,
                W_HEAD_STRIDE,
                LAT,
                1,
            )] += 1;
        } else {
            const x_lat = try arena.allocTensor(&.{ H, @intCast(gc.m), LAT }, .bfloat16);
            fillBf16Rand(x_lat.hostSlice(u16).?, 1700 + gi * 3, 0.5);
            const wv_sub = try (try kvb.subviewBytes(WV_OFF_ELEMS * 2, WV_REM_ELEMS * 2)).reinterpretDType(&.{@intCast(WV_REM_ELEMS)}, .bfloat16);
            const cfg = bmm.configFor(gc.m, gc.n, LAT);
            seen[try runBmmStridedCase(
                &ctx,
                &arena,
                .{ .name = gc.name, .b = H, .m = gc.m, .n = gc.n, .k = LAT, .w_layout = .nk, .out_layout = gc.out_layout, .out_dt = gc.out_dt, .cfg = cfg },
                x_lat,
                wv_sub,
                @as(u64, gc.m) * LAT,
                LAT,
                1,
                W_HEAD_STRIDE,
                LAT,
                1,
            )] += 1;
        }
    }
    try expectAllBundlesCovered("bmm", bmm.allServedBundles(), &seen, 0, 30);

    // Mutants: swapped x/w slot, dropped last row, and un-offset stacked weight view must all be caught.
    try arena.reset();
    const x = try arena.allocTensor(&.{ 2, 64, 64 }, .bfloat16);
    const w = try arena.allocTensor(&.{ 2, 64, 64 }, .bfloat16);
    const y_ref = try arena.allocTensor(&.{ 2, 64, 64 }, .bfloat16);
    const y_mut = try arena.allocTensor(&.{ 2, 64, 64 }, .bfloat16);
    fillBf16Rand(x.hostSlice(u16).?, 1901, 0.5);
    fillBf16Rand(w.hostSlice(u16).?, 1902, 0.5);
    const base_spec = bmm.BmmSpec{
        .x_in = x,
        .w_in = w,
        .y_out = y_ref,
        .b_dim = 2,
        .m_dim = 64,
        .n_dim = 64,
        .k_dim = 64,
        .x_batch_stride = 4096,
        .x_row_stride = 64,
        .x_col_stride = 1,
        .w_batch_stride = 4096,
        .w_stride1 = 64,
        .w_stride2 = 1,
        .w_layout = .nk,
        .out_layout = .bmn,
    };
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, base_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
    // Mutant A: swapped x_in and w_in
    {
        fillSentinel(y_mut, 0xBEEF);
        var mut_spec = base_spec;
        mut_spec.x_in = w;
        mut_spec.w_in = x;
        mut_spec.y_out = y_mut;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, mut_spec);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(countDiffTensor(y_ref, y_mut) > 100);
    }
    // Mutant B: dropped last row (`m_dim = 63` instead of `64`)
    {
        fillSentinel(y_mut, 0xBEEF);
        var mut_spec = base_spec;
        mut_spec.m_dim = 63;
        mut_spec.y_out = y_mut;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, mut_spec);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(countDiffTensor(y_ref, y_mut) >= 64);
    }
    // Mutant C: un-offset stacked weight view (dropping the 192-row w_v offset) must fail
    {
        try arena.reset();
        const kvb_m = try arena.allocTensor(&.{ 4, KVR, LAT }, .bfloat16);
        const x_m = try arena.allocTensor(&.{ 4, 32, LAT }, .bfloat16);
        const y_off = try arena.allocTensor(&.{ 4, 32, V }, .bfloat16);
        const y_zero = try arena.allocTensor(&.{ 4, 32, V }, .bfloat16);
        fillBf16Rand(kvb_m.hostSlice(u16).?, 1950, 0.2);
        fillBf16Rand(x_m.hostSlice(u16).?, 1951, 0.5);
        const m_rem: usize = 4 * @as(usize, KVR) * LAT - WV_OFF_ELEMS;
        const w_off = try (try kvb_m.subviewBytes(WV_OFF_ELEMS * 2, m_rem * 2)).reinterpretDType(&.{@intCast(m_rem)}, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_m,
            .w_in = w_off,
            .y_out = y_off,
            .b_dim = 4,
            .m_dim = 32,
            .n_dim = V,
            .k_dim = LAT,
            .x_batch_stride = 32 * LAT,
            .x_row_stride = LAT,
            .x_col_stride = 1,
            .w_batch_stride = W_HEAD_STRIDE,
            .w_stride1 = LAT,
            .w_stride2 = 1,
            .w_layout = .nk,
            .out_layout = .bmn,
        });
        _ = try bmm.encodeBmmBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_m,
            .w_in = kvb_m,
            .y_out = y_zero,
            .b_dim = 4,
            .m_dim = 32,
            .n_dim = V,
            .k_dim = LAT,
            .x_batch_stride = 32 * LAT,
            .x_row_stride = LAT,
            .x_col_stride = 1,
            .w_batch_stride = W_HEAD_STRIDE,
            .w_stride1 = LAT,
            .w_stride2 = 1,
            .w_layout = .nk,
            .out_layout = .bmn,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(countDiffTensor(y_off, y_zero) > 1000);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. VQMM NAX (`VqmmNaxM16Core` vs verbatim `src/linear/vqmm_nax.metal`)
// ═══════════════════════════════════════════════════════════════════════════

fn buildV1VqmmSource(alloc: std.mem.Allocator, dt: qs.DType, bits: u32, gs: u32, k: u32) ![]u8 {
    const t_str: []const u8 = if (dt == .float16) "half" else "bfloat";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\template <typename T, int BITS, int GS, int KCONST, int BMT>
        \\[[kernel]] void v1_vqmm_impl(
        \\    const device T* x [[buffer(0)]],
        \\    const device uint32_t* w_q [[buffer(1)]],
        \\    const device T* scales [[buffer(2)]],
        \\    const device T* biases [[buffer(3)]],
        \\    const device int* N_ptr [[buffer(4)]],
        \\    device T* y [[buffer(5)]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\    const int N_size = N_ptr[0];
        \\{s}
        \\}}
        \\template [[host_name("v1_vqmm")]] [[kernel]] void v1_vqmm_impl<{s}, {d}, {d}, {d}, 16>(
        \\    const device {s}* x [[buffer(0)]],
        \\    const device uint32_t* w_q [[buffer(1)]],
        \\    const device {s}* scales [[buffer(2)]],
        \\    const device {s}* biases [[buffer(3)]],
        \\    const device int* N_ptr [[buffer(4)]],
        \\    device {s}* y [[buffer(5)]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]);
        \\
    , .{ V1_MPP, V1_VQMM, t_str, bits, gs, k, t_str, t_str, t_str, t_str });
}

test "gpu-pkg-b-parity: 2. VqmmNaxM16Core 0-ULP vs v1 + mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var seen: [8]usize = @splat(0);
    const Case = struct { n: u32, k: u32, bits: u32, gs: u32, dt: qs.DType };
    const cases = [_]Case{
        .{ .n = 512, .k = 1024, .bits = 4, .gs = 64, .dt = .bfloat16 },
        .{ .n = 512, .k = 2048, .bits = 8, .gs = 32, .dt = .bfloat16 },
        .{ .n = 544, .k = 1024, .bits = 6, .gs = 64, .dt = .bfloat16 },
        .{ .n = 512, .k = 1024, .bits = 5, .gs = 32, .dt = .bfloat16 },
        .{ .n = 512, .k = 1024, .bits = 4, .gs = 128, .dt = .bfloat16 },
        .{ .n = 512, .k = 1024, .bits = 4, .gs = 64, .dt = .float16 },
        .{ .n = 512, .k = 1024, .bits = 5, .gs = 32, .dt = .float16 },
        .{ .n = 544, .k = 1024, .bits = 6, .gs = 32, .dt = .float16 },
        .{ .n = 512, .k = 1024, .bits = 8, .gs = 128, .dt = .float16 },
        // Model-scale K=4096 and K=5120 shapes from inventory
        .{ .n = 512, .k = 4096, .bits = 4, .gs = 64, .dt = .bfloat16 },
        .{ .n = 1024, .k = 5120, .bits = 4, .gs = 64, .dt = .float16 },
        .{ .n = 512, .k = 4096, .bits = 8, .gs = 64, .dt = .bfloat16 },
    };
    for (cases, 0..) |c, ci| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ 16, @intCast(c.k) }, c.dt);
        const w = try arena.allocTensor(&.{ @intCast(c.n), @intCast((c.k * c.bits) / 32) }, .uint32);
        const sc = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / c.gs) }, c.dt);
        const bi = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / c.gs) }, c.dt);
        const n_buf = try arena.allocTensor(&.{1}, .int32);
        const y_v1 = try arena.allocTensor(&.{ 16, @intCast(c.n) }, c.dt);
        const y_v2 = try arena.allocTensor(&.{ 16, @intCast(c.n) }, c.dt);
        n_buf.hostSlice(i32).?[0] = @intCast(c.n);
        if (c.dt == .float16) {
            fillF16Rand(x.hostSlice(u16).?, 2000 + ci * 11, 0.5);
            fillF16Pos(sc.hostSlice(u16).?, 2001 + ci * 11, 0.005, 0.03);
            fillF16Rand(bi.hostSlice(u16).?, 2002 + ci * 11, 0.05);
        } else {
            fillBf16Rand(x.hostSlice(u16).?, 2000 + ci * 11, 0.5);
            fillBf16Pos(sc.hostSlice(u16).?, 2001 + ci * 11, 0.005, 0.03);
            fillBf16Rand(bi.hostSlice(u16).?, 2002 + ci * 11, 0.05);
        }
        fillU32Rand(w.hostSlice(u32).?, 2003 + ci * 11);
        fillSentinel(y_v1, 0x5A5A);
        fillSentinel(y_v2, 0xA5A5);

        const src = try buildV1VqmmSource(std.testing.allocator, c.dt, c.bits, c.gs, c.k);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_vqmm", src);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
        try enc.setTensor(x, 0);
        try enc.setTensor(w, 1);
        try enc.setTensor(sc, 2);
        try enc.setTensor(bi, 3);
        try enc.setTensor(n_buf, 4);
        try enc.setTensor(y_v1, 5);
        try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 1, c.n / 32, 1 }, .{ 256, 1, 1 });
        const res_vq = try qmm.vqmm_nax.encodeVqmmNaxM16(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x,
            .w_q = w,
            .scales = sc,
            .biases = bi,
            .y_out = y_v2,
            .bits = c.bits,
            .group_size = c.gs,
        });
        seen[res_vq.bundle_index] += 1;
        enc.end();
        _ = try cb.commitAndWait();
        try expectBitEqual("vqmm_nax", y_v1, y_v2);

        // Mutants on first case: swapped scales/biases + zeroed last row of x
        if (ci == 0) {
            const y_mut = try arena.allocTensor(&.{ 16, @intCast(c.n) }, c.dt);
            fillSentinel(y_mut, 0xBEEF);
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try qmm.vqmm_nax.encodeVqmmNaxM16(ctx.dev, &ctx.pipelines, &enc_m, .{
                .x_in = x,
                .w_q = w,
                .scales = bi,
                .biases = sc,
                .y_out = y_mut,
                .bits = c.bits,
                .group_size = c.gs,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try std.testing.expect(countDiffTensor(y_v1, y_mut) > 100);

            // Drop last row of x (zero row 15)
            @memset(x.hostSlice(u16).?[15 * c.k .. 16 * c.k], 0);
            fillSentinel(y_mut, 0xBEEF);
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try qmm.vqmm_nax.encodeVqmmNaxM16(ctx.dev, &ctx.pipelines, &enc_r, .{
                .x_in = x,
                .w_q = w,
                .scales = sc,
                .biases = bi,
                .y_out = y_mut,
                .bits = c.bits,
                .group_size = c.gs,
            });
            enc_r.end();
            _ = try cb_r.commitAndWait();
            try std.testing.expect(countDiffTensor(y_v1, y_mut) >= c.n / 2);
        }
    }
    try expectAllBundlesCovered("vqmm_nax", qmm.vqmm_nax.allServedBundles(), &seen, 0, 8);
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. QMV NAX2 (`QmvNax2NarrowCore` vs verbatim `src/qmm/qmv_nax2_narrow.metal`)
// ═══════════════════════════════════════════════════════════════════════════

fn buildV1Qmv2Source(alloc: std.mem.Allocator, dt: qs.DType, hdq: bool) ![]u8 {
    const t_str: []const u8 = if (dt == .float16) "half" else "bfloat";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\using T = {s};
        \\constant constexpr int HDQ = {d};
        \\kernel void v1_qmv2(
        \\    const device T* x [[buffer(0)]],
        \\    const device uint32_t* w [[buffer(1)]],
        \\    const device T* scales [[buffer(2)]],
        \\    const device T* biases [[buffer(3)]],
        \\    device T* y [[buffer(4)]],
        \\    constant int* dims [[buffer(5)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\    const int x_ndim = 2;
        \\    const int x_shape[2] = {{dims[0], dims[2]}};
        \\    const int w_shape[2] = {{dims[1], dims[2] / 16}};
        \\{s}
        \\}}
        \\
    , .{ V1_MPP, t_str, @intFromBool(hdq), V1_QMV2 });
}

test "gpu-pkg-b-parity: 3. QmvNax2NarrowCore 0-ULP vs v1 + mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const pso_f16_hdq = blk: {
        const s = try buildV1Qmv2Source(std.testing.allocator, .float16, true);
        defer std.testing.allocator.free(s);
        break :blk try compileV1(&ctx, "v1_qmv2", s);
    };
    const pso_f16_f32 = blk: {
        const s = try buildV1Qmv2Source(std.testing.allocator, .float16, false);
        defer std.testing.allocator.free(s);
        break :blk try compileV1(&ctx, "v1_qmv2", s);
    };
    const pso_bf16 = blk: {
        const s = try buildV1Qmv2Source(std.testing.allocator, .bfloat16, false);
        defer std.testing.allocator.free(s);
        break :blk try compileV1(&ctx, "v1_qmv2", s);
    };

    var seen: [3]usize = @splat(0);
    const Case = struct { m: u32, n: u32, k: u32, dt: qs.DType, hdq: bool, outliers: bool };
    const cases = [_]Case{
        // All v1 `src/qmm/qmv_nax2.zig` widths {6,9,12,16} & {17,24,32,40,64} at (1024, 1536) with 3e3/1e-3 outliers
        .{ .m = 6, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 9, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 12, .n = 1024, .k = 1536, .dt = .float16, .hdq = false, .outliers = true },
        .{ .m = 16, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 17, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 24, .n = 1024, .k = 1536, .dt = .float16, .hdq = false, .outliers = true },
        .{ .m = 32, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 40, .n = 1024, .k = 1536, .dt = .float16, .hdq = false, .outliers = true },
        .{ .m = 64, .n = 1024, .k = 1536, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 40, .n = 544, .k = 1024, .dt = .bfloat16, .hdq = false, .outliers = false },
        // Real Bonsai-27B model shapes in parity
        .{ .m = 12, .n = 6144, .k = 5120, .dt = .float16, .hdq = true, .outliers = true },
        .{ .m = 9, .n = 17408, .k = 5120, .dt = .float16, .hdq = false, .outliers = true },
        .{ .m = 16, .n = 5120, .k = 17408, .dt = .bfloat16, .hdq = false, .outliers = false },
    };
    for (cases, 0..) |c, ci| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, c.dt);
        const w = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / 16) }, .uint32);
        const sc = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / 128) }, c.dt);
        const bi = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / 128) }, c.dt);
        const y_v1 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, c.dt);
        const y_v2 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, c.dt);
        if (c.dt == .float16) {
            if (c.outliers) fillF16OutlierRand(x.hostSlice(u16).?, 3000 + ci * 13) else fillF16Rand(x.hostSlice(u16).?, 3000 + ci * 13, 0.5);
            fillF16Pos(sc.hostSlice(u16).?, 3001 + ci * 13, 0.005, 0.03);
            fillF16Rand(bi.hostSlice(u16).?, 3002 + ci * 13, 0.05);
        } else {
            fillBf16Rand(x.hostSlice(u16).?, 3000 + ci * 13, 0.5);
            fillBf16Pos(sc.hostSlice(u16).?, 3001 + ci * 13, 0.005, 0.03);
            fillBf16Rand(bi.hostSlice(u16).?, 3002 + ci * 13, 0.05);
        }
        fillTernary2b(w.hostSlice(u32).?, 3003 + ci * 13);
        fillSentinel(y_v1, 0x5A5A);
        fillSentinel(y_v2, 0xA5A5);

        const dims = [3]i32{ @intCast(c.m), @intCast(c.n), @intCast(c.k) };
        const pso_v1 = if (c.dt == .bfloat16) pso_bf16 else if (c.hdq) pso_f16_hdq else pso_f16_f32;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
        try enc.setTensor(x, 0);
        try enc.setTensor(w, 1);
        try enc.setTensor(sc, 2);
        try enc.setTensor(bi, 3);
        try enc.setTensor(y_v1, 4);
        try enc.setBytes(@ptrCast(&dims), @sizeOf(@TypeOf(dims)), 5);
        try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 1, (c.n + 63) / 64, (c.m + 15) / 16 }, .{ 128, 1, 1 });
        const res_qmv = try qmm.qmv_nax2.encodeQmvNax2Narrow(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x,
            .w_q = w,
            .scales = sc,
            .biases = bi,
            .y_out = y_v2,
            .half_dq = c.hdq,
        });
        seen[res_qmv.bundle_index] += 1;
        enc.end();
        _ = try cb.commitAndWait();
        try expectBitEqual("qmv_nax2", y_v1, y_v2);

        // Verify HDQ=1 == HDQ=0 bit-identical on f16 case 0 + mutants (swapped slot & dropped last row)
        if (ci == 0) {
            const y_alt = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, c.dt);
            var cb_a = try ctx.beginCommandBuffer(true);
            var enc_a = try cb_a.beginCompute();
            _ = try qmm.qmv_nax2.encodeQmvNax2Narrow(ctx.dev, &ctx.pipelines, &enc_a, .{
                .x_in = x,
                .w_q = w,
                .scales = sc,
                .biases = bi,
                .y_out = y_alt,
                .half_dq = false,
            });
            enc_a.end();
            _ = try cb_a.commitAndWait();
            try expectBitEqual("qmv_nax2_hdq_vs_f32", y_v2, y_alt);

            // Mutant A: swap scales & biases
            fillSentinel(y_alt, 0xBEEF);
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try qmm.qmv_nax2.encodeQmvNax2Narrow(ctx.dev, &ctx.pipelines, &enc_m, .{
                .x_in = x,
                .w_q = w,
                .scales = bi,
                .biases = sc,
                .y_out = y_alt,
                .half_dq = true,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try std.testing.expect(countDiffTensor(y_v1, y_alt) > 100);

            // Mutant B: drop last row
            fillSentinel(y_alt, 0xBEEF);
            var x_drop = x;
            x_drop.shape[0] = @intCast(c.m - 1);
            var y_drop = y_alt;
            y_drop.shape[0] = @intCast(c.m - 1);
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try qmm.qmv_nax2.encodeQmvNax2Narrow(ctx.dev, &ctx.pipelines, &enc_r, .{
                .x_in = x_drop,
                .w_q = w,
                .scales = sc,
                .biases = bi,
                .y_out = y_drop,
                .half_dq = true,
            });
            enc_r.end();
            _ = try cb_r.commitAndWait();
            try std.testing.expect(countDiffTensor(y_v1, y_alt) >= c.n);
        }
    }
    try expectAllBundlesCovered("qmv_nax2", qmm.qmv_nax2.allServedBundles(), &seen, 0, 3);
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. QMM 2b INT8 (`Quant`, `Rotq`, `Gemm` vs verbatim `src/qmm/qmm_int8*.metal`)
// ═══════════════════════════════════════════════════════════════════════════

fn buildV1Q2i8QuantSource(alloc: std.mem.Allocator, dt: qs.DType) ![]u8 {
    const t_str: []const u8 = if (dt == .float16) "half" else "bfloat";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\using T = {s};
        \\kernel void v1_q2i8_quant(
        \\    const device T* x [[buffer(0)]],
        \\    device int8_t* xq [[buffer(1)]],
        \\    device float* ascale [[buffer(2)]],
        \\    device float* rsum [[buffer(3)]],
        \\    constant int* x_shape [[buffer(4)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\{s}
        \\}}
        \\
    , .{ t_str, V1_Q2I8_QUANT });
}

fn buildV1Q2i8RotqSource(alloc: std.mem.Allocator, dt: qs.DType) ![]u8 {
    const t_str: []const u8 = if (dt == .float16) "half" else "bfloat";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\using T = {s};
        \\kernel void v1_q2i8_rotq(
        \\    const device T* x [[buffer(0)]],
        \\    const device float* signs [[buffer(1)]],
        \\    device int8_t* xq [[buffer(2)]],
        \\    device float* ascale [[buffer(3)]],
        \\    device float* rsum [[buffer(4)]],
        \\    constant int* x_shape [[buffer(5)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\{s}
        \\}}
        \\
    , .{ t_str, V1_Q2I8_ROTQ });
}

fn buildV1Q2i8GemmSource(alloc: std.mem.Allocator, out_dt: qs.DType, st_dt: qs.DType, m_pad: u32, neg: bool, full: bool) ![]u8 {
    const t_str: []const u8 = if (out_dt == .float16) "half" else "bfloat";
    const st_str: []const u8 = if (st_dt == .float16) "half" else "bfloat";
    // Metal 4.0 requires explicit `T(...)` narrowing in `vec<bfloat, 4>` constructors; keep `.float16` verbatim.
    const body = if (out_dt == .bfloat16)
        try std.mem.replaceOwned(
            u8,
            alloc,
            V1_Q2I8_GEMM,
            "vec<T, 4>(acc[i], acc[i + 1], acc[i + 2], acc[i + 3])",
            "vec<T, 4>(T(acc[i]), T(acc[i + 1]), T(acc[i + 2]), T(acc[i + 3]))",
        )
    else
        try alloc.dupe(u8, V1_Q2I8_GEMM);
    defer alloc.free(body);
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\template <typename T, int MPAD, bool NEG, typename ST, bool FULL>
        \\[[kernel]] void v1_q2i8_gemm_impl(
        \\    const device int8_t* xq [[buffer(0)]],
        \\    const device uint32_t* w [[buffer(1)]],
        \\    const device ST* scales [[buffer(2)]],
        \\    const device ST* biases [[buffer(3)]],
        \\    const device float* ascale [[buffer(4)]],
        \\    const device float* rsum [[buffer(5)]],
        \\    device T* y [[buffer(6)]],
        \\    constant int* dims [[buffer(7)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\    const int xq_ndim = 2;
        \\    const int xq_shape[2] = {{dims[0], dims[2]}};
        \\    const int w_shape[2] = {{dims[1], dims[2] / 16}};
        \\{s}
        \\}}
        \\template [[host_name("v1_q2i8_gemm")]] [[kernel]] void v1_q2i8_gemm_impl<{s}, {d}, {s}, {s}, {s}>(
        \\    const device int8_t* xq [[buffer(0)]],
        \\    const device uint32_t* w [[buffer(1)]],
        \\    const device {s}* scales [[buffer(2)]],
        \\    const device {s}* biases [[buffer(3)]],
        \\    const device float* ascale [[buffer(4)]],
        \\    const device float* rsum [[buffer(5)]],
        \\    device {s}* y [[buffer(6)]],
        \\    constant int* dims [[buffer(7)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]);
        \\
    , .{ V1_MPP, body, t_str, m_pad, if (neg) "true" else "false", st_str, if (full) "true" else "false", st_str, st_str, t_str });
}

test "gpu-pkg-b-parity: 4. Qmm2bInt8 Quant/Rotq/Gemm 0-ULP vs v1 + mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();
    var seen: [12]usize = @splat(0);

    // 4a. Quant + Rotq (f16 & bf16, padded rows M=100 -> m_pad=128) + swapped-slot & dropped-row mutants
    for ([_]qs.DType{ .float16, .bfloat16 }, 0..) |dt, di| {
        try arena.reset();
        const m_live: u32 = 100;
        const m_pad: u32 = 128;
        const k: u32 = 2048;
        const kg: u32 = k / 128;
        const x = try arena.allocTensor(&.{ m_live, k }, dt);
        const signs = try arena.allocTensor(&.{k}, .float32);
        const xq1 = try arena.allocTensor(&.{ m_pad, k }, .int8);
        const as1 = try arena.allocTensor(&.{ m_pad, kg }, .float32);
        const rs1 = try arena.allocTensor(&.{ m_pad, kg }, .float32);
        const xq2 = try arena.allocTensor(&.{ m_pad, k }, .int8);
        const as2 = try arena.allocTensor(&.{ m_pad, kg }, .float32);
        const rs2 = try arena.allocTensor(&.{ m_pad, kg }, .float32);
        if (dt == .float16) fillF16Rand(x.hostSlice(u16).?, 4000 + di, 0.8) else fillBf16Rand(x.hostSlice(u16).?, 4000 + di, 0.8);
        fillSigns(signs.hostSlice(f32).?, 4010 + di);
        const x_shape = [2]i32{ m_live, k };

        // Quant + mutants
        {
            const s = try buildV1Q2i8QuantSource(std.testing.allocator, dt);
            defer std.testing.allocator.free(s);
            const pso_v1 = try compileV1(&ctx, "v1_q2i8_quant", s);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
            try enc.setTensor(x, 0);
            try enc.setTensor(xq1, 1);
            try enc.setTensor(as1, 2);
            try enc.setTensor(rs1, 3);
            try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 4);
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ kg, m_pad, 1 }, .{ 32, 1, 1 });
            const res_q = try qmm.qmm_int8.encodeQmm2bInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .xq_out = xq2,
                .ascale_out = as2,
                .rsum_out = rs2,
            });
            seen[res_q.bundle_index] += 1;
            enc.end();
            _ = try cb.commitAndWait();
            try expectBitEqual("q2i8_quant_xq", xq1, xq2);
            try expectBitEqual("q2i8_quant_as", as1, as2);
            try expectBitEqual("q2i8_quant_rs", rs1, rs2);

            if (di == 0) {
                // Mutant A (Quant): swapped ascale_out / rsum_out
                const as_m = try arena.allocTensor(&.{ m_pad, kg }, .float32);
                const rs_m = try arena.allocTensor(&.{ m_pad, kg }, .float32);
                const xq_m = try arena.allocTensor(&.{ m_pad, k }, .int8);
                fillSentinel(as_m, 0xBEEF);
                fillSentinel(rs_m, 0xBEEF);
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try qmm.qmm_int8.encodeQmm2bInt8Quant(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .x_in = x,
                    .xq_out = xq_m,
                    .ascale_out = rs_m,
                    .rsum_out = as_m,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(countDiffTensor(as1, as_m) > 100);
                try std.testing.expect(countDiffTensor(rs1, rs_m) > 100);

                // Mutant B (Quant): dropped last live row (`m_live - 1`)
                var x_drop = x;
                x_drop.shape[0] = @intCast(m_live - 1);
                var cb_r = try ctx.beginCommandBuffer(true);
                var enc_r = try cb_r.beginCompute();
                _ = try qmm.qmm_int8.encodeQmm2bInt8Quant(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .x_in = x_drop,
                    .xq_out = xq_m,
                    .ascale_out = as_m,
                    .rsum_out = rs_m,
                });
                enc_r.end();
                _ = try cb_r.commitAndWait();
                try std.testing.expect(countDiffTensor(xq1, xq_m) >= k / 2);
                try std.testing.expect(countDiffTensor(as1, as_m) >= kg);
            }
        }

        // Rotq + mutants
        {
            fillSentinel(xq1, 0x5A5A);
            fillSentinel(xq2, 0xA5A5);
            const s = try buildV1Q2i8RotqSource(std.testing.allocator, dt);
            defer std.testing.allocator.free(s);
            const pso_v1 = try compileV1(&ctx, "v1_q2i8_rotq", s);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
            try enc.setTensor(x, 0);
            try enc.setTensor(signs, 1);
            try enc.setTensor(xq1, 2);
            try enc.setTensor(as1, 3);
            try enc.setTensor(rs1, 4);
            try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 5);
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ k / 1024, m_pad, 1 }, .{ 128, 1, 1 });
            const res_rq = try qmm.qmm_int8.encodeQmm2bInt8Rotq(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .signs = signs,
                .xq_out = xq2,
                .ascale_out = as2,
                .rsum_out = rs2,
            });
            seen[res_rq.bundle_index] += 1;
            enc.end();
            _ = try cb.commitAndWait();
            try expectBitEqual("q2i8_rotq_xq", xq1, xq2);
            try expectBitEqual("q2i8_rotq_as", as1, as2);
            try expectBitEqual("q2i8_rotq_rs", rs1, rs2);

            if (di == 0) {
                // Mutant A (Rotq): swapped ascale_out / rsum_out
                const as_m = try arena.allocTensor(&.{ m_pad, kg }, .float32);
                const rs_m = try arena.allocTensor(&.{ m_pad, kg }, .float32);
                const xq_m = try arena.allocTensor(&.{ m_pad, k }, .int8);
                fillSentinel(as_m, 0xBEEF);
                fillSentinel(rs_m, 0xBEEF);
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try qmm.qmm_int8.encodeQmm2bInt8Rotq(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .x_in = x,
                    .signs = signs,
                    .xq_out = xq_m,
                    .ascale_out = rs_m,
                    .rsum_out = as_m,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(countDiffTensor(as1, as_m) > 100);
                try std.testing.expect(countDiffTensor(rs1, rs_m) > 100);

                // Mutant B (Rotq): dropped last live row (`m_live - 1`)
                var x_drop = x;
                x_drop.shape[0] = @intCast(m_live - 1);
                var cb_r = try ctx.beginCommandBuffer(true);
                var enc_r = try cb_r.beginCompute();
                _ = try qmm.qmm_int8.encodeQmm2bInt8Rotq(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .x_in = x_drop,
                    .signs = signs,
                    .xq_out = xq_m,
                    .ascale_out = as_m,
                    .rsum_out = rs_m,
                });
                enc_r.end();
                _ = try cb_r.commitAndWait();
                try std.testing.expect(countDiffTensor(xq1, xq_m) >= k / 2);
                try std.testing.expect(countDiffTensor(as1, as_m) >= kg);
            }
        }
    }

    // 4b. Gemm across FULL=true/false, ALL 8 (st_dt x neg x out_dt) served bundles, v1 edge & cache shapes, + Bonsai-27B model shapes
    const GCase = struct { m_live: u32, m_pad: u32, n: u32, k: u32, out_dt: qs.DType, st_dt: qs.DType, neg: bool };
    const gcases = [_]GCase{
        .{ .m_live = 128, .m_pad = 128, .n = 512, .k = 1536, .out_dt = .float16, .st_dt = .float16, .neg = true }, // bundle 5
        .{ .m_live = 96, .m_pad = 96, .n = 48, .k = 1024, .out_dt = .float16, .st_dt = .float16, .neg = false }, // bundle 4
        .{ .m_live = 100, .m_pad = 128, .n = 256, .k = 1024, .out_dt = .bfloat16, .st_dt = .bfloat16, .neg = true }, // bundle 11
        .{ .m_live = 64, .m_pad = 64, .n = 200, .k = 1024, .out_dt = .bfloat16, .st_dt = .float16, .neg = false }, // bundle 6
        // Remaining 4 (st_dt x neg x out_dt) served bundles + v1 quantize-once (128,128,256), fresh-cache (64,256,512), M=512, K=17408
        .{ .m_live = 128, .m_pad = 128, .n = 128, .k = 256, .out_dt = .bfloat16, .st_dt = .float16, .neg = true }, // bundle 7
        .{ .m_live = 64, .m_pad = 64, .n = 256, .k = 512, .out_dt = .float16, .st_dt = .bfloat16, .neg = false }, // bundle 8
        .{ .m_live = 512, .m_pad = 512, .n = 512, .k = 1024, .out_dt = .float16, .st_dt = .bfloat16, .neg = true }, // bundle 9
        .{ .m_live = 64, .m_pad = 64, .n = 5120, .k = 17408, .out_dt = .bfloat16, .st_dt = .bfloat16, .neg = false }, // bundle 10
        // Real Bonsai-27B model shapes from inventory (N in {6144, 17408, 34816}, K = 5120)
        .{ .m_live = 128, .m_pad = 128, .n = 6144, .k = 5120, .out_dt = .float16, .st_dt = .float16, .neg = true },
        .{ .m_live = 96, .m_pad = 96, .n = 17408, .k = 5120, .out_dt = .float16, .st_dt = .float16, .neg = true },
        .{ .m_live = 64, .m_pad = 64, .n = 34816, .k = 5120, .out_dt = .float16, .st_dt = .float16, .neg = true },
    };
    for (gcases, 0..) |c, ci| {
        try arena.reset();
        const kg = c.k / 128;
        const x = try arena.allocTensor(&.{ @intCast(c.m_live), @intCast(c.k) }, c.out_dt);
        const xq = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(c.k) }, .int8);
        const as = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(kg) }, .float32);
        const rs = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(kg) }, .float32);
        const w = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k / 16) }, .uint32);
        const sc_t = try arena.allocTensor(&.{ @intCast(kg), @intCast(c.n) }, c.st_dt);
        const bi_t = try arena.allocTensor(&.{ @intCast(kg), @intCast(c.n) }, c.st_dt);
        const y1 = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(c.n) }, c.out_dt);
        const y2 = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(c.n) }, c.out_dt);
        if (c.out_dt == .float16) fillF16Rand(x.hostSlice(u16).?, 4100 + ci * 7, 1.0) else fillBf16Rand(x.hostSlice(u16).?, 4100 + ci * 7, 1.0);
        fillTernary2b(w.hostSlice(u32).?, 4101 + ci * 7);
        if (c.st_dt == .float16) {
            fillF16Pos(sc_t.hostSlice(u16).?, 4102 + ci * 7, 0.005, 0.025);
            fillF16Rand(bi_t.hostSlice(u16).?, 4103 + ci * 7, 0.05);
        } else {
            fillBf16Pos(sc_t.hostSlice(u16).?, 4102 + ci * 7, 0.005, 0.025);
            fillBf16Rand(bi_t.hostSlice(u16).?, 4103 + ci * 7, 0.05);
        }
        fillSentinel(y1, 0x5A5A);
        fillSentinel(y2, 0xA5A5);

        const s = try buildV1Q2i8GemmSource(std.testing.allocator, c.out_dt, c.st_dt, c.m_pad, c.neg, (c.n % 128) == 0);
        defer std.testing.allocator.free(s);
        const pso_v1 = try compileV1(&ctx, "v1_q2i8_gemm", s);
        const dims = [3]i32{ @intCast(c.m_pad), @intCast(c.n), @intCast(c.k) };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qmm.qmm_int8.encodeQmm2bInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x,
            .xq_out = xq,
            .ascale_out = as,
            .rsum_out = rs,
        });
        enc.memoryBarrierBuffers();
        try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
        try enc.setTensor(xq, 0);
        try enc.setTensor(w, 1);
        try enc.setTensor(sc_t, 2);
        try enc.setTensor(bi_t, 3);
        try enc.setTensor(as, 4);
        try enc.setTensor(rs, 5);
        try enc.setTensor(y1, 6);
        try enc.setBytes(@ptrCast(&dims), @sizeOf(@TypeOf(dims)), 7);
        try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ (c.n + 127) / 128, c.m_pad / 32, 1 }, .{ 128, 1, 1 });
        const res_g = try qmm.qmm_int8.encodeQmm2bInt8Gemm(ctx.dev, &ctx.pipelines, &enc, .{
            .xq_in = xq,
            .w_q = w,
            .scales_t = sc_t,
            .biases_t = bi_t,
            .ascale_in = as,
            .rsum_in = rs,
            .y_out = y2,
            .bneg = c.neg,
        });
        seen[res_g.bundle_index] += 1;
        enc.end();
        _ = try cb.commitAndWait();
        try expectBitEqual("q2i8_gemm", y1, y2);

        // Mutants on case 0: swapped ascale/rsum slot + dropped last row of x
        if (ci == 0) {
            const y_mut = try arena.allocTensor(&.{ @intCast(c.m_pad), @intCast(c.n) }, c.out_dt);
            fillSentinel(y_mut, 0xBEEF);
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try qmm.qmm_int8.encodeQmm2bInt8Gemm(ctx.dev, &ctx.pipelines, &enc_m, .{
                .xq_in = xq,
                .w_q = w,
                .scales_t = sc_t,
                .biases_t = bi_t,
                .ascale_in = rs,
                .rsum_in = as,
                .y_out = y_mut,
                .bneg = c.neg,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) > 100);

            // Drop last live row during quant -> last row becomes 0
            var x_drop = x;
            x_drop.shape[0] = @intCast(c.m_live - 1);
            fillSentinel(y_mut, 0xBEEF);
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try qmm.qmm_int8.encodeQmm2bInt8Quant(ctx.dev, &ctx.pipelines, &enc_r, .{
                .x_in = x_drop,
                .xq_out = xq,
                .ascale_out = as,
                .rsum_out = rs,
            });
            enc_r.memoryBarrierBuffers();
            _ = try qmm.qmm_int8.encodeQmm2bInt8Gemm(ctx.dev, &ctx.pipelines, &enc_r, .{
                .xq_in = xq,
                .w_q = w,
                .scales_t = sc_t,
                .biases_t = bi_t,
                .ascale_in = as,
                .rsum_in = rs,
                .y_out = y_mut,
                .bneg = c.neg,
            });
            enc_r.end();
            _ = try cb_r.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) >= c.n / 2);
        }
    }
    try expectAllBundlesCovered("qmm_int8", qmm.qmm_int8.allServedBundles(), &seen, 0, 12);
}

// ═══════════════════════════════════════════════════════════════════════════
// 5. Lane QMM (`Narrow`, `Coop`, `TiledPrefill`, `Int8Quant`, `Int8Prefill`)
// ═══════════════════════════════════════════════════════════════════════════

fn buildV1LaneNarrowSource(alloc: std.mem.Allocator, bits: u32, tiled: bool, tmr: u32, k: u32, n: u32, gs: u32, sk: u32, ntot: u32, r0: u32) ![]u8 {
    const sig_bufs = if (tiled)
        "const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]], const device bfloat* ST [[buffer(2)]], const device bfloat* BT [[buffer(3)]], const device int* mdims [[buffer(4)]], device bfloat* Y [[buffer(5)]],"
    else
        "const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]], const device bfloat* SBt [[buffer(2)]], const device int* mdims [[buffer(3)]], device bfloat* Y [[buffer(4)]],";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\#define BITS {d}
        \\#define TILED {d}
        \\kernel void v1_lane_narrow(
        \\    {s}
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\  constexpr int TMR = {d};
        \\  constexpr int K = {d};
        \\  constexpr int N = {d};
        \\  constexpr int GS = {d};
        \\  constexpr int SK = {d};
        \\  constexpr int NTOT = {d};
        \\  constexpr int R0 = {d};
        \\{s}
        \\{s}
        \\  for (int g = g_begin; g < g_end; g++) {{
        \\{s}
        \\{s}
        \\}}
        \\
    , .{ V1_MPP, bits, @intFromBool(tiled), sig_bufs, tmr, k, n, gs, sk, ntot, r0, V1_LANE_NARROW_HEAD, V1_LANE_ROW_SUMS, V1_LANE_ROW_SUM_G, V1_LANE_NARROW_BODY });
}

fn buildV1LaneCoopSource(alloc: std.mem.Allocator, tiled: bool, tmr: u32, k: u32, n: u32, gs: u32, sk: u32, ntot: u32, r0: u32) ![]u8 {
    const sig_bufs = if (tiled)
        "const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]], const device bfloat* ST [[buffer(2)]], const device bfloat* BT [[buffer(3)]], const device int* mdims [[buffer(4)]], device bfloat* Y [[buffer(5)]],"
    else
        "const device bfloat* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]], const device bfloat* SBt [[buffer(2)]], const device int* mdims [[buffer(3)]], device bfloat* Y [[buffer(4)]],";
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\#define BITS 4
        \\#define TILED {d}
        \\kernel void v1_lane_coop(
        \\    {s}
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\  constexpr int TMR = {d};
        \\  constexpr int K = {d};
        \\  constexpr int N = {d};
        \\  constexpr int GS = {d};
        \\  constexpr int SK = {d};
        \\  constexpr int NTOT = {d};
        \\  constexpr int R0 = {d};
        \\{s}
        \\{s}
        \\  for (int g = g_begin; g < g_end; g++) {{
        \\{s}
        \\{s}
        \\}}
        \\
    , .{ V1_MPP, @intFromBool(tiled), sig_bufs, tmr, k, n, gs, sk, ntot, r0, V1_LANE_COOP_HEAD, V1_LANE_ROW_SUMS, V1_LANE_ROW_SUM_G, V1_LANE_COOP_BODY });
}

fn buildV1LanePrefillSource(alloc: std.mem.Allocator, steel_hdr: []const u8, bits: u32, bm: u32, k: u32, n: u32, ntot: u32, r0: u32, nt: u32) ![]u8 {
    return std.fmt.allocPrint(alloc,
        \\{s}
        \\#define BITS {d}
        \\#define TILED 1
        \\kernel void v1_lane_prefill(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device uint32_t* W [[buffer(1)]],
        \\    const device bfloat* ST [[buffer(2)]],
        \\    const device bfloat* BT [[buffer(3)]],
        \\    const device int* mdims [[buffer(4)]],
        \\    device bfloat* Y [[buffer(5)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\  constexpr int BM = {d};
        \\  constexpr int K = {d};
        \\  constexpr int N = {d};
        \\  constexpr int NTOT = {d};
        \\  constexpr int R0 = {d};
        \\  constexpr int NT = {d};
        \\  constexpr bool ALIGNED_N = {s};
        \\{s}
        \\}}
        \\
    , .{ steel_hdr, bits, bm, k, n, ntot, r0, nt, if ((n % 64) == 0) "true" else "false", V1_LANE_PREFILL });
}

fn buildV1LaneI8QuantSource(alloc: std.mem.Allocator, bits: u32, k: u32) ![]u8 {
    return std.fmt.allocPrint(alloc,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\#define BITS {d}
        \\kernel void v1_lane_i8_quant(
        \\    const device bfloat* X [[buffer(0)]],
        \\    device int8_t* XQ [[buffer(1)]],
        \\    device float* XS [[buffer(2)]],
        \\    constant int* X_shape [[buffer(3)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
        \\  constexpr int K = {d};
        \\{s}
        \\}}
        \\
    , .{ bits, k, V1_LANE_I8_QUANT });
}

fn buildV1LaneI8GemmSource(alloc: std.mem.Allocator, steel_hdr: []const u8, bits: u32, k: u32, n: u32, ntot: u32, r0: u32, nt: u32) ![]u8 {
    return std.fmt.allocPrint(alloc,
        \\{s}
        \\{s}
        \\#define BITS {d}
        \\kernel void v1_lane_i8_gemm(
        \\    const device int8_t* XQ [[buffer(0)]],
        \\    const device float* XS [[buffer(1)]],
        \\    const device uint32_t* W [[buffer(2)]],
        \\    const device bfloat* ST [[buffer(3)]],
        \\    const device bfloat* BT [[buffer(4)]],
        \\    const device int* mdims [[buffer(5)]],
        \\    device bfloat* Y [[buffer(6)]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
        \\  constexpr int BM = 64;
        \\  constexpr int K = {d};
        \\  constexpr int N = {d};
        \\  constexpr int NTOT = {d};
        \\  constexpr int R0 = {d};
        \\  constexpr int NT = {d};
        \\{s}
        \\}}
        \\
    , .{ steel_hdr, V1_LANE_I8_HEAD, bits, k, n, ntot, r0, nt, V1_LANE_I8_GEMM });
}

test "gpu-pkg-b-parity: 5. LaneQmm Narrow & Coop (plain + tiled + row-exact) 0-ULP vs v1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    var seen: [49]usize = @splat(0);
    var ran_tiled_coop_mut = false;
    var ran_tiled_narrow_mut = false;
    const LCase = struct { m: u32, n: u32, k: u32, bits: u32, gs: u32, tiled: bool };
    const cases = [_]LCase{
        // Plain narrow (ALL 16 bundles 0..15: 4 bits x 2 gs x 2 tmr, plus ragged N=48 & N=96)
        .{ .m = 8, .n = 48, .k = 1024, .bits = 4, .gs = 32, .tiled = false }, // 0: b4 g32 t1
        .{ .m = 33, .n = 96, .k = 1024, .bits = 4, .gs = 32, .tiled = false }, // 1: b4 g32 t2
        .{ .m = 1, .n = 48, .k = 1024, .bits = 4, .gs = 64, .tiled = false }, // 2: b4 g64 t1
        .{ .m = 24, .n = 48, .k = 1024, .bits = 4, .gs = 64, .tiled = false }, // 3: b4 g64 t2
        .{ .m = 5, .n = 128, .k = 512, .bits = 5, .gs = 32, .tiled = false }, // 4: b5 g32 t1
        .{ .m = 24, .n = 128, .k = 512, .bits = 5, .gs = 32, .tiled = false }, // 5: b5 g32 t2
        .{ .m = 8, .n = 128, .k = 1024, .bits = 5, .gs = 64, .tiled = false }, // 6: b5 g64 t1
        .{ .m = 19, .n = 128, .k = 1024, .bits = 5, .gs = 64, .tiled = false }, // 7: b5 g64 t2
        .{ .m = 8, .n = 96, .k = 512, .bits = 6, .gs = 32, .tiled = false }, // 8: b6 g32 t1
        .{ .m = 128, .n = 128, .k = 512, .bits = 6, .gs = 32, .tiled = false }, // 9: b6 g32 t2
        .{ .m = 7, .n = 96, .k = 1024, .bits = 6, .gs = 64, .tiled = false }, // 10: b6 g64 t1
        .{ .m = 24, .n = 96, .k = 1024, .bits = 6, .gs = 64, .tiled = false }, // 11: b6 g64 t2
        .{ .m = 8, .n = 48, .k = 512, .bits = 8, .gs = 32, .tiled = false }, // 12: b8 g32 t1
        .{ .m = 65, .n = 48, .k = 512, .bits = 8, .gs = 32, .tiled = false }, // 13: b8 g32 t2
        .{ .m = 16, .n = 96, .k = 1024, .bits = 8, .gs = 64, .tiled = false }, // 14: b8 g64 t1
        // Plain coop (ALL 8 bundles 24..31: sk<=4 & sk8 x gs 32,64 x tmr 1,2)
        .{ .m = 8, .n = 256, .k = 1024, .bits = 4, .gs = 32, .tiled = false }, // 24: g32 t1 sk4
        .{ .m = 33, .n = 256, .k = 1024, .bits = 4, .gs = 32, .tiled = false }, // 25: g32 t2 sk4
        .{ .m = 1, .n = 256, .k = 1024, .bits = 4, .gs = 64, .tiled = false }, // 26: g64 t1 sk4
        .{ .m = 8, .n = 1024, .k = 5120, .bits = 4, .gs = 32, .tiled = false }, // 28: g32 t1 sk8
        .{ .m = 24, .n = 1024, .k = 5120, .bits = 4, .gs = 32, .tiled = false }, // 29: g32 t2 sk8
        .{ .m = 12, .n = 1024, .k = 8192, .bits = 4, .gs = 64, .tiled = false }, // 30: g64 t1 sk8
        .{ .m = 24, .n = 1024, .k = 5120, .bits = 4, .gs = 64, .tiled = false }, // 31: g64 t2 sk8
        // All v1 `caseRowsEqualOneRow` model shapes: (1024,5120) sk=8, (5120,1024) sk=2, (16480,1024) sk=1 narrow, (48,5120) sk=8 ragged
        .{ .m = 15, .n = 1024, .k = 5120, .bits = 4, .gs = 64, .tiled = false },
        .{ .m = 33, .n = 5120, .k = 1024, .bits = 4, .gs = 64, .tiled = false }, // 27: g64 t2 sk4
        .{ .m = 17, .n = 16480, .k = 1024, .bits = 4, .gs = 64, .tiled = false },
        .{ .m = 100, .n = 48, .k = 5120, .bits = 4, .gs = 32, .tiled = false },
        .{ .m = 64, .n = 1024, .k = 5120, .bits = 5, .gs = 64, .tiled = false },
        .{ .m = 16, .n = 5120, .k = 1024, .bits = 6, .gs = 64, .tiled = false },
        .{ .m = 128, .n = 16480, .k = 1024, .bits = 8, .gs = 64, .tiled = false }, // 15: b8 g64 t2
        // Tiled narrow (ALL 8 bundles 16..23) & tiled coop (ALL 4 bundles 32..35) + model shapes sk=1,2,8
        .{ .m = 8, .n = 96, .k = 1024, .bits = 4, .gs = 64, .tiled = true }, // 16: narrow b4 t1
        .{ .m = 33, .n = 96, .k = 1024, .bits = 4, .gs = 64, .tiled = true }, // 17: narrow b4 t2
        .{ .m = 12, .n = 128, .k = 1024, .bits = 5, .gs = 64, .tiled = true }, // 18: narrow b5 t1
        .{ .m = 24, .n = 128, .k = 1024, .bits = 5, .gs = 64, .tiled = true }, // 19: narrow b5 t2
        .{ .m = 8, .n = 96, .k = 1024, .bits = 6, .gs = 64, .tiled = true }, // 20: narrow b6 t1
        .{ .m = 24, .n = 96, .k = 1024, .bits = 6, .gs = 64, .tiled = true }, // 21: narrow b6 t2
        .{ .m = 8, .n = 128, .k = 1024, .bits = 8, .gs = 64, .tiled = true }, // 22: narrow b8 t1
        .{ .m = 17, .n = 128, .k = 1024, .bits = 8, .gs = 64, .tiled = true }, // 23: narrow b8 t2
        .{ .m = 16, .n = 256, .k = 1024, .bits = 4, .gs = 64, .tiled = true }, // 32: coop t1 sk4
        .{ .m = 33, .n = 5120, .k = 1024, .bits = 4, .gs = 64, .tiled = true }, // 33: coop t2 sk4
        .{ .m = 16, .n = 1024, .k = 5120, .bits = 4, .gs = 64, .tiled = true }, // 34: coop t1 sk8
        .{ .m = 24, .n = 1024, .k = 5120, .bits = 4, .gs = 64, .tiled = true }, // 35: coop t2 sk8
        .{ .m = 17, .n = 16480, .k = 1024, .bits = 4, .gs = 64, .tiled = true },
    };

    for (cases, 0..) |c, ci| {
        try arena.reset();
        const kw = (c.k * c.bits) / 32;
        const kg = c.k / c.gs;
        const tmr: u32 = if (c.m <= 16) 1 else 2;
        const sk = qmm.lane_qmm.splitK(c.n, c.k);
        const coop = qmm.lane_qmm.coopFor(c.bits, c.n);

        const x = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, .bfloat16);
        const w = try arena.allocTensor(&.{ @intCast(c.n), @intCast(kw) }, .uint32);
        const y1 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        mdims.hostSlice(i32).?[0] = @intCast(c.m);
        fillBf16Rand(x.hostSlice(u16).?, 5000 + ci * 19, 0.7);
        fillU32Rand(w.hostSlice(u32).?, 5001 + ci * 19);
        const sc_raw = try std.testing.allocator.alloc(u16, @as(usize, c.n) * kg);
        defer std.testing.allocator.free(sc_raw);
        const bi_raw = try std.testing.allocator.alloc(u16, @as(usize, c.n) * kg);
        defer std.testing.allocator.free(bi_raw);
        fillBf16Pos(sc_raw, 5002 + ci * 19, 0.005, 0.03);
        fillBf16Rand(bi_raw, 5003 + ci * 19, 0.05);
        fillSentinel(y1, 0x5A5A);
        fillSentinel(y2, 0xA5A5);

        const width: u32 = if (coop) 64 else 32;
        const block: u32 = 16 * tmr;
        const grid_v1: [3]u32 = .{ (c.n + width - 1) / width, (c.m + block - 1) / block, 1 };
        const tg_v1: [3]u32 = .{ width * sk, 1, 1 };

        if (!c.tiled) {
            const sb_t = try arena.allocTensor(&.{ @intCast(kg), @intCast(c.n), 2 }, .bfloat16);
            qmm.lane_qmm.packScalesHost(sc_raw, bi_raw, sb_t.hostSlice(u16).?, c.n, kg);

            const src = if (coop)
                try buildV1LaneCoopSource(std.testing.allocator, false, tmr, c.k, c.n, c.gs, sk, 0, 0)
            else
                try buildV1LaneNarrowSource(std.testing.allocator, c.bits, false, tmr, c.k, c.n, c.gs, sk, 0, 0);
            defer std.testing.allocator.free(src);
            const pso_v1 = try compileV1(&ctx, if (coop) "v1_lane_coop" else "v1_lane_narrow", src);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
            try enc.setTensor(x, 0);
            try enc.setTensor(w, 1);
            try enc.setTensor(sb_t, 2);
            try enc.setTensor(mdims, 3);
            try enc.setTensor(y1, 4);
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, grid_v1, tg_v1);
            const res_lp = try qmm.lane_qmm.encodeLaneQmmPlain(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .w_q = w,
                .sb_t = sb_t,
                .y_out = y2,
                .bits = c.bits,
                .group_size = c.gs,
            });
            seen[res_lp.bundle_index] += 1;
            enc.end();
            _ = try cb.commitAndWait();
            try expectBitEqual("lane_plain", y1, y2);

            // Row-exact check on multi-row case (ci == 1, M=33 -> last row == 1-row call)
            if (ci == 1) {
                const x1 = try arena.allocTensor(&.{ 1, @intCast(c.k) }, .bfloat16);
                const y_one = try arena.allocTensor(&.{ 1, @intCast(c.n) }, .bfloat16);
                @memcpy(x1.hostSlice(u16).?, x.hostSlice(u16).?[(c.m - 1) * c.k .. c.m * c.k]);
                var cb1 = try ctx.beginCommandBuffer(true);
                var enc1 = try cb1.beginCompute();
                _ = try qmm.lane_qmm.encodeLaneQmmPlain(ctx.dev, &ctx.pipelines, &enc1, .{
                    .x_in = x1,
                    .w_q = w,
                    .sb_t = sb_t,
                    .y_out = y_one,
                    .bits = c.bits,
                    .group_size = c.gs,
                });
                enc1.end();
                _ = try cb1.commitAndWait();
                const last_row = y2.hostSlice(u16).?[(c.m - 1) * c.n .. c.m * c.n];
                try std.testing.expectEqual(@as(usize, 0), countDiffU16(last_row, y_one.hostSlice(u16).?));
            }
        } else {
            const w_tiled = try arena.allocTensor(&.{ @intCast(c.n), @intCast(kw) }, .uint32);
            const st = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(c.n), 2 }, .bfloat16);
            const bt = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(c.n), 2 }, .bfloat16);
            const nt = qmm.lane_qmm.tileWeightHost(w.hostSlice(u32).?, sc_raw, bi_raw, w_tiled.hostSlice(u32).?, st.hostSlice(u16).?, bt.hostSlice(u16).?, c.n, c.k, c.bits);

            const src = if (coop)
                try buildV1LaneCoopSource(std.testing.allocator, true, tmr, c.k, c.n, 64, sk, c.n, 0)
            else
                try buildV1LaneNarrowSource(std.testing.allocator, c.bits, true, tmr, c.k, c.n, 64, sk, c.n, 0);
            defer std.testing.allocator.free(src);
            const pso_v1 = try compileV1(&ctx, if (coop) "v1_lane_coop" else "v1_lane_narrow", src);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
            try enc.setTensor(x, 0);
            try enc.setTensor(w_tiled, 1);
            try enc.setTensor(st, 2);
            try enc.setTensor(bt, 3);
            try enc.setTensor(mdims, 4);
            try enc.setTensor(y1, 5);
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, grid_v1, tg_v1);
            const res_lt = try qmm.lane_qmm.encodeLaneQmmTiled(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .w_q = w_tiled,
                .st_in = st,
                .bt_in = bt,
                .y_out = y2,
                .bits = c.bits,
                .n_tot = c.n,
                .r0 = 0,
                .nt = nt,
            });
            seen[res_lt.bundle_index] += 1;
            enc.end();
            _ = try cb.commitAndWait();
            try expectBitEqual("lane_tiled", y1, y2);

            // Mutants on first tiled coop and first tiled narrow: swap ST/BT + drop last row
            const do_mut = if (coop and !ran_tiled_coop_mut) blk: {
                ran_tiled_coop_mut = true;
                break :blk true;
            } else if (!coop and !ran_tiled_narrow_mut) blk: {
                ran_tiled_narrow_mut = true;
                break :blk true;
            } else false;
            if (do_mut) {
                const y_mut = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
                fillSentinel(y_mut, 0xBEEF);
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try qmm.lane_qmm.encodeLaneQmmTiled(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .x_in = x,
                    .w_q = w_tiled,
                    .st_in = bt,
                    .bt_in = st,
                    .y_out = y_mut,
                    .bits = c.bits,
                    .n_tot = c.n,
                    .r0 = 0,
                    .nt = nt,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(countDiffTensor(y1, y_mut) > 100);

                fillSentinel(y_mut, 0xBEEF);
                var x_drop = x;
                x_drop.shape[0] = @intCast(c.m - 1);
                var y_drop = y_mut;
                y_drop.shape[0] = @intCast(c.m - 1);
                var cb_r = try ctx.beginCommandBuffer(true);
                var enc_r = try cb_r.beginCompute();
                _ = try qmm.lane_qmm.encodeLaneQmmTiled(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .x_in = x_drop,
                    .w_q = w_tiled,
                    .st_in = st,
                    .bt_in = bt,
                    .y_out = y_drop,
                    .bits = c.bits,
                    .n_tot = c.n,
                    .r0 = 0,
                    .nt = nt,
                });
                enc_r.end();
                _ = try cb_r.commitAndWait();
                try std.testing.expect(countDiffTensor(y1, y_mut) >= c.n);
            }
        }
    }
    try std.testing.expect(ran_tiled_coop_mut and ran_tiled_narrow_mut);
    try expectAllBundlesCovered("lane_qmm_decode", qmm.lane_qmm.allServedBundles(), &seen, 0, 36);
}

test "gpu-pkg-b-parity: 6. LaneQmm TiledPrefill & Int8Quant/Int8Prefill 0-ULP vs v1" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    // Fail closed if v1 mlx::steel headers are absent (`-Dsuite` or `-Dv1-kit=<dir>` required).
    if (!hasSteel()) return error.MissingV1SteelHeaders;
    const sh = try buildSteelHeader(std.testing.allocator);
    defer std.testing.allocator.free(sh);

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var seen: [49]usize = @splat(0);

    // 6a. TiledPrefill: ALL 8 bundles (bits {4,5,6,8} x BM={32,64}), plus v1 `casePrefillMlxBits` joined views
    //     (1024|512|48|48 -> n_tot=1632, nt=32; 512|512 -> n_tot=1024, nt=64) at M in {129, 300, 8200}
    const PCase = struct { m: u32, n: u32, n_tot: u32, r0: u32, k: u32, bits: u32 };
    const pcases = [_]PCase{
        .{ .m = 19, .n = 256, .n_tot = 256, .r0 = 0, .k = 1024, .bits = 4 }, // 36: b4 bm32
        .{ .m = 19, .n = 256, .n_tot = 256, .r0 = 0, .k = 1024, .bits = 5 }, // 38: b5 bm32
        .{ .m = 19, .n = 256, .n_tot = 256, .r0 = 0, .k = 1024, .bits = 6 }, // 40: b6 bm32
        .{ .m = 19, .n = 256, .n_tot = 256, .r0 = 0, .k = 1024, .bits = 8 }, // 42: b8 bm32
        .{ .m = 129, .n = 1024, .n_tot = 1632, .r0 = 0, .k = 1024, .bits = 4 }, // 37: b4 bm64
        .{ .m = 300, .n = 512, .n_tot = 1632, .r0 = 1024, .k = 1024, .bits = 4 },
        .{ .m = 300, .n = 48, .n_tot = 1632, .r0 = 1536, .k = 1024, .bits = 4 },
        .{ .m = 300, .n = 48, .n_tot = 1632, .r0 = 1584, .k = 1024, .bits = 4 },
        .{ .m = 8200, .n = 512, .n_tot = 1024, .r0 = 512, .k = 1024, .bits = 4 },
        .{ .m = 129, .n = 48, .n_tot = 1632, .r0 = 1584, .k = 1024, .bits = 5 }, // 39: b5 bm64
        .{ .m = 300, .n = 512, .n_tot = 1024, .r0 = 512, .k = 1024, .bits = 5 },
        .{ .m = 129, .n = 512, .n_tot = 1632, .r0 = 1024, .k = 1024, .bits = 6 }, // 41: b6 bm64
        .{ .m = 8200, .n = 512, .n_tot = 1024, .r0 = 512, .k = 1024, .bits = 6 },
        .{ .m = 300, .n = 48, .n_tot = 1632, .r0 = 1536, .k = 1024, .bits = 8 }, // 43: b8 bm64
        .{ .m = 8200, .n = 512, .n_tot = 1024, .r0 = 512, .k = 1024, .bits = 8 },
    };
    for (pcases, 0..) |c, ci| {
        try arena.reset();
        const kw = (c.k * c.bits) / 32;
        const kg = c.k / 64;
        const x = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, .bfloat16);
        const w_src = try std.testing.allocator.alloc(u32, @as(usize, c.n_tot) * kw);
        defer std.testing.allocator.free(w_src);
        const sc_raw = try std.testing.allocator.alloc(u16, @as(usize, c.n_tot) * kg);
        defer std.testing.allocator.free(sc_raw);
        const bi_raw = try std.testing.allocator.alloc(u16, @as(usize, c.n_tot) * kg);
        defer std.testing.allocator.free(bi_raw);
        fillBf16Rand(x.hostSlice(u16).?, 6000 + ci * 13, 0.7);
        fillU32Rand(w_src, 6001 + ci * 13);
        fillBf16Pos(sc_raw, 6002 + ci * 13, 0.005, 0.03);
        fillBf16Rand(bi_raw, 6003 + ci * 13, 0.05);

        const w_tiled = try arena.allocTensor(&.{ @intCast(c.n_tot), @intCast(kw) }, .uint32);
        const st = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(c.n_tot), 2 }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(c.n_tot), 2 }, .bfloat16);
        const nt = qmm.lane_qmm.tileWeightHost(w_src, sc_raw, bi_raw, w_tiled.hostSlice(u32).?, st.hostSlice(u16).?, bt.hostSlice(u16).?, c.n_tot, c.k, c.bits);

        const y1 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        mdims.hostSlice(i32).?[0] = @intCast(c.m);
        fillSentinel(y1, 0x5A5A);
        fillSentinel(y2, 0xA5A5);
        const bm: u32 = if (c.m <= 32) 32 else 64;
        const src = try buildV1LanePrefillSource(std.testing.allocator, sh, c.bits, bm, c.k, c.n, c.n_tot, c.r0, nt);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_lane_prefill", src);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_v1);
        try enc.setTensor(x, 0);
        try enc.setTensor(w_tiled, 1);
        try enc.setTensor(st, 2);
        try enc.setTensor(bt, 3);
        try enc.setTensor(mdims, 4);
        try enc.setTensor(y1, 5);
        try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ (c.n + 63) / 64, (c.m + bm - 1) / bm, 1 }, .{ 128, 1, 1 });
        const res_pf = try qmm.lane_qmm.encodeLaneQmmTiledPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x,
            .w_q = w_tiled,
            .st_in = st,
            .bt_in = bt,
            .y_out = y2,
            .bits = c.bits,
            .n_tot = c.n_tot,
            .r0 = c.r0,
            .nt = nt,
        });
        seen[res_pf.bundle_index] += 1;
        enc.end();
        _ = try cb.commitAndWait();
        try expectBitEqual("lane_prefill", y1, y2);

        // Mutants on TiledPrefill (M=300, r0=1024): swapped ST/BT + dropped last row
        if (c.bits == 4 and c.m == 300 and c.r0 == 1024) {
            const y_mut = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.n) }, .bfloat16);
            fillSentinel(y_mut, 0xBEEF);
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try qmm.lane_qmm.encodeLaneQmmTiledPrefill(ctx.dev, &ctx.pipelines, &enc_m, .{
                .x_in = x,
                .w_q = w_tiled,
                .st_in = bt,
                .bt_in = st,
                .y_out = y_mut,
                .bits = c.bits,
                .n_tot = c.n_tot,
                .r0 = c.r0,
                .nt = nt,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) > 100);

            fillSentinel(y_mut, 0xBEEF);
            var x_drop = x;
            x_drop.shape[0] = @intCast(c.m - 1);
            var y_drop = y_mut;
            y_drop.shape[0] = @intCast(c.m - 1);
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try qmm.lane_qmm.encodeLaneQmmTiledPrefill(ctx.dev, &ctx.pipelines, &enc_r, .{
                .x_in = x_drop,
                .w_q = w_tiled,
                .st_in = st,
                .bt_in = bt,
                .y_out = y_drop,
                .bits = c.bits,
                .n_tot = c.n_tot,
                .r0 = c.r0,
                .nt = nt,
            });
            enc_r.end();
            _ = try cb_r.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) >= c.n);
        }
    }

    // 6b. Lane INT8 Quant + INT8 Prefill: all v1 `caseInt8Prefill` shapes
    //     ((4b, 1024), (4b, 1056) view r0=544/n=512, (6b, 1024), (8b, 1024) at M=300 -> m_pad=320)
    //     + swapped-slot & dropped-last-row mutants on BOTH Int8Quant and Int8Prefill.
    const I8Case = struct { bits: u32, n_tot: u32, r0: u32, n: u32, m: u32 };
    const i8_cases = [_]I8Case{
        .{ .bits = 4, .n_tot = 1024, .r0 = 0, .n = 1024, .m = 300 },
        .{ .bits = 4, .n_tot = 1056, .r0 = 544, .n = 512, .m = 300 },
        .{ .bits = 6, .n_tot = 1024, .r0 = 512, .n = 512, .m = 300 },
        .{ .bits = 8, .n_tot = 1024, .r0 = 0, .n = 1024, .m = 300 },
    };
    for (i8_cases, 0..) |ic, bi_idx| {
        try arena.reset();
        const m: u32 = ic.m;
        const m_pad: u32 = ((m + 63) / 64) * 64;
        const n_tot: u32 = ic.n_tot;
        const r0: u32 = ic.r0;
        const n: u32 = ic.n;
        const k: u32 = 1024;
        const bits: u32 = ic.bits;
        const kw = (k * bits) / 32;
        const kg = k / 64;

        const x = try arena.allocTensor(&.{ @intCast(m), k }, .bfloat16);
        const xq1 = try arena.allocTensor(&.{ @intCast(m_pad), k }, .int8);
        const xs1 = try arena.allocTensor(&.{ @intCast(m_pad), 2 * kg }, .float32);
        const xq2 = try arena.allocTensor(&.{ @intCast(m_pad), k }, .int8);
        const xs2 = try arena.allocTensor(&.{ @intCast(m_pad), 2 * kg }, .float32);
        fillBf16Rand(x.hostSlice(u16).?, 6500 + bi_idx, 0.8);
        const x_shape = [2]i32{ @intCast(m), k };

        // Quant 0-ULP vs v1 + mutants
        {
            const qsrc = try buildV1LaneI8QuantSource(std.testing.allocator, bits, k);
            defer std.testing.allocator.free(qsrc);
            const pso_q = try compileV1(&ctx, "v1_lane_i8_quant", qsrc);
            const tx: u32 = (((k / 8) + 31) / 32) * 32;
            const tg_x: u32 = @min(tx, 256);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_q);
            try enc.setTensor(x, 0);
            try enc.setTensor(xq1, 1);
            try enc.setTensor(xs1, 2);
            try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 3);
            try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ tx / tg_x, m_pad, 1 }, .{ tg_x, 1, 1 });
            const res_iq = try qmm.lane_qmm.encodeLaneQmmInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x,
                .xq_out = xq2,
                .xs_out = xs2,
                .bits = bits,
            });
            seen[res_iq.bundle_index] += 1;
            enc.end();
            _ = try cb.commitAndWait();
            try expectBitEqual("lane_i8_quant_xq", xq1, xq2);
            try expectBitEqual("lane_i8_quant_xs", xs1, xs2);

            if (bi_idx == 0) {
                // Mutant A (Int8Quant): swapped output slots (xq_out <-> xs_out) refused by contract, plus different x_in tensor caught on GPU
                var cb_sw = try ctx.beginCommandBuffer(true);
                var enc_sw = try cb_sw.beginCompute();
                try std.testing.expectError(error.InvalidDType, qmm.lane_qmm.encodeLaneQmmInt8Quant(ctx.dev, &ctx.pipelines, &enc_sw, .{
                    .x_in = x,
                    .xq_out = xs2,
                    .xs_out = xq2,
                    .bits = bits,
                }));
                enc_sw.end();
                _ = try cb_sw.commitAndWait();

                const x_alt = try arena.allocTensor(&.{ @intCast(m), k }, .bfloat16);
                fillBf16Rand(x_alt.hostSlice(u16).?, 6599, 0.8);
                const xq_m = try arena.allocTensor(&.{ @intCast(m_pad), k }, .int8);
                const xs_m = try arena.allocTensor(&.{ @intCast(m_pad), 2 * kg }, .float32);
                var cb_m = try ctx.beginCommandBuffer(true);
                var enc_m = try cb_m.beginCompute();
                _ = try qmm.lane_qmm.encodeLaneQmmInt8Quant(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .x_in = x_alt,
                    .xq_out = xq_m,
                    .xs_out = xs_m,
                    .bits = bits,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try std.testing.expect(countDiffTensor(xq1, xq_m) > 1000);
                try std.testing.expect(countDiffTensor(xs1, xs_m) > 100);

                // Mutant B (Int8Quant): dropped last live row (`m - 1`)
                var x_drop = x;
                x_drop.shape[0] = @intCast(m - 1);
                var cb_r = try ctx.beginCommandBuffer(true);
                var enc_r = try cb_r.beginCompute();
                _ = try qmm.lane_qmm.encodeLaneQmmInt8Quant(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .x_in = x_drop,
                    .xq_out = xq_m,
                    .xs_out = xs_m,
                    .bits = bits,
                });
                enc_r.end();
                _ = try cb_r.commitAndWait();
                try std.testing.expect(countDiffTensor(xq1, xq_m) >= k / 2);
                try std.testing.expect(countDiffTensor(xs1, xs_m) >= kg);
            }
        }

        const w_src = try std.testing.allocator.alloc(u32, @as(usize, n_tot) * kw);
        defer std.testing.allocator.free(w_src);
        const sc_raw = try std.testing.allocator.alloc(u16, @as(usize, n_tot) * kg);
        defer std.testing.allocator.free(sc_raw);
        const bi_raw = try std.testing.allocator.alloc(u16, @as(usize, n_tot) * kg);
        defer std.testing.allocator.free(bi_raw);
        fillU32Rand(w_src, 6600 + bi_idx);
        fillBf16Pos(sc_raw, 6601 + bi_idx, 0.005, 0.03);
        fillBf16Rand(bi_raw, 6602 + bi_idx, 0.05);
        const w_tiled = try arena.allocTensor(&.{ @intCast(n_tot), @intCast(kw) }, .uint32);
        const st = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(n_tot), 2 }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(kg / 2), @intCast(n_tot), 2 }, .bfloat16);
        const nt = qmm.lane_qmm.tileWeightHost(w_src, sc_raw, bi_raw, w_tiled.hostSlice(u32).?, st.hostSlice(u16).?, bt.hostSlice(u16).?, n_tot, k, bits);
        const y1 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        mdims.hostSlice(i32).?[0] = @intCast(m);
        fillSentinel(y1, 0x5A5A);
        fillSentinel(y2, 0xA5A5);

        const gsrc = try buildV1LaneI8GemmSource(std.testing.allocator, sh, bits, k, n, n_tot, r0, nt);
        defer std.testing.allocator.free(gsrc);
        const pso_g = try compileV1(&ctx, "v1_lane_i8_gemm", gsrc);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, pso_g);
        try enc.setTensor(xq2, 0);
        try enc.setTensor(xs2, 1);
        try enc.setTensor(w_tiled, 2);
        try enc.setTensor(st, 3);
        try enc.setTensor(bt, 4);
        try enc.setTensor(mdims, 5);
        try enc.setTensor(y1, 6);
        try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ n / 64, m_pad / 64, 1 }, .{ 128, 1, 1 });
        const res_ip = try qmm.lane_qmm.encodeLaneQmmInt8Prefill(ctx.dev, &ctx.pipelines, &enc, .{
            .xq_in = xq2,
            .xs_in = xs2,
            .w_q = w_tiled,
            .st_in = st,
            .bt_in = bt,
            .y_out = y2,
            .bits = bits,
            .n_tot = n_tot,
            .r0 = r0,
            .nt = nt,
        });
        seen[res_ip.bundle_index] += 1;
        enc.end();
        _ = try cb.commitAndWait();
        try expectBitEqual("lane_i8_prefill", y1, y2);

        // Mutants on Int8Prefill (bi_idx == 0): swapped ST/BT + dropped last row
        if (bi_idx == 0) {
            const y_mut = try arena.allocTensor(&.{ @intCast(m), @intCast(n) }, .bfloat16);
            fillSentinel(y_mut, 0xBEEF);
            var cb_m = try ctx.beginCommandBuffer(true);
            var enc_m = try cb_m.beginCompute();
            _ = try qmm.lane_qmm.encodeLaneQmmInt8Prefill(ctx.dev, &ctx.pipelines, &enc_m, .{
                .xq_in = xq2,
                .xs_in = xs2,
                .w_q = w_tiled,
                .st_in = bt,
                .bt_in = st,
                .y_out = y_mut,
                .bits = bits,
                .n_tot = n_tot,
                .r0 = r0,
                .nt = nt,
            });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) > 100);

            fillSentinel(y_mut, 0xBEEF);
            var y_drop = y_mut;
            y_drop.shape[0] = @intCast(m - 1);
            var cb_r = try ctx.beginCommandBuffer(true);
            var enc_r = try cb_r.beginCompute();
            _ = try qmm.lane_qmm.encodeLaneQmmInt8Prefill(ctx.dev, &ctx.pipelines, &enc_r, .{
                .xq_in = xq2,
                .xs_in = xs2,
                .w_q = w_tiled,
                .st_in = st,
                .bt_in = bt,
                .y_out = y_drop,
                .bits = bits,
                .n_tot = n_tot,
                .r0 = r0,
                .nt = nt,
            });
            enc_r.end();
            _ = try cb_r.commitAndWait();
            try std.testing.expect(countDiffTensor(y1, y_mut) >= n);
        }
    }
    try expectAllBundlesCovered("lane_qmm_prefill", qmm.lane_qmm.allServedBundles(), &seen, 36, 49);

    // Fail-closed [[function_constant]] checks: every specialized Package B core must refuse
    // pipeline creation when required function constants are omitted (`FnConstants.none`).
    const fc_bundles = [_]qs.KernelBundle{
        bmm.allServedBundles()[0],
        qmm.vqmm_nax.allServedBundles()[0],
        qmm.lane_qmm.allServedBundles()[0],  // lane_narrow plain
        qmm.lane_qmm.allServedBundles()[16], // lane_narrow tiled
        qmm.lane_qmm.allServedBundles()[24], // lane_coop plain
        qmm.lane_qmm.allServedBundles()[32], // lane_coop tiled
        qmm.lane_qmm.allServedBundles()[36], // lane_prefill
        qmm.lane_qmm.allServedBundles()[44], // lane_int8_quant
        qmm.lane_qmm.allServedBundles()[46], // lane_int8_prefill
    };
    for (fc_bundles) |bundle| {
        const target = bundle.sourceFor(.metal) orelse return error.UnsupportedOperation;
        try std.testing.expectError(
            qs.Error.PipelineCompileFailed,
            ctx.pipelines.getOrCompileStaticFc(ctx.dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, &.none),
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. Standard Per-Row Microbench Speed Gate (15 Model Shapes, `-Dmicrobench`)
// ═══════════════════════════════════════════════════════════════════════════

test "gpu-pkg-b-gate: paired A/B/B/A v1 vs v2 across all 5 sub-families" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    if (!hasSteel()) return error.MissingV1SteelHeaders;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();
    var pkg_b_gate: harness.SpeedGate = .{};

    const sh = try buildSteelHeader(std.testing.allocator);
    defer std.testing.allocator.free(sh);

    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    // 1a. BMM GLM-5.3 attend_wk (.kn, strided x [M, 64*256], stacked kv_b [64, 448, 512])
    {
        try arena.reset();
        const H: u32 = 64;
        const M: u32 = 1024;
        const N: u32 = 512;
        const K: u32 = 192;
        const c = BmmCase{ .name = "bmm_glm53_wk", .b = H, .m = M, .n = N, .k = K, .w_layout = .kn, .out_layout = .bmn, .out_dt = .bfloat16, .cfg = bmm.configFor(M, N, K) };
        const x = try arena.allocTensor(&.{ M, H * 256 }, .bfloat16);
        const w = try arena.allocTensor(&.{ H, 448, 512 }, .bfloat16);
        const y = try arena.allocTensor(&.{ H, M, N }, .bfloat16);
        fillBf16Rand(x.hostSlice(u16).?, 7100, 0.5);
        fillBf16Rand(w.hostSlice(u16).?, 7101, 0.2);
        const src = try buildV1BmmSource(std.testing.allocator, c, @as(u64, M) * N, N, 256, H * 256, 1, 448 * 512, 512, 1);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_bmm", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, y: qs.Tensor, tgs_x: u32, tg_x: u32, cfg: bmm.Config };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x, .w = w, .y = y, .tgs_x = @intCast(bmm.threadgroupsX(c.cfg, M, N)), .tg_x = c.cfg.schedule.nsg() * 32, .cfg = c.cfg };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "01. bmm_glm53_attend_wk_kn_strided", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.y, 2);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ s.tgs_x, 1, 64 }, .{ s.tg_x, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try bmm.encodeBmmBf16(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_in = s.w,
                    .y_out = s.y,
                    .b_dim = 64,
                    .m_dim = 1024,
                    .n_dim = 512,
                    .k_dim = 192,
                    .x_batch_stride = 256,
                    .x_row_stride = 64 * 256,
                    .x_col_stride = 1,
                    .w_batch_stride = 448 * 512,
                    .w_stride1 = 512,
                    .w_stride2 = 1,
                    .w_layout = .kn,
                    .out_layout = .bmn,
                    .config = s.cfg,
                });
            }
        }.f, &pb, .{ .initial_batch = 4 });
    }

    // 1b. BMM GLM-5.3 w_v (.nk, 192-row offset in stacked kv_b, .mbn output)
    {
        try arena.reset();
        const H: u32 = 64;
        const M: u32 = 1024;
        const N: u32 = 256;
        const K: u32 = 512;
        const c = BmmCase{ .name = "bmm_glm53_wv_mbn", .b = H, .m = M, .n = N, .k = K, .w_layout = .nk, .out_layout = .mbn, .out_dt = .bfloat16, .cfg = bmm.configFor(M, N, K) };
        const x = try arena.allocTensor(&.{ H, M, K }, .bfloat16);
        const kvb = try arena.allocTensor(&.{ H, 448, 512 }, .bfloat16);
        const rem_elems: usize = @as(usize, H) * 448 * 512 - 192 * 512;
        const w = try (try kvb.subviewBytes(192 * 512 * 2, rem_elems * 2)).reinterpretDType(&.{@intCast(rem_elems)}, .bfloat16);
        const y = try arena.allocTensor(&.{ M, H * N }, .bfloat16);
        fillBf16Rand(x.hostSlice(u16).?, 7110, 0.5);
        fillBf16Rand(kvb.hostSlice(u16).?, 7111, 0.2);
        const src = try buildV1BmmSource(std.testing.allocator, c, N, H * N, @as(u64, M) * K, K, 1, 448 * 512, 512, 1);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_bmm", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, y: qs.Tensor, tgs_x: u32, tg_x: u32, cfg: bmm.Config };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x, .w = w, .y = y, .tgs_x = @intCast(bmm.threadgroupsX(c.cfg, M, N)), .tg_x = c.cfg.schedule.nsg() * 32, .cfg = c.cfg };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "02. bmm_glm53_wv_nk_offset_mbn", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.y, 2);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ s.tgs_x, 1, 64 }, .{ s.tg_x, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try bmm.encodeBmmBf16(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_in = s.w,
                    .y_out = s.y,
                    .b_dim = 64,
                    .m_dim = 1024,
                    .n_dim = 256,
                    .k_dim = 512,
                    .x_batch_stride = 1024 * 512,
                    .x_row_stride = 512,
                    .x_col_stride = 1,
                    .w_batch_stride = 448 * 512,
                    .w_stride1 = 512,
                    .w_stride2 = 1,
                    .w_layout = .nk,
                    .out_layout = .mbn,
                    .config = s.cfg,
                });
            }
        }.f, &pb, .{ .initial_batch = 4 });
    }

    // 1c. BMM Mode 1 explicit BK=64 k-loop (B=64, M=512, N=256, K=512, .nk, .bmn)
    {
        try arena.reset();
        const cfg = bmm.Config{ .schedule = .m1_64x128_sg4, .swz = 0, .order_2d = false };
        const c = BmmCase{ .name = "bmm_m1", .b = 64, .m = 512, .n = 256, .k = 512, .w_layout = .nk, .out_layout = .bmn, .out_dt = .bfloat16, .cfg = cfg };
        const x = try arena.allocTensor(&.{ 64, 512, 512 }, .bfloat16);
        const w = try arena.allocTensor(&.{ 64, 256, 512 }, .bfloat16);
        const y = try arena.allocTensor(&.{ 64, 512, 256 }, .bfloat16);
        fillBf16Rand(x.hostSlice(u16).?, 7120, 0.5);
        fillBf16Rand(w.hostSlice(u16).?, 7121, 0.2);
        const src = try buildV1BmmSource(std.testing.allocator, c, 512 * 256, 256, 512 * 512, 512, 1, 256 * 512, 512, 1);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_bmm", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, y: qs.Tensor, tgs_x: u32, tg_x: u32, cfg: bmm.Config };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x, .w = w, .y = y, .tgs_x = @intCast(bmm.threadgroupsX(cfg, 512, 256)), .tg_x = cfg.schedule.nsg() * 32, .cfg = cfg };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "03. bmm_mode1_kloop_b64_m512_n256_k512", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.y, 2);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ s.tgs_x, 1, 64 }, .{ s.tg_x, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try bmm.encodeBmmBf16(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_in = s.w,
                    .y_out = s.y,
                    .b_dim = 64,
                    .m_dim = 512,
                    .n_dim = 256,
                    .k_dim = 512,
                    .x_batch_stride = 512 * 512,
                    .x_row_stride = 512,
                    .x_col_stride = 1,
                    .w_batch_stride = 256 * 512,
                    .w_stride1 = 512,
                    .w_stride2 = 1,
                    .w_layout = .nk,
                    .out_layout = .bmn,
                    .config = s.cfg,
                });
            }
        }.f, &pb, .{ .initial_batch = 4 });
    }

    // 2a-2c. VQMM NAX: Q4-bf16 (K=2048), Q4-f16 (K=5120), Q8-bf16 (K=4096)
    const VqRow = struct { label: []const u8, n: u32, k: u32, bits: u32, dt: qs.DType };
    const vq_rows = [_]VqRow{
        .{ .label = "04. vqmm_nax_m16_n4096_k2048_q4_bf16", .n = 4096, .k = 2048, .bits = 4, .dt = .bfloat16 },
        .{ .label = "05. vqmm_nax_m16_n4096_k5120_q4_f16", .n = 4096, .k = 5120, .bits = 4, .dt = .float16 },
        .{ .label = "06. vqmm_nax_m16_n4096_k4096_q8_bf16", .n = 4096, .k = 4096, .bits = 8, .dt = .bfloat16 },
    };
    inline for (vq_rows, 0..) |vr, vi| {
        try arena.reset();
        const kw = (vr.k * vr.bits) / 32;
        const kg = vr.k / 64;
        const x = try arena.allocTensor(&.{ 16, @intCast(vr.k) }, vr.dt);
        const w = try arena.allocTensor(&.{ @intCast(vr.n), @intCast(kw) }, .uint32);
        const sc = try arena.allocTensor(&.{ @intCast(vr.n), @intCast(kg) }, vr.dt);
        const bi = try arena.allocTensor(&.{ @intCast(vr.n), @intCast(kg) }, vr.dt);
        const n_buf = try arena.allocTensor(&.{1}, .int32);
        const y = try arena.allocTensor(&.{ 16, @intCast(vr.n) }, vr.dt);
        n_buf.hostSlice(i32).?[0] = @intCast(vr.n);
        if (vr.dt == .float16) {
            fillF16Rand(x.hostSlice(u16).?, 7200 + vi * 7, 0.5);
            fillF16Pos(sc.hostSlice(u16).?, 7202 + vi * 7, 0.005, 0.03);
            fillF16Rand(bi.hostSlice(u16).?, 7203 + vi * 7, 0.05);
        } else {
            fillBf16Rand(x.hostSlice(u16).?, 7200 + vi * 7, 0.5);
            fillBf16Pos(sc.hostSlice(u16).?, 7202 + vi * 7, 0.005, 0.03);
            fillBf16Rand(bi.hostSlice(u16).?, 7203 + vi * 7, 0.05);
        }
        fillU32Rand(w.hostSlice(u32).?, 7201 + vi * 7);
        const src = try buildV1VqmmSource(std.testing.allocator, vr.dt, vr.bits, 64, vr.k);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_vqmm", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, nb: qs.Tensor, y: qs.Tensor, n: u32, bits: u32 };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x, .w = w, .sc = sc, .bi = bi, .nb = n_buf, .y = y, .n = vr.n, .bits = vr.bits };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, vr.label, st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.sc, 2);
                try enc.setTensor(s.bi, 3);
                try enc.setTensor(s.nb, 4);
                try enc.setTensor(s.y, 5);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 1, s.n / 32, 1 }, .{ 256, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try qmm.vqmm_nax.encodeVqmmNaxM16(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_q = s.w,
                    .scales = s.sc,
                    .biases = s.bi,
                    .y_out = s.y,
                    .bits = s.bits,
                    .group_size = 64,
                });
            }
        }.f, &pb, .{ .initial_batch = 8 });
    }

    // 3. QMV NAX2 (Bonsai-27B: M=12, N=6144, K=5120, 2b G128 F16 HDQ=1)
    {
        try arena.reset();
        const x = try arena.allocTensor(&.{ 12, 5120 }, .float16);
        const w = try arena.allocTensor(&.{ 6144, 320 }, .uint32);
        const sc = try arena.allocTensor(&.{ 6144, 40 }, .float16);
        const bi = try arena.allocTensor(&.{ 6144, 40 }, .float16);
        const y = try arena.allocTensor(&.{ 12, 6144 }, .float16);
        fillF16Rand(x.hostSlice(u16).?, 7300, 0.5);
        fillTernary2b(w.hostSlice(u32).?, 7301);
        fillF16Pos(sc.hostSlice(u16).?, 7302, 0.005, 0.03);
        fillF16Rand(bi.hostSlice(u16).?, 7303, 0.05);
        const src = try buildV1Qmv2Source(std.testing.allocator, .float16, true);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_qmv2", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, y: qs.Tensor };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x, .w = w, .sc = sc, .bi = bi, .y = y };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "07. qmv_nax2_bonsai_m12_n6144_k5120", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                const dims = [3]i32{ 12, 6144, 5120 };
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.sc, 2);
                try enc.setTensor(s.bi, 3);
                try enc.setTensor(s.y, 4);
                try enc.setBytes(@ptrCast(&dims), @sizeOf(@TypeOf(dims)), 5);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 1, 6144 / 64, 1 }, .{ 128, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try qmm.qmv_nax2.encodeQmvNax2Narrow(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_q = s.w,
                    .scales = s.sc,
                    .biases = s.bi,
                    .y_out = s.y,
                    .half_dq = true,
                });
            }
        }.f, &pb, .{ .initial_batch = 8 });
    }

    // 4a-4c. QMM 2b INT8 Quant, Rotq, and Gemm (Bonsai-27B: M=512, N=6144, K=5120, F16 NEG)
    {
        try arena.reset();
        const x = try arena.allocTensor(&.{ 512, 5120 }, .float16);
        const signs = try arena.allocTensor(&.{5120}, .float32);
        const xq = try arena.allocTensor(&.{ 512, 5120 }, .int8);
        const as = try arena.allocTensor(&.{ 512, 40 }, .float32);
        const rs = try arena.allocTensor(&.{ 512, 40 }, .float32);
        const w = try arena.allocTensor(&.{ 6144, 320 }, .uint32);
        const sc_t = try arena.allocTensor(&.{ 40, 6144 }, .float16);
        const bi_t = try arena.allocTensor(&.{ 40, 6144 }, .float16);
        const y = try arena.allocTensor(&.{ 512, 6144 }, .float16);
        fillF16Rand(x.hostSlice(u16).?, 7400, 0.8);
        fillSigns(signs.hostSlice(f32).?, 7401);
        fillTernary2b(w.hostSlice(u32).?, 7402);
        fillF16Pos(sc_t.hostSlice(u16).?, 7403, 0.005, 0.02);
        fillF16Rand(bi_t.hostSlice(u16).?, 7404, 0.02);

        // 4a. Quant
        {
            const qsrc = try buildV1Q2i8QuantSource(std.testing.allocator, .float16);
            defer std.testing.allocator.free(qsrc);
            const pso_q = try compileV1(&ctx, "v1_q2i8_quant", qsrc);
            const QState = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, xq: qs.Tensor, as: qs.Tensor, rs: qs.Tensor };
            const qst = QState{ .ctx = &ctx, .pso = pso_q, .x = x, .xq = xq, .as = as, .rs = rs };
            const pb = [_]harness.ParityBuffer{
                harness.parityBuffer("xq", xq),
                harness.parityBuffer("as", as),
                harness.parityBuffer("rs", rs),
            };
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "08. qmm_2b_int8_quant_m512_k5120", qst, struct {
                fn f(s: QState, enc: *qs.Encoder) anyerror!void {
                    const x_shape = [2]i32{ 512, 5120 };
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.x, 0);
                    try enc.setTensor(s.xq, 1);
                    try enc.setTensor(s.as, 2);
                    try enc.setTensor(s.rs, 3);
                    try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 4);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 40, 512, 1 }, .{ 32, 1, 1 });
                }
            }.f, struct {
                fn f(s: QState, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.qmm_int8.encodeQmm2bInt8Quant(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .x_in = s.x,
                        .xq_out = s.xq,
                        .ascale_out = s.as,
                        .rsum_out = s.rs,
                    });
                }
            }.f, &pb, .{ .initial_batch = 16 });
        }

        // 4b. Rotq
        {
            const rsrc = try buildV1Q2i8RotqSource(std.testing.allocator, .float16);
            defer std.testing.allocator.free(rsrc);
            const pso_r = try compileV1(&ctx, "v1_q2i8_rotq", rsrc);
            const RState = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, signs: qs.Tensor, xq: qs.Tensor, as: qs.Tensor, rs: qs.Tensor };
            const rst = RState{ .ctx = &ctx, .pso = pso_r, .x = x, .signs = signs, .xq = xq, .as = as, .rs = rs };
            const pb = [_]harness.ParityBuffer{
                harness.parityBuffer("xq", xq),
                harness.parityBuffer("as", as),
                harness.parityBuffer("rs", rs),
            };
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "09. qmm_2b_int8_rotq_m512_k5120", rst, struct {
                fn f(s: RState, enc: *qs.Encoder) anyerror!void {
                    const x_shape = [2]i32{ 512, 5120 };
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.x, 0);
                    try enc.setTensor(s.signs, 1);
                    try enc.setTensor(s.xq, 2);
                    try enc.setTensor(s.as, 3);
                    try enc.setTensor(s.rs, 4);
                    try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 5);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 5, 512, 1 }, .{ 128, 1, 1 });
                }
            }.f, struct {
                fn f(s: RState, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.qmm_int8.encodeQmm2bInt8Rotq(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .x_in = s.x,
                        .signs = s.signs,
                        .xq_out = s.xq,
                        .ascale_out = s.as,
                        .rsum_out = s.rs,
                    });
                }
            }.f, &pb, .{ .initial_batch = 16 });
        }

        // 4c. Gemm
        {
            const gsrc = try buildV1Q2i8GemmSource(std.testing.allocator, .float16, .float16, 512, true, true);
            defer std.testing.allocator.free(gsrc);
            const pso_g = try compileV1(&ctx, "v1_q2i8_gemm", gsrc);
            const GState = struct { ctx: *qs.Context, pso: qs.Pipeline, xq: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, bi: qs.Tensor, as: qs.Tensor, rs: qs.Tensor, y: qs.Tensor };
            const gst = GState{ .ctx = &ctx, .pso = pso_g, .xq = xq, .w = w, .sc = sc_t, .bi = bi_t, .as = as, .rs = rs, .y = y };
            const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "10. qmm_2b_int8_gemm_m512_n6144_k5120", gst, struct {
                fn f(s: GState, enc: *qs.Encoder) anyerror!void {
                    const dims = [3]i32{ 512, 6144, 5120 };
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.xq, 0);
                    try enc.setTensor(s.w, 1);
                    try enc.setTensor(s.sc, 2);
                    try enc.setTensor(s.bi, 3);
                    try enc.setTensor(s.as, 4);
                    try enc.setTensor(s.rs, 5);
                    try enc.setTensor(s.y, 6);
                    try enc.setBytes(@ptrCast(&dims), @sizeOf(@TypeOf(dims)), 7);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 6144 / 128, 512 / 32, 1 }, .{ 128, 1, 1 });
                }
            }.f, struct {
                fn f(s: GState, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.qmm_int8.encodeQmm2bInt8Gemm(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .xq_in = s.xq,
                        .w_q = s.w,
                        .scales_t = s.sc,
                        .biases_t = s.bi,
                        .ascale_in = s.as,
                        .rsum_in = s.rs,
                        .y_out = s.y,
                        .bneg = true,
                    });
                }
            }.f, &pb, .{ .initial_batch = 4 });
        }
    }

    // 5a. Lane QMM Narrow GDN joined projection (M=16, N=16480, K=1024, Q4-G64, tiled narrow)
    {
        try arena.reset();
        const n: u32 = 16480;
        const k: u32 = 1024;
        const kw = (k * 4) / 32;
        const kg = k / 64;
        const x16 = try arena.allocTensor(&.{ 16, k }, .bfloat16);
        const w_tiled = try arena.allocTensor(&.{ n, kw }, .uint32);
        const st_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const bt_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        const y16 = try arena.allocTensor(&.{ 16, n }, .bfloat16);
        mdims.hostSlice(i32).?[0] = 16;
        fillBf16Rand(x16.hostSlice(u16).?, 7480, 0.5);
        fillU32Rand(w_tiled.hostSlice(u32).?, 7481);
        fillBf16Pos(st_t.hostSlice(u16).?, 7482, 0.005, 0.03);
        fillBf16Rand(bt_t.hostSlice(u16).?, 7483, 0.05);
        const sk = qmm.lane_qmm.splitK(n, k);
        const src = try buildV1LaneNarrowSource(std.testing.allocator, 4, true, 1, k, n, 64, sk, n, 0);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_lane_narrow", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, st: qs.Tensor, bt: qs.Tensor, md: qs.Tensor, y: qs.Tensor, sk: u32 };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x16, .w = w_tiled, .st = st_t, .bt = bt_t, .md = mdims, .y = y16, .sk = sk };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y16)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "11. lane_qmm_narrow_gdn_m16_n16480_k1024", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.st, 2);
                try enc.setTensor(s.bt, 3);
                try enc.setTensor(s.md, 4);
                try enc.setTensor(s.y, 5);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 16480 / 32, 1, 1 }, .{ 32 * s.sk, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try qmm.lane_qmm.encodeLaneQmmTiled(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_q = s.w,
                    .st_in = s.st,
                    .bt_in = s.bt,
                    .y_out = s.y,
                    .bits = 4,
                    .n_tot = 16480,
                    .r0 = 0,
                    .nt = 32,
                });
            }
        }.f, &pb, .{ .initial_batch = 8 });
    }

    // 5b. Lane QMM Tiled Coop (M=16, N=5120, K=1024, Q4-G64)
    {
        try arena.reset();
        const n: u32 = 5120;
        const k: u32 = 1024;
        const kw = (k * 4) / 32;
        const kg = k / 64;
        const x16 = try arena.allocTensor(&.{ 16, k }, .bfloat16);
        const w_tiled = try arena.allocTensor(&.{ n, kw }, .uint32);
        const st_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const bt_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        const y16 = try arena.allocTensor(&.{ 16, n }, .bfloat16);
        mdims.hostSlice(i32).?[0] = 16;
        fillBf16Rand(x16.hostSlice(u16).?, 7500, 0.5);
        fillU32Rand(w_tiled.hostSlice(u32).?, 7501);
        fillBf16Pos(st_t.hostSlice(u16).?, 7502, 0.005, 0.03);
        fillBf16Rand(bt_t.hostSlice(u16).?, 7503, 0.05);
        const sk = qmm.lane_qmm.splitK(n, k);
        const src = try buildV1LaneCoopSource(std.testing.allocator, true, 1, k, n, 64, sk, n, 0);
        defer std.testing.allocator.free(src);
        const pso_v1 = try compileV1(&ctx, "v1_lane_coop", src);
        const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, st: qs.Tensor, bt: qs.Tensor, md: qs.Tensor, y: qs.Tensor, sk: u32 };
        const st = State{ .ctx = &ctx, .pso = pso_v1, .x = x16, .w = w_tiled, .st = st_t, .bt = bt_t, .md = mdims, .y = y16, .sk = sk };
        const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y16)};
        _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "12. lane_qmm_coop_m16_n5120_k1024_q4", st, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                try enc.setTensor(s.x, 0);
                try enc.setTensor(s.w, 1);
                try enc.setTensor(s.st, 2);
                try enc.setTensor(s.bt, 3);
                try enc.setTensor(s.md, 4);
                try enc.setTensor(s.y, 5);
                try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 5120 / 64, 1, 1 }, .{ 64 * s.sk, 1, 1 });
            }
        }.f, struct {
            fn f(s: State, enc: *qs.Encoder) anyerror!void {
                _ = try qmm.lane_qmm.encodeLaneQmmTiled(s.ctx.dev, &s.ctx.pipelines, enc, .{
                    .x_in = s.x,
                    .w_q = s.w,
                    .st_in = s.st,
                    .bt_in = s.bt,
                    .y_out = s.y,
                    .bits = 4,
                    .n_tot = 5120,
                    .r0 = 0,
                    .nt = 64,
                });
            }
        }.f, &pb, .{ .initial_batch = 8 });
    }

    // 5c-5e. Lane QMM Tiled Prefill, Int8 Quant, and Int8 Prefill (M=256, N=5120, K=1024, Q4-G64)
    {
        try arena.reset();
        const m: u32 = 256;
        const n: u32 = 5120;
        const k: u32 = 1024;
        const kw = (k * 4) / 32;
        const kg = k / 64;
        const x = try arena.allocTensor(&.{ m, k }, .bfloat16);
        const xq = try arena.allocTensor(&.{ m, k }, .int8);
        const xs = try arena.allocTensor(&.{ m, 2 * kg }, .float32);
        const w_tiled = try arena.allocTensor(&.{ n, kw }, .uint32);
        const st_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const bt_t = try arena.allocTensor(&.{ kg / 2, n, 2 }, .bfloat16);
        const mdims = try arena.allocTensor(&.{1}, .int32);
        const y = try arena.allocTensor(&.{ m, n }, .bfloat16);
        mdims.hostSlice(i32).?[0] = m;
        fillBf16Rand(x.hostSlice(u16).?, 7550, 0.8);
        fillU32Rand(w_tiled.hostSlice(u32).?, 7551);
        fillBf16Pos(st_t.hostSlice(u16).?, 7552, 0.005, 0.03);
        fillBf16Rand(bt_t.hostSlice(u16).?, 7553, 0.05);

        // 5c. Tiled Prefill
        {
            const psrc = try buildV1LanePrefillSource(std.testing.allocator, sh, 4, 64, k, n, n, 0, 64);
            defer std.testing.allocator.free(psrc);
            const pso_p = try compileV1(&ctx, "v1_lane_prefill", psrc);
            const State = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, w: qs.Tensor, st: qs.Tensor, bt: qs.Tensor, md: qs.Tensor, y: qs.Tensor };
            const st = State{ .ctx = &ctx, .pso = pso_p, .x = x, .w = w_tiled, .st = st_t, .bt = bt_t, .md = mdims, .y = y };
            const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "13. lane_qmm_prefill_m256_n5120_k1024", st, struct {
                fn f(s: State, enc: *qs.Encoder) anyerror!void {
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.x, 0);
                    try enc.setTensor(s.w, 1);
                    try enc.setTensor(s.st, 2);
                    try enc.setTensor(s.bt, 3);
                    try enc.setTensor(s.md, 4);
                    try enc.setTensor(s.y, 5);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 5120 / 64, 256 / 64, 1 }, .{ 128, 1, 1 });
                }
            }.f, struct {
                fn f(s: State, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.lane_qmm.encodeLaneQmmTiledPrefill(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .x_in = s.x,
                        .w_q = s.w,
                        .st_in = s.st,
                        .bt_in = s.bt,
                        .y_out = s.y,
                        .bits = 4,
                        .n_tot = 5120,
                        .r0 = 0,
                        .nt = 64,
                    });
                }
            }.f, &pb, .{ .initial_batch = 4 });
        }

        // 5d. Lane Int8 Quant
        {
            const qsrc = try buildV1LaneI8QuantSource(std.testing.allocator, 4, k);
            defer std.testing.allocator.free(qsrc);
            const pso_q = try compileV1(&ctx, "v1_lane_i8_quant", qsrc);
            const tx: u32 = (((k / 8) + 31) / 32) * 32;
            const tg_x: u32 = @min(tx, 256);
            const QState = struct { ctx: *qs.Context, pso: qs.Pipeline, x: qs.Tensor, xq: qs.Tensor, xs: qs.Tensor, tx: u32, tg_x: u32 };
            const qst = QState{ .ctx = &ctx, .pso = pso_q, .x = x, .xq = xq, .xs = xs, .tx = tx, .tg_x = tg_x };
            const pb = [_]harness.ParityBuffer{
                harness.parityBuffer("xq", xq),
                harness.parityBuffer("xs", xs),
            };
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "14. lane_qmm_i8_quant_m256_k1024_q4", qst, struct {
                fn f(s: QState, enc: *qs.Encoder) anyerror!void {
                    const x_shape = [2]i32{ 256, 1024 };
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.x, 0);
                    try enc.setTensor(s.xq, 1);
                    try enc.setTensor(s.xs, 2);
                    try enc.setBytes(@ptrCast(&x_shape), @sizeOf(@TypeOf(x_shape)), 3);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ s.tx / s.tg_x, 256, 1 }, .{ s.tg_x, 1, 1 });
                }
            }.f, struct {
                fn f(s: QState, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.lane_qmm.encodeLaneQmmInt8Quant(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .x_in = s.x,
                        .xq_out = s.xq,
                        .xs_out = s.xs,
                        .bits = 4,
                    });
                }
            }.f, &pb, .{ .initial_batch = 16 });
        }

        // 5e. Lane Int8 Prefill
        {
            const isrc = try buildV1LaneI8GemmSource(std.testing.allocator, sh, 4, k, n, n, 0, 64);
            defer std.testing.allocator.free(isrc);
            const pso_i = try compileV1(&ctx, "v1_lane_i8_gemm", isrc);
            const IState = struct { ctx: *qs.Context, pso: qs.Pipeline, xq: qs.Tensor, xs: qs.Tensor, w: qs.Tensor, st: qs.Tensor, bt: qs.Tensor, md: qs.Tensor, y: qs.Tensor };
            const ist = IState{ .ctx = &ctx, .pso = pso_i, .xq = xq, .xs = xs, .w = w_tiled, .st = st_t, .bt = bt_t, .md = mdims, .y = y };
            const pb = [_]harness.ParityBuffer{harness.parityBuffer("y", y)};
            _ = try harness.runStandardSpeedRow(std.testing.allocator, &pkg_b_gate, &ctx, "15. lane_qmm_i8_prefill_m256_n5120_k1024", ist, struct {
                fn f(s: IState, enc: *qs.Encoder) anyerror!void {
                    try enc.bindPipeline(.{ .dispatch_ticket_kernels = null }, s.pso);
                    try enc.setTensor(s.xq, 0);
                    try enc.setTensor(s.xs, 1);
                    try enc.setTensor(s.w, 2);
                    try enc.setTensor(s.st, 3);
                    try enc.setTensor(s.bt, 4);
                    try enc.setTensor(s.md, 5);
                    try enc.setTensor(s.y, 6);
                    try enc.launchThreadgroups(.{ .dispatch_ticket_kernels = null }, .{ 5120 / 64, 256 / 64, 1 }, .{ 128, 1, 1 });
                }
            }.f, struct {
                fn f(s: IState, enc: *qs.Encoder) anyerror!void {
                    _ = try qmm.lane_qmm.encodeLaneQmmInt8Prefill(s.ctx.dev, &s.ctx.pipelines, enc, .{
                        .xq_in = s.xq,
                        .xs_in = s.xs,
                        .w_q = s.w,
                        .st_in = s.st,
                        .bt_in = s.bt,
                        .y_out = s.y,
                        .bits = 4,
                        .n_tot = 5120,
                        .r0 = 0,
                        .nt = 64,
                    });
                }
            }.f, &pb, .{ .initial_batch = 4 });
        }
    }

    try pkg_b_gate.finish(15, "pkg_b_15rows");
    try harness.doneSpeedGate();
    speed_done = true;
}
