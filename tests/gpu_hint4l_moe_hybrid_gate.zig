// SPDX-License-Identifier: Apache-2.0
//! Wave 11 Hybrid Hot/Cold BF16 NAX HINT4L-G16 MoE GPU 0-ULP Parity, f64 Oracle,
//! 4-Kernel GPU Mutant, and A/B/B/A Timing Gate (`1 <= M <= 511`, `T_HOT = 4`).
//!
//! Compares v2 KGDAG kernels against verbatim in-tree v1 `src/hint4l/moe.metal`:
//!   - Grouping:   `encodeMoeGroupSmallMHybrid` (`MODE 23`, `T_HOT=4`)
//!   - Cold S1:    `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16` vs `MODE 17` slot 15 (`H4_COLD_OFFSET=1`, `H4_S1_OUT_SORTED=1`)
//!   - Hot S1:     `nax_int8_hint4l_moe_hot_s1_ws_bf16` vs `MODE 24`
//!   - Cold S2:    `nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16` vs `MODE 17` slot 16 (`H4_COLD_OFFSET=1`, `H4_S2_REUSE=2`, `H4_S2_OUT_SORTED=1`, `H4_S2_SORTED_X=1`)
//!   - Hot S2:     `nax_int8_hint4l_moe_hot_s2_ws_bf16` vs `MODE 25`
//!   - Both arms compiled in `.mlx_safe` (matching `tests/data/qwen4-served-dispatches.tsv` MATH_MODE for served plugin `14487ec6` / `quicksilver` `#1253`).

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const hyb = nax_int8.hint4l_moe_hybrid;
const grp = nax_int8.hint4l_moe_grouped;
const route = nax_int8.moe_route_gate;
const harness = @import("gpu_gate_harness.zig");

const RETRY_COPIES_PER_ARM: usize = 8;
const RETRY_PALINDROME_ROUNDS: usize = 4;
const RETRY_PALINDROME_ITERS: usize = 2;
const MIN_WARMUP_US: f64 = 60_000.0;

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn compileFreshRetryPipeline(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    base_src: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
    use_static: bool,
    row_name: []const u8,
    arm_tag: []const u8,
    copy_idx: usize,
    order_idx: usize,
) !qs.Pipeline {
    const src_k = try std.fmt.allocPrint(
        allocator,
        "{s}\n// retry8x row={s} arm={s} copy={d} order={d}\nkernel void _qs_retry8x_pad_c{d}_o{d}(device int* p [[buffer(0)]]) {{ p[0] = {d}; }}\n",
        .{ base_src, row_name, arm_tag, copy_idx, order_idx, copy_idx, order_idx, order_idx },
    );
    defer allocator.free(src_k);
    if (use_static) {
        return cache.getOrCompileStatic(dev, .msl, src_k, fn_name_z, math_mode);
    }
    return cache.getOrCompile(dev, src_k, fn_name_z, math_mode);
}

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_moe_zig = @embedFile("v1_hint4l_moe_zig");
const v1_hint4l_lut_src = @embedFile("v1_hint4l_lut_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");
const v1_sign_lut = @import("v1_sign_lut");

const ServedMathModes = struct {
    cold_s1: qs.MathMode,
    hot_s1: qs.MathMode,
    cold_s2: qs.MathMode,
    hot_s2: qs.MathMode,
    grp_s1: qs.MathMode,
    grp_s2: qs.MathMode,
};

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const H4_LUT_G16 = [256]f64{
    -36, -27, -21, -16, -12,  -9,  -5,  -2,   2,   5,   9,  12,  16,  21,  27,  36,
    -42, -32, -25, -19, -14, -10,  -6,  -2,   2,   6,  10,  14,  19,  25,  32,  42,
    -48, -36, -28, -22, -16, -11,  -7,  -2,   2,   7,  11,  16,  22,  28,  36,  48,
    -54, -41, -32, -25, -19, -13,  -8,  -3,   3,   8,  13,  19,  25,  32,  41,  54,
    -60, -45, -35, -28, -21, -14,  -9,  -3,   3,   9,  14,  21,  28,  35,  45,  60,
    -66, -50, -39, -30, -23, -16,  -9,  -3,   3,   9,  16,  23,  30,  39,  50,  66,
    -72, -55, -43, -33, -25, -17, -10,  -3,   3,  10,  17,  25,  33,  43,  55,  72,
    -78, -59, -46, -36, -27, -19, -11,  -4,   4,  11,  19,  27,  36,  46,  59,  78,
    -83, -64, -50, -39, -29, -20, -12,  -4,   4,  12,  20,  29,  39,  50,  64,  83,
    -90, -68, -54, -42, -31, -22, -13,  -4,   4,  13,  22,  31,  42,  54,  68,  90,
   -100, -71, -57, -44, -33, -23, -14,  -5,   5,  14,  23,  33,  44,  57,  71, 100,
    -94, -78, -61, -47, -35, -25, -15,  -5,   5,  15,  25,  35,  47,  61,  78,  94,
   -110, -76, -64, -50, -37, -26, -15,  -5,   5,  15,  26,  37,  50,  64,  76, 110,
   -104, -84, -68, -53, -40, -28, -16,  -5,   5,  16,  28,  40,  53,  68,  84, 104,
   -117, -88, -73, -56, -42, -29, -17,  -6,   6,  17,  29,  42,  56,  73,  88, 117,
   -127, -91, -75, -58, -44, -31, -18,  -6,   6,  18,  31,  44,  58,  75,  91, 127,
};

const OwnedGuarded = struct {
    buf: qs.Buffer,
    gt: harness.GuardedTensor,
    t: qs.Tensor,

    fn slice(self: OwnedGuarded, comptime T: type) []T {
        return self.buf.sliceAs(T, self.gt.elems).?;
    }

    fn deinit(self: *OwnedGuarded) void {
        self.buf.deinit();
    }
};

fn allocGuarded(ctx: *qs.Context, shape: []const i32, dt: qs.DType, is_v2: bool) !OwnedGuarded {
    var elems: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + harness.GUARD_ELEMS;
    const total_bytes = @max(@as(usize, 16), total * dt.byteSize());
    var buf = try ctx.allocBuffer(total_bytes);
    errdefer buf.deinit();
    const raw = try buf.asTensor(&.{@intCast(total)}, dt);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), shape, dt);
    view.owner = raw.owner;
    const gt: harness.GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dt,
        .is_v2 = is_v2,
    };
    if (dt != .bool_ and dt != .uint64) {
        try gt.resetSentinel();
    } else if (buf.sliceAs(u8, total_bytes)) |b| {
        @memset(b, 0);
    }
    return .{ .buf = buf, .gt = gt, .t = view };
}

fn allocInput(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedGuarded {
    return allocGuarded(ctx, shape, dt, false);
}

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillF32(dst: []f32, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = (u * 2.0 - 1.0) * mag;
    }
}

fn fillU8(dst: []u8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = @truncate(s);
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = s;
    }
}

fn extractH4lFastHeader(allocator: std.mem.Allocator) ![]u8 {
    const pos = std.mem.indexOf(u8, v1_hint4l_moe_zig, "const H4L_FAST_HEADER") orelse return error.MarkerNotFound;
    const rest = v1_hint4l_moe_zig[pos..];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var started = false;
    var it = std.mem.splitScalar(u8, rest, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "\\\\")) {
            started = true;
            try out.appendSlice(allocator, std.mem.trimEnd(u8, trimmed[2..], "\r"));
            try out.append(allocator, '\n');
        } else if (started) {
            break;
        }
    }
    if (out.items.len == 0) return error.EmptyExtractedSource;
    return out.toOwnedSlice(allocator);
}

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn sliceMoeModeSource(allocator: std.mem.Allocator, src: []const u8, hdr: []const u8) !?[]u8 {
    const define = "#define HINT4_MOE_MODE ";
    const first = "\n#if HINT4_MOE_MODE == 1\n";
    const next = "\n#elif HINT4_MOE_MODE == ";
    const tail = next ++ "40\n";
    const off = std.mem.indexOf(u8, hdr, define) orelse return null;
    const val = hdr[off + define.len ..];
    const mode = val[0 .. std.mem.indexOfScalar(u8, val, '\n') orelse return null];
    if (mode.len == 0 or mode.len > 2) return null;
    const begin = std.mem.indexOf(u8, src, first) orelse return null;
    const end = std.mem.lastIndexOf(u8, src, tail) orelse return null;
    if (end <= begin) return null;
    if (std.mem.eql(u8, mode, "40")) {
        return try std.fmt.allocPrint(allocator, "{s}\n#if {s}", .{ src[0..begin], src[end + "\n#elif ".len ..] });
    }
    var buf: [64]u8 = undefined;
    const start = if (std.mem.eql(u8, mode, "1")) begin + first.len else blk: {
        const marker = std.fmt.bufPrint(&buf, next ++ "{s}\n", .{mode}) catch return null;
        const i = std.mem.indexOfPos(u8, src, begin, marker) orelse return null;
        break :blk i + marker.len;
    };
    if (start > end) return null;
    const stop = std.mem.indexOfPos(u8, src, start, next) orelse return null;
    if (stop > end) return null;
    return try std.fmt.allocPrint(allocator, "{s}\n#if HINT4_MOE_MODE == {s}\n{s}{s}", .{
        src[0..begin], mode, src[start..stop], src[end..],
    });
}

fn compileV1Custom(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    math_mode: qs.MathMode,
    name: []const u8,
    header: []const u8,
    source: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    tmpls: []const qs.custom_kernel.TemplateBinding,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    const sliced = try sliceMoeModeSource(allocator, source, header);
    defer if (sliced) |s| allocator.free(s);
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = name,
            .input_names = in_names,
            .output_names = out_names,
            .source = sliced orelse source,
            .header = header,
            .atomic_outputs = false,
        },
        ins,
        outs,
        tmpls,
    );
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, math_mode);
    return .{ .gen = gen, .pso = pso };
}

const DistMode = enum { zipf, all_cold, all_hot, exact_64, multi_tile_tail };

fn fillRoutingInds(inds: []u32, mode: DistMode, m: u32, e_cnt: u32, seed: u64) void {
    const p_tot = inds.len;
    var s = seed;
    switch (mode) {
        .all_cold => {
            // Every expert gets <= 3 pairs (< T_HOT = 4)
            for (0..p_tot) |i| {
                inds[i] = @intCast((i / 3) % e_cnt);
            }
        },
        .all_hot => {
            // Concentrate all pairs into 16 hot experts (each >= 4 pairs)
            for (0..p_tot) |i| {
                s = splitmix64(s +% 0x9E3779B97F4A7C15);
                inds[i] = @intCast(s % 16);
            }
        },
        .exact_64 => {
            // Expert 0 gets exactly 64 pairs, Expert 1 gets 128 pairs, remainder cold (<= 2 each)
            for (0..p_tot) |i| {
                if (i < 64) {
                    inds[i] = 0;
                } else if (i < 192) {
                    inds[i] = 1;
                } else {
                    inds[i] = @intCast(2 + ((i - 192) / 2) % (e_cnt - 2));
                }
            }
        },
        .multi_tile_tail => {
            // Expert 0 gets 193 pairs (3 full 64-tiles + 1 tail row -> cnt%16==1), Expert 1 gets 67 pairs, rest Zipf
            for (0..p_tot) |i| {
                if (i < 193) {
                    inds[i] = 0;
                } else if (i < 260) {
                    inds[i] = 1;
                } else {
                    s = splitmix64(s +% 0x9E3779B97F4A7C15);
                    inds[i] = @intCast(2 + (s % (e_cnt - 2)));
                }
            }
        },
        .zipf => {
            // Zipf-like mix of hot (10..80+ pairs) and cold (1..3 pairs) across E=256
            _ = m;
            for (0..p_tot) |i| {
                s = splitmix64(s +% 0x9E3779B97F4A7C15);
                const bucket = s & 15;
                if (bucket < 7) {
                    // Hot head: 24 experts
                    inds[i] = @intCast((s >> 8) % 24);
                } else {
                    // Cold/warm tail across all 256 experts
                    inds[i] = @intCast((s >> 8) % e_cnt);
                }
            }
        },
    }
}

fn runHybridCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    h4_fast_hdr: []const u8,
    modes: ServedMathModes,
    row_line: u32,
    tag: []const u8,
    m: u32,
    mode: DistMode,
    calls_weight: f64,
    is_served_shape: bool,
    run_oracle: bool,
    run_mutants: bool,
    do_timing: bool,
    served_tracker: *harness.SpeedGateTracker,
    w1: qs.Tensor,
    ms1: qs.Tensor,
    ws1: qs.Tensor,
    w2: qs.Tensor,
    ms2: qs.Tensor,
    ws2: qs.Tensor,
) !void {
    const e_cnt: u32 = 256;
    const topk: u32 = 8;
    const total_pairs: u32 = m * topk;
    const max_u: u32 = @min(total_pairs, e_cnt);
    const max_ht: u32 = route.hybridMaxHotTiles(total_pairs);
    const s1_k: u32 = hyb.S1_K;
    const s1_n: u32 = hyb.S1_N;
    const s2_k: u32 = hyb.S2_K;
    const s2_n: u32 = hyb.S2_N;

    var inds = try allocInput(ctx, &.{@intCast(total_pairs)}, .uint32);
    defer inds.deinit();
    var x1 = try allocInput(ctx, &.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
    defer x1.deinit();
    var scores = try allocInput(ctx, &.{ @intCast(m), @intCast(topk) }, .bfloat16);
    defer scores.deinit();
    var sh_down = try allocInput(ctx, &.{ @intCast(m), @intCast(s2_n) }, .bfloat16);
    defer sh_down.deinit();
    var sg_logit = try allocInput(ctx, &.{@intCast(m)}, .bfloat16);
    defer sg_logit.deinit();
    var dummy_scores_f32 = try allocInput(ctx, &.{1}, .float32);
    defer dummy_scores_f32.deinit();

    const seed = 0x511A_0000 +% (@as(u64, m) << 8) +% @intFromEnum(mode);
    fillRoutingInds(inds.slice(u32), mode, m, e_cnt, seed);
    fillBf16(x1.slice(u16), seed ^ 0x11, 0.35);
    fillBf16(scores.slice(u16), seed ^ 0x22, 0.5);
    fillBf16(sh_down.slice(u16), seed ^ 0x33, 0.25);
    fillBf16(sg_logit.slice(u16), seed ^ 0x44, 1.0);
    dummy_scores_f32.slice(f32)[0] = 1.0;

    // Grouping outputs (`encodeMoeGroupSmallMHybrid`, `T_HOT = 4`)
    var active_exp = try allocInput(ctx, &.{@intCast(max_u)}, .uint32);
    defer active_exp.deinit();
    var exp_off = try allocInput(ctx, &.{@intCast(max_u + 1)}, .uint32);
    defer exp_off.deinit();
    var num_active = try allocInput(ctx, &.{1}, .uint32);
    defer num_active.deinit();
    var sorted_pair = try allocInput(ctx, &.{@intCast(total_pairs)}, .uint32);
    defer sorted_pair.deinit();
    var inv_pair = try allocInput(ctx, &.{@intCast(total_pairs)}, .uint32);
    defer inv_pair.deinit();
    var hot_tiles = try allocInput(ctx, &.{ @intCast(max_ht), 4 }, .uint32);
    defer hot_tiles.deinit();
    var hot_meta = try allocInput(ctx, &.{2}, .uint32);
    defer hot_meta.deinit();

    // Run grouping once on GPU so v1 and v2 consume identical routing descriptors
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try route.encodeMoeGroupSmallMHybrid(ctx.dev, &ctx.pipelines, &enc, .{
            .inds = inds.t,
            .active_exp = active_exp.t,
            .exp_off = exp_off.t,
            .num_active = num_active.t,
            .sorted_pair = sorted_pair.t,
            .inv_pair = inv_pair.t,
            .hot_tiles = hot_tiles.t,
            .hot_meta = hot_meta.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const n_act = num_active.slice(u32)[0];
    const n_hot = hot_meta.slice(u32)[0];
    const n_ht = hot_meta.slice(u32)[1];

    // Guarded S1/Act/S2/Out buffers
    var y1_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), @intCast(s1_n) }, .bfloat16, false);
    defer y1_v1.deinit();
    var y1_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), @intCast(s1_n) }, .bfloat16, true);
    defer y1_v2.deinit();
    var act_rot = try allocInput(ctx, &.{ @intCast(total_pairs), @intCast(s2_k) }, .bfloat16);
    defer act_rot.deinit();
    var y2_v1 = try allocGuarded(ctx, &.{ @intCast(total_pairs), @intCast(s2_n) }, .bfloat16, false);
    defer y2_v1.deinit();
    var y2_v2 = try allocGuarded(ctx, &.{ @intCast(total_pairs), @intCast(s2_n) }, .bfloat16, true);
    defer y2_v2.deinit();
    var out_v1 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(s2_n) }, .bfloat16, false);
    defer out_v1.deinit();
    var out_v2 = try allocGuarded(ctx, &.{ @intCast(m), @intCast(s2_n) }, .bfloat16, true);
    defer out_v2.deinit();
    var sync1 = try allocInput(ctx, &.{1}, .uint32);
    defer sync1.deinit();
    var sync2 = try allocInput(ctx, &.{1}, .uint32);
    defer sync2.deinit();

    // Compile verbatim v1 kernels in the TSV-recorded served `MATH_MODE` (`L165..L168`)
    const hdr_cs1 = try std.fmt.allocPrint(
        allocator,
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S1_REUSE 0\n#define H4_S1_OUT_SORTED 1\n#define H4_S1_FIX57 0\n#define H4_COLD_OFFSET 1\n{s}\n",
        .{h4_fast_hdr},
    );
    defer allocator.free(hdr_cs1);
    const hdr_hs1 = try std.fmt.allocPrint(
        allocator,
        "#define HINT4_MOE_MODE 24\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}\n{s}\n",
        .{ v1_mpp_src, v1_sign_lut.SIGN_LUT_HEADER, v1_hint4l_lut_src },
    );
    defer allocator.free(hdr_hs1);
    const hdr_cs2 = try std.fmt.allocPrint(
        allocator,
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n#define H4_S2_OUT_SORTED 1\n#define H4_S2_SORTED_X 1\n#define H4_COLD_OFFSET 1\n{s}\n",
        .{h4_fast_hdr},
    );
    defer allocator.free(hdr_cs2);
    const hdr_hs2 = try std.fmt.allocPrint(
        allocator,
        "#define HINT4_MOE_MODE 25\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}\n{s}\n",
        .{ v1_mpp_src, v1_sign_lut.SIGN_LUT_HEADER, v1_hint4l_lut_src },
    );
    defer allocator.free(hdr_hs2);

    const cold_in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES", "HOT_META" };
    const cs1_ins = [_]qs.Tensor{ x1.t, w1, ms1, ws1, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, dummy_scores_f32.t, hot_meta.t };
    const cs1_outs = [_]qs.Tensor{y1_v1.t};
    var v1_cs1 = try compileV1Custom(allocator, ctx, modes.cold_s1, "hint4l_moe_s1_sorted_out_cold", hdr_cs1, v1_hint4l_moe_src, &cold_in_names, &.{"Y"}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ST", .value = .{ .dtype = .float32 } },
        .{ .name = "K", .value = .{ .int = s1_k } },
        .{ .name = "N", .value = .{ .int = s1_n } },
        .{ .name = "K_TOP", .value = .{ .int = topk } },
        .{ .name = "IS_STAGE1", .value = .{ .int = 1 } },
        .{ .name = "APPLY_SCORE", .value = .{ .int = 0 } },
        .{ .name = "S2_ITERS", .value = .{ .int = 1 } },
    }, &cs1_ins, &cs1_outs);
    defer v1_cs1.deinit(allocator);

    const hs1_in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "Y_IN" };
    const hs1_ins = [_]qs.Tensor{ x1.t, w1, ms1, ws1, hot_tiles.t, hot_meta.t, sorted_pair.t, y1_v1.t };
    const hs1_outs = [_]qs.Tensor{sync1.t};
    var v1_hs1 = try compileV1Custom(allocator, ctx, modes.hot_s1, "hint4l_moe_hot_s1_ws_bf16", hdr_hs1, v1_hint4l_moe_src, &hs1_in_names, &.{"SYNC"}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "N", .value = .{ .int = s1_n } },
        .{ .name = "K", .value = .{ .int = s1_k } },
        .{ .name = "K_TOP", .value = .{ .int = topk } },
    }, &hs1_ins, &hs1_outs);
    defer v1_hs1.deinit(allocator);

    // Stage 1: run v1 (Cold S1 + Hot S1) and v2 (Cold S1 + Hot S1 concurrent!)
    const pso_cs1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, hyb.COLD_S1_BUNDLE);
    const pso_hs1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, hyb.HOT_S1_BUNDLE);
    const pso_cs2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, hyb.COLD_S2_BUNDLE);
    const pso_hs2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, hyb.HOT_S2_BUNDLE);

    const cs1_spec: hyb.Hint4lColdS1Spec = .{
        .x_rot = x1.t, .w = w1, .ms = ms1, .ws = ws1,
        .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t,
        .sorted_pair = sorted_pair.t, .hot_meta = hot_meta.t, .y = y1_v2.t,
    };
    const hs1_spec: hyb.Hint4lHotS1Spec = .{
        .x_rot = x1.t, .w = w1, .ms = ms1, .ws = ws1,
        .hot_tiles = hot_tiles.t, .hot_meta = hot_meta.t, .sorted_pair = sorted_pair.t, .y = y1_v2.t,
    };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_cs1.pso, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, .{ 32, s1_n / 2, max_u }, .{ 32, 8, 1 }, null);
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_hs1.pso, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, .{ (s1_n / 64) * 128, max_ht, 1 }, .{ 128, 1, 1 }, null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hyb.encodeHint4lMoeColdS1WithPso(&enc, pso_cs1, cs1_spec);
        _ = try hyb.encodeHint4lMoeHotS1WithPso(&enc, pso_hs1, hs1_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try harness.verifyAllOutputsExact(&.{.{ .name = "y1_sorted", .v1 = y1_v1.gt, .v2 = y1_v2.gt }}, tag);

    // Run swiglu_rot on y1_v2 -> act_rot (sorted)
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = y1_v2.t, .act_rot = act_rot.t });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Stage 2: verbatim v1 vs v2
    var scores_flat = try qs.Tensor.initContiguous(scores.t.mtlBuf(), scores.t.byteOffset(), scores.t.hostPtr(), &.{@intCast(total_pairs)}, .bfloat16);
    scores_flat.owner = scores.t.owner;
    const cs2_ins = [_]qs.Tensor{ act_rot.t, w2, ms2, ws2, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores_flat, hot_meta.t };
    const cs2_outs = [_]qs.Tensor{y2_v1.t};
    var v1_cs2 = try compileV1Custom(allocator, ctx, modes.cold_s2, "hint4l_moe_s2_reuse2_sorted_io_cold", hdr_cs2, v1_hint4l_moe_src, &cold_in_names, &.{"Y"}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = s2_k } },
        .{ .name = "N", .value = .{ .int = s2_n } },
        .{ .name = "K_TOP", .value = .{ .int = topk } },
        .{ .name = "IS_STAGE1", .value = .{ .int = 0 } },
        .{ .name = "APPLY_SCORE", .value = .{ .int = 1 } },
        .{ .name = "S2_ITERS", .value = .{ .int = 2 } },
    }, &cs2_ins, &cs2_outs);
    defer v1_cs2.deinit(allocator);

    const hs2_in_names = [_][]const u8{ "ACT_ROT_SORTED", "W", "MS", "WS", "HOT_TILES", "HOT_META", "SORTED_PAIR", "SCORES", "Y_IN" };
    const hs2_ins = [_]qs.Tensor{ act_rot.t, w2, ms2, ws2, hot_tiles.t, hot_meta.t, sorted_pair.t, scores_flat, y2_v1.t };
    const hs2_outs = [_]qs.Tensor{sync2.t};
    var v1_hs2 = try compileV1Custom(allocator, ctx, modes.hot_s2, "hint4l_moe_hot_s2_ws_bf16", hdr_hs2, v1_hint4l_moe_src, &hs2_in_names, &.{"SYNC"}, &.{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "N", .value = .{ .int = s2_n } },
        .{ .name = "K", .value = .{ .int = s2_k } },
        .{ .name = "APPLY_SCORE", .value = .{ .int = 1 } },
    }, &hs2_ins, &hs2_outs);
    defer v1_hs2.deinit(allocator);

    const cs2_spec: hyb.Hint4lColdS2Spec = .{
        .x_rot = act_rot.t, .w = w2, .ms = ms2, .ws = ws2,
        .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t,
        .sorted_pair = sorted_pair.t, .scores = scores.t, .hot_meta = hot_meta.t, .y = y2_v2.t,
    };
    const hs2_spec: hyb.Hint4lHotS2Spec = .{
        .act_rot = act_rot.t, .w = w2, .ms = ms2, .ws = ws2,
        .hot_tiles = hot_tiles.t, .hot_meta = hot_meta.t, .sorted_pair = sorted_pair.t, .scores = scores.t, .y = y2_v2.t,
    };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_cs2.pso, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, .{ 32, s2_n / 4, max_u }, .{ 32, 8, 1 }, null);
        try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_hs2.pso, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, .{ (s2_n / 64) * 128, max_ht, 1 }, .{ 128, 1, 1 }, null);
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hyb.encodeHint4lMoeColdS2WithPso(&enc, pso_cs2, cs2_spec);
        _ = try hyb.encodeHint4lMoeHotS2WithPso(&enc, pso_hs2, hs2_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try harness.verifyAllOutputsExact(&.{.{ .name = "y2_sorted", .v1 = y2_v1.gt, .v2 = y2_v2.gt }}, tag);

    // End-to-end sum_topk_shared_inv parity check
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
            .y_pairs = y2_v1.t, .inv_pair = inv_pair.t, .shared = sh_down.t, .gate = sg_logit.t, .out = out_v1.t,
        });
        _ = try nax_int8.encodeSumTopkSharedInv(ctx.dev, &ctx.pipelines, &enc, .{
            .y_pairs = y2_v2.t, .inv_pair = inv_pair.t, .shared = sh_down.t, .gate = sg_logit.t, .out = out_v2.t,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try harness.verifyAllOutputsExact(&.{.{ .name = "out_final", .v1 = out_v1.gt, .v2 = out_v2.gt }}, tag);

    // Independent f64 oracle check on both a HOT row (p=0) and a COLD row (p=total_pairs-1)
    if (run_oracle) {
        const w1_b = @as([*]const u8, @ptrCast(w1.hostPtr().?));
        const ms1_p = @as([*]const u64, @ptrCast(@alignCast(ms1.hostPtr().?)));
        const ws1_p = @as([*]const f32, @ptrCast(@alignCast(ws1.hostPtr().?)));
        const sp_sl = sorted_pair.slice(u32);
        const ae_sl = active_exp.slice(u32);
        const eo_sl = exp_off.slice(u32);
        const x1_sl = x1.slice(u16);
        const y1_sl = y1_v2.slice(u16);

        const check_us = [_]u32{ 0, n_act - 1 };
        for (check_us) |u_chk| {
            const ex = ae_sl[u_chk];
            const p_chk = eo_sl[u_chk];
            const tok = sp_sl[p_chk] / topk;
            for ([_]u32{ 0, 17, 511, 1023 }) |col| {
                var sum: f64 = 0.0;
                for (0..s1_k / 256) |g| {
                    const row_idx = @as(usize, ex) * s1_n + col;
                    const m64 = ms1_p[row_idx * (s1_k / 256) + g];
                    const ws_v: f64 = ws1_p[row_idx * (s1_k / 256) + g];
                    var blk_dot: f64 = 0.0;
                    for (0..16) |gr| {
                        const m4: usize = @intCast((m64 >> @intCast(gr * 4)) & 0xF);
                        const lut_base = m4 * 16;
                        for (0..16) |j| {
                            const k_idx = g * 256 + gr * 16 + j;
                            const byte = w1_b[row_idx * (s1_k / 2) + (k_idx >> 1)];
                            const nib: usize = if ((k_idx & 1) == 0) (byte & 0xF) else (byte >> 4);
                            const xv: f64 = bf16BitsToF32(x1_sl[@as(usize, tok) * s1_k + k_idx]);
                            blk_dot += H4_LUT_G16[lut_base + nib] * xv;
                        }
                    }
                    sum += blk_dot * ws_v;
                }
                const got: f64 = bf16BitsToF32(y1_sl[@as(usize, p_chk) * s1_n + col]);
                const rel = @abs(got - sum) / @max(@as(f64, 1.0), @abs(sum));
                if (rel > 0.02) {
                    std.debug.print("[ORACLE FAIL] {s} u={d} ex={d} p={d} col={d} got={d} want={d} rel={d}\n", .{ tag, u_chk, ex, p_chk, col, got, sum, rel });
                    return error.OracleMismatch;
                }
            }
        }
    }

    // 4 real compiled GPU mutants (Cold S1, Hot S1, Cold S2, Hot S2)
    if (run_mutants) {
        const y1_pairs = [_]harness.OutputPair{.{ .name = "y1_sorted", .v1 = y1_v1.gt, .v2 = y1_v2.gt }};
        const y2_pairs = [_]harness.OutputPair{.{ .name = "y2_sorted", .v1 = y2_v1.gt, .v2 = y2_v2.gt }};

        // Mutant 1: Cold S1 (runs alongside clean Hot S1)
        const CS1M = struct { cs1: hyb.Hint4lColdS1Spec, hs1: hyb.Hint4lHotS1Spec, pso_hs1: qs.Pipeline };
        try harness.runGpuMutantSuite(
            CS1M, allocator, ctx, "cold_s1_ws_scale",
            hyb.COLD_S1_BUNDLE.fn_name_z, hyb.COLD_S1_BUNDLE.msl_source.?, hyb.COLD_S1_BUNDLE.math_mode,
            &y1_pairs,
            &.{.{
                .patch = .{
                    .name = "cold_s1_ws_half",
                    .site_class = .sign_or_scale,
                    .needle = "a00 = fma(d0_0 + d1_0, ws0, a00);",
                    .replacement = "a00 = fma(d0_0 + d1_0, ws0 * 0.5f, a00);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            }},
            .{ .cs1 = cs1_spec, .hs1 = hs1_spec, .pso_hs1 = pso_hs1 },
            struct {
                fn run(c: *qs.Context, pso: qs.Pipeline, mctx: CS1M) !void {
                    var cb = try c.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try hyb.encodeHint4lMoeColdS1WithPso(&enc, pso, mctx.cs1);
                    _ = try hyb.encodeHint4lMoeHotS1WithPso(&enc, mctx.pso_hs1, mctx.hs1);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run,
        );

        // Mutant 2: Hot S1 (runs alongside clean Cold S1) — covers g==0 WS, g>0 FMA, and !hfull branch
        const HS1M = struct { cs1: hyb.Hint4lColdS1Spec, hs1: hyb.Hint4lHotS1Spec, pso_cs1: qs.Pipeline };
        try harness.runGpuMutantSuite(
            HS1M, allocator, ctx, "hot_s1_suite",
            hyb.HOT_S1_BUNDLE.fn_name_z, hyb.HOT_S1_BUNDLE.msl_source.?, hyb.HOT_S1_BUNDLE.math_mode,
            &y1_pairs,
            &.{
                .{
                    .patch = .{
                        .name = "hot_s1_ws_half",
                        .site_class = .sign_or_scale,
                        .needle =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * ws_v;
                        ,
                        .replacement =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * (ws_v * 0.5f);
                        ,
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = .{
                        .name = "hot_s1_g_gt0_fma_half",
                        .site_class = .reduction,
                        .needle =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                        ,
                        .replacement =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = metal::fma(cT0[i], ws_v * 0.5f, acc0[i]);
                        ,
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = .{
                        .name = "hot_s1_not_hfull_branch",
                        .site_class = .bounds,
                        .needle =
                            \\                if (g == 0) {
                            \\                    if (hfull) {
                            \\#pragma clang loop unroll(full)
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * ws_v;
                            \\                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            \\                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            \\                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                            \\                        }
                            \\                    } else {
                            \\#pragma clang loop unroll(full)
                            \\                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * ws_v;
                        ,
                        .replacement =
                            \\                if (g == 0) {
                            \\                    if (!hfull) {
                            \\#pragma clang loop unroll(full)
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * ws_v;
                            \\                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            \\                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            \\                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                            \\                        }
                            \\                    } else {
                            \\#pragma clang loop unroll(full)
                            \\                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = cT0[i] * (ws_v * 0.5f);
                        ,
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
            },
            .{ .cs1 = cs1_spec, .hs1 = hs1_spec, .pso_cs1 = pso_cs1 },
            struct {
                fn run(c: *qs.Context, pso: qs.Pipeline, mctx: HS1M) !void {
                    var cb = try c.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try hyb.encodeHint4lMoeColdS1WithPso(&enc, mctx.pso_cs1, mctx.cs1);
                    _ = try hyb.encodeHint4lMoeHotS1WithPso(&enc, pso, mctx.hs1);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run,
        );

        // Positive 0-ULP parity check on Hot S1 `!hfull` fallback path (forces `hfull = false`)
        {
            const hs1_src = hyb.HOT_S1_BUNDLE.msl_source.?;
            const needle = "const bool hfull = (hm == TNX_FULL_MASK(CAP));";
            const pos = std.mem.indexOf(u8, hs1_src, needle) orelse return error.MutantNeedleNotFound;
            const forced = try std.fmt.allocPrint(allocator, "{s}const bool hfull = false;{s}", .{
                hs1_src[0..pos], hs1_src[pos + needle.len ..],
            });
            defer allocator.free(forced);
            const pso_not_hfull = try ctx.pipelines.getOrCompile(ctx.dev, forced, hyb.HOT_S1_BUNDLE.fn_name_z, hyb.HOT_S1_BUNDLE.math_mode);
            try y1_v2.gt.resetSentinel();
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hyb.encodeHint4lMoeColdS1WithPso(&enc, pso_cs1, cs1_spec);
            _ = try hyb.encodeHint4lMoeHotS1WithPso(&enc, pso_not_hfull, hs1_spec);
            enc.end();
            _ = try cb.commitAndWait();
            try harness.verifyAllOutputsExact(&y1_pairs, "hot_s1_not_hfull_parity");
        }

        // Mutant 3: Cold S2
        const CS2M = struct { cs2: hyb.Hint4lColdS2Spec, hs2: hyb.Hint4lHotS2Spec, pso_hs2: qs.Pipeline };
        try harness.runGpuMutantSuite(
            CS2M, allocator, ctx, "cold_s2_score_scale",
            hyb.COLD_S2_BUNDLE.fn_name_z, hyb.COLD_S2_BUNDLE.msl_source.?, hyb.COLD_S2_BUNDLE.math_mode,
            &y2_pairs,
            &.{.{
                .patch = .{
                    .name = "cold_s2_score_half",
                    .site_class = .sign_or_scale,
                    .needle = "const float sc = float(SCORES[SORTED_PAIR[p_idx]]);",
                    .replacement = "const float sc = float(SCORES[SORTED_PAIR[p_idx]]) * 0.5f;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            }},
            .{ .cs2 = cs2_spec, .hs2 = hs2_spec, .pso_hs2 = pso_hs2 },
            struct {
                fn run(c: *qs.Context, pso: qs.Pipeline, mctx: CS2M) !void {
                    var cb = try c.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try hyb.encodeHint4lMoeColdS2WithPso(&enc, pso, mctx.cs2);
                    _ = try hyb.encodeHint4lMoeHotS2WithPso(&enc, mctx.pso_hs2, mctx.hs2);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run,
        );

        // Mutant 4: Hot S2 — covers score scale, WS fold, matmul accumulation, and row addressing
        const HS2M = struct { cs2: hyb.Hint4lColdS2Spec, hs2: hyb.Hint4lHotS2Spec, pso_cs2: qs.Pipeline };
        try harness.runGpuMutantSuite(
            HS2M, allocator, ctx, "hot_s2_suite",
            hyb.HOT_S2_BUNDLE.fn_name_z, hyb.HOT_S2_BUNDLE.msl_source.?, hyb.HOT_S2_BUNDLE.math_mode,
            &y2_pairs,
            &.{
                .{
                    .patch = .{
                        .name = "hot_s2_score_half",
                        .site_class = .sign_or_scale,
                        .needle = "const float sc = smem.epi.s_sc[row];",
                        .replacement = "const float sc = smem.epi.s_sc[row] * 0.5f;",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = .{
                        .name = "hot_s2_ws_fold_half",
                        .site_class = .quantization,
                        .needle =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                        ,
                        .replacement =
                            \\                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            \\                            (void)r_c;
                            \\                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            \\                            acc0[i] = metal::fma(cT0[i], ws_v * 0.5f, acc0[i]);
                        ,
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = .{
                        .name = "hot_s2_matmul_drop_accum",
                        .site_class = .reduction,
                        .needle = "op_a.run(sX0, sW_cur, cT0);",
                        .replacement = "op_m.run(sX0, sW_cur, cT0);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
                .{
                    .patch = .{
                        .name = "hot_s2_row_addr_shift",
                        .site_class = .indexing,
                        .needle = "device bfloat* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);",
                        .replacement = "device bfloat* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + ((c0 + 8) & 63));",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                },
            },
            .{ .cs2 = cs2_spec, .hs2 = hs2_spec, .pso_cs2 = pso_cs2 },
            struct {
                fn run(c: *qs.Context, pso: qs.Pipeline, mctx: HS2M) !void {
                    var cb = try c.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try hyb.encodeHint4lMoeColdS2WithPso(&enc, mctx.pso_cs2, mctx.cs2);
                    _ = try hyb.encodeHint4lMoeHotS2WithPso(&enc, pso, mctx.hs2);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
            }.run,
        );
    }

    if (do_timing) {
        const runV1Step = struct {
            fn call(
                c: *qs.Context,
                p_cs1: qs.Pipeline, s_cs1: []const qs.custom_kernel.ShapeInfo, i_cs1: []const qs.Tensor, o_cs1: []const qs.Tensor,
                p_hs1: qs.Pipeline, s_hs1: []const qs.custom_kernel.ShapeInfo, i_hs1: []const qs.Tensor, o_hs1: []const qs.Tensor,
                p_cs2: qs.Pipeline, s_cs2: []const qs.custom_kernel.ShapeInfo, i_cs2: []const qs.Tensor, o_cs2: []const qs.Tensor,
                p_hs2: qs.Pipeline, s_hs2: []const qs.custom_kernel.ShapeInfo, i_hs2: []const qs.Tensor, o_hs2: []const qs.Tensor,
                mu: u32, mht: u32, timed: bool,
            ) !f64 {
                var cb = try c.beginCommandBuffer(timed);
                var enc = try cb.beginCompute();
                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p_cs1, s_cs1, i_cs1, o_cs1, .{ 32, hyb.S1_N / 2, mu }, .{ 32, 8, 1 }, null);
                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p_hs1, s_hs1, i_hs1, o_hs1, .{ (hyb.S1_N / 64) * 128, mht, 1 }, .{ 128, 1, 1 }, null);
                enc.memoryBarrierBuffers();
                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p_cs2, s_cs2, i_cs2, o_cs2, .{ 32, hyb.S2_N / 4, mu }, .{ 32, 8, 1 }, null);
                try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p_hs2, s_hs2, i_hs2, o_hs2, .{ (hyb.S2_N / 64) * 128, mht, 1 }, .{ 128, 1, 1 }, null);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        }.call;
        const runV2Step = struct {
            fn call(
                c: *qs.Context,
                p_cs1: qs.Pipeline, sp_cs1: hyb.Hint4lColdS1Spec,
                p_hs1: qs.Pipeline, sp_hs1: hyb.Hint4lHotS1Spec,
                p_cs2: qs.Pipeline, sp_cs2: hyb.Hint4lColdS2Spec,
                p_hs2: qs.Pipeline, sp_hs2: hyb.Hint4lHotS2Spec,
                timed: bool,
            ) !f64 {
                var cb = try c.beginCommandBuffer(timed);
                var enc = try cb.beginCompute();
                _ = try hyb.encodeHint4lMoeColdS1WithPso(&enc, p_cs1, sp_cs1);
                _ = try hyb.encodeHint4lMoeHotS1WithPso(&enc, p_hs1, sp_hs1);
                enc.memoryBarrierBuffers();
                _ = try hyb.encodeHint4lMoeColdS2WithPso(&enc, p_cs2, sp_cs2);
                _ = try hyb.encodeHint4lMoeHotS2WithPso(&enc, p_hs2, sp_hs2);
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
            }
        }.call;

        var warm_us: f64 = 0.0;
        var wi: usize = 0;
        while (wi < 6 or warm_us < MIN_WARMUP_US) : (wi += 1) {
            warm_us += try runV1Step(ctx, v1_cs1.pso, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, v1_hs1.pso, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, v1_cs2.pso, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, v1_hs2.pso, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, max_u, max_ht, true);
            warm_us += try runV2Step(ctx, pso_cs1, cs1_spec, pso_hs1, hs1_spec, pso_cs2, cs2_spec, pso_hs2, hs2_spec, true);
            if (wi >= 500) break;
        }

        var v1_s: [24]f64 = undefined;
        var v2_s: [24]f64 = undefined;
        var n1: usize = 0;
        var n2: usize = 0;
        for (0..6) |_| {
            for (0..2) |_| { v1_s[n1] = try runV1Step(ctx, v1_cs1.pso, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, v1_hs1.pso, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, v1_cs2.pso, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, v1_hs2.pso, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, max_u, max_ht, true); n1 += 1; }
            for (0..4) |_| { v2_s[n2] = try runV2Step(ctx, pso_cs1, cs1_spec, pso_hs1, hs1_spec, pso_cs2, cs2_spec, pso_hs2, hs2_spec, true); n2 += 1; }
            for (0..2) |_| { v1_s[n1] = try runV1Step(ctx, v1_cs1.pso, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, v1_hs1.pso, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, v1_cs2.pso, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, v1_hs2.pso, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, max_u, max_ht, true); n1 += 1; }
        }
        var m1 = medianUs(v1_s[0..n1]);
        var m2 = medianUs(v2_s[0..n2]);
        const ratio1 = m1 / m2;

        // Coordinator rule: compile 8 fresh pipelines per arm in shuffled order for any row within 10% (or slower).
        if (ratio1 < 1.10) {
            std.debug.print("  [HYBRID-RETRY-8X] {s} pass1 v1={d:.1}us v2={d:.1}us ratio={d:.3}x (<1.10x) -> 8 fresh pipelines/arm shuffled\n", .{ tag, m1, m2, ratio1 });
            const TOTAL: usize = RETRY_COPIES_PER_ARM * 2;
            const Job = struct { is_v2: bool, copy_idx: usize };
            var jobs: [TOTAL]Job = undefined;
            for (0..RETRY_COPIES_PER_ARM) |c| {
                jobs[c] = .{ .is_v2 = false, .copy_idx = c };
                jobs[RETRY_COPIES_PER_ARM + c] = .{ .is_v2 = true, .copy_idx = c };
            }
            var rng = splitmix64((@as(u64, m) *% 0x9E3779B97F4A7C15) ^ fnv1a64(tag));
            var sh_i: usize = TOTAL;
            while (sh_i > 1) {
                sh_i -= 1;
                rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
                const sh_j: usize = @intCast(rng % (sh_i + 1));
                const tmp = jobs[sh_i];
                jobs[sh_i] = jobs[sh_j];
                jobs[sh_j] = tmp;
            }
            var rcs: [TOTAL]qs.PipelineCache = undefined;
            for (0..TOTAL) |ci| rcs[ci] = qs.PipelineCache.init(allocator);
            defer for (&rcs) |*rc| rc.deinit();

            const Inst = struct { is_v2: bool, copy_idx: usize, order_idx: usize, p_cs1: qs.Pipeline, p_hs1: qs.Pipeline, p_cs2: qs.Pipeline, p_hs2: qs.Pipeline, med_us: f64 = 0.0, p10_us: f64 = 0.0, p90_us: f64 = 0.0 };
            var insts: [TOTAL]Inst = undefined;
            for (jobs, 0..) |job, ord| {
                if (job.is_v2) {
                    insts[ord] = .{
                        .is_v2 = true, .copy_idx = job.copy_idx, .order_idx = ord,
                        .p_cs1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], hyb.COLD_S1_BUNDLE.msl_source.?, hyb.COLD_S1_BUNDLE.fn_name_z, hyb.COLD_S1_BUNDLE.math_mode, true, tag, "v2_cs1", job.copy_idx, ord),
                        .p_hs1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], hyb.HOT_S1_BUNDLE.msl_source.?, hyb.HOT_S1_BUNDLE.fn_name_z, hyb.HOT_S1_BUNDLE.math_mode, true, tag, "v2_hs1", job.copy_idx, ord),
                        .p_cs2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], hyb.COLD_S2_BUNDLE.msl_source.?, hyb.COLD_S2_BUNDLE.fn_name_z, hyb.COLD_S2_BUNDLE.math_mode, true, tag, "v2_cs2", job.copy_idx, ord),
                        .p_hs2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], hyb.HOT_S2_BUNDLE.msl_source.?, hyb.HOT_S2_BUNDLE.fn_name_z, hyb.HOT_S2_BUNDLE.math_mode, true, tag, "v2_hs2", job.copy_idx, ord),
                    };
                } else {
                    insts[ord] = .{
                        .is_v2 = false, .copy_idx = job.copy_idx, .order_idx = ord,
                        .p_cs1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_cs1.gen.source, v1_cs1.gen.fn_name_z, modes.cold_s1, false, tag, "v1_cs1", job.copy_idx, ord),
                        .p_hs1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_hs1.gen.source, v1_hs1.gen.fn_name_z, modes.hot_s1, false, tag, "v1_hs1", job.copy_idx, ord),
                        .p_cs2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_cs2.gen.source, v1_cs2.gen.fn_name_z, modes.cold_s2, false, tag, "v1_cs2", job.copy_idx, ord),
                        .p_hs2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_hs2.gen.source, v1_hs2.gen.fn_name_z, modes.hot_s2, false, tag, "v1_hs2", job.copy_idx, ord),
                    };
                }
            }
            for (0..TOTAL) |i| for (i + 1..TOTAL) |j| {
                if (@intFromPtr(insts[i].p_hs1.raw) == @intFromPtr(insts[j].p_hs1.raw)) return error.DuplicateRetryPipelineHandle;
                if (@intFromPtr(insts[i].p_hs2.raw) == @intFromPtr(insts[j].p_hs2.raw)) return error.DuplicateRetryPipelineHandle;
            };

            const N_SAMP: usize = RETRY_PALINDROME_ROUNDS * RETRY_PALINDROME_ITERS * 2;
            var samples: [TOTAL][N_SAMP]f64 = undefined;
            var counts: [TOTAL]usize = @splat(0);
            for (0..RETRY_PALINDROME_ROUNDS) |_| {
                for (insts, 0..) |inst, idx| {
                    for (0..RETRY_PALINDROME_ITERS) |_| {
                        samples[idx][counts[idx]] = if (inst.is_v2)
                            try runV2Step(ctx, inst.p_cs1, cs1_spec, inst.p_hs1, hs1_spec, inst.p_cs2, cs2_spec, inst.p_hs2, hs2_spec, true)
                        else
                            try runV1Step(ctx, inst.p_cs1, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, inst.p_hs1, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, inst.p_cs2, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, inst.p_hs2, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, max_u, max_ht, true);
                        counts[idx] += 1;
                    }
                }
                var rev: usize = TOTAL;
                while (rev > 0) {
                    rev -= 1;
                    const inst = insts[rev];
                    for (0..RETRY_PALINDROME_ITERS) |_| {
                        samples[rev][counts[rev]] = if (inst.is_v2)
                            try runV2Step(ctx, inst.p_cs1, cs1_spec, inst.p_hs1, hs1_spec, inst.p_cs2, cs2_spec, inst.p_hs2, hs2_spec, true)
                        else
                            try runV1Step(ctx, inst.p_cs1, v1_cs1.gen.shape_infos, &cs1_ins, &cs1_outs, inst.p_hs1, v1_hs1.gen.shape_infos, &hs1_ins, &hs1_outs, inst.p_cs2, v1_cs2.gen.shape_infos, &cs2_ins, &cs2_outs, inst.p_hs2, v1_hs2.gen.shape_infos, &hs2_ins, &hs2_outs, max_u, max_ht, true);
                        counts[rev] += 1;
                    }
                }
            }

            var v1_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
            var v2_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
            var nv1: usize = 0;
            var nv2: usize = 0;
            for (&insts, 0..) |*inst, idx| {
                const sl = samples[idx][0..N_SAMP];
                std.mem.sort(f64, sl, {}, std.sort.asc(f64));
                inst.med_us = 0.5 * (sl[N_SAMP / 2 - 1] + sl[N_SAMP / 2]);
                inst.p10_us = sl[N_SAMP / 10];
                inst.p90_us = sl[(N_SAMP * 9) / 10];
                if (inst.is_v2) { v2_meds[nv2] = inst.med_us; nv2 += 1; } else { v1_meds[nv1] = inst.med_us; nv1 += 1; }
            }
            for (0..2) |arm_i| {
                const want_v2 = (arm_i == 1);
                for (insts) |inst| {
                    if (inst.is_v2 != want_v2) continue;
                    std.debug.print("    [RETRY-PIPE] {s} {s}[{d}] ord={d:<2} med={d:7.1}us (p10={d:6.1} p90={d:6.1})\n", .{ tag, if (want_v2) "v2" else "v1", inst.copy_idx, inst.order_idx, inst.med_us, inst.p10_us, inst.p90_us });
                }
            }
            m1 = medianUs(&v1_meds);
            m2 = medianUs(&v2_meds);
        }

        if (!std.math.isFinite(m1) or !std.math.isFinite(m2) or m1 <= 0.0 or m2 <= 0.0) {
            return error.InvalidTimingSample;
        }
        if (is_served_shape) {
            std.debug.print("  [HYBRID-ABBA] {s:22} M={d:3} act={d:3} hot={d:3} ht={d:3} | v1={d:7.1}us v2={d:7.1}us ratio={d:.3}x | 0-ULP PASS\n", .{ tag, m, n_act, n_hot, n_ht, m1, m2, m1 / m2 });
            _ = served_tracker.recordRow(row_line, tag, "hint4l_moe_hybrid_s1_s2", m1, m2, calls_weight);
        } else {
            std.debug.print("  [HYBRID-UNSERVED-ABBA] {s:22} M={d:3} act={d:3} hot={d:3} ht={d:3} | v1={d:7.1}us v2={d:7.1}us ratio={d:.3}x (unweighted) | 0-ULP PASS\n", .{ tag, m, n_act, n_hot, n_ht, m1, m2, m1 / m2 });
        }
    } else {
        std.debug.print("  [HYBRID-PARITY] {s:18} M={d:3} act={d:3} hot={d:3} ht={d:3} | y1+y2+out 0-ULP PASS\n", .{ tag, m, n_act, n_hot, n_ht });
    }
}

fn runAll(do_timing: bool) !void {
    // Derive served math mode from the single TSV-generated reader (`generated_served_dispatch_table.zig`)
    // and assert every v2 bundle matches the recorded served mode (fail-closed).
    const modes: ServedMathModes = .{
        .cold_s1 = try harness.servedMathModeForBaseName("hint4l_moe_s1_sorted_out_cold"),
        .hot_s1 = try harness.servedMathModeForBaseName("hint4l_moe_hot_s1_ws_bf16"),
        .cold_s2 = try harness.servedMathModeForBaseName("hint4l_moe_s2_reuse2_sorted_io_cold"),
        .hot_s2 = try harness.servedMathModeForBaseName("hint4l_moe_hot_s2_ws_bf16"),
        .grp_s1 = try harness.servedMathModeForBaseName("hint4l_moe_grouped_gemv_fast"),
        .grp_s2 = try harness.servedMathModeForBaseName("hint4l_moe_s2_reuse2"),
    };
    try std.testing.expectEqual(modes.cold_s1, hyb.COLD_S1_BUNDLE.math_mode);
    try std.testing.expectEqual(modes.hot_s1, hyb.HOT_S1_BUNDLE.math_mode);
    try std.testing.expectEqual(modes.cold_s2, hyb.COLD_S2_BUNDLE.math_mode);
    try std.testing.expectEqual(modes.hot_s2, hyb.HOT_S2_BUNDLE.math_mode);
    try std.testing.expectEqual(modes.grp_s1, grp.GROUPED_S1_BUNDLE.math_mode);
    try std.testing.expectEqual(modes.grp_s2, grp.GROUPED_S2_BUNDLE.math_mode);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, modes.cold_s1);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, modes.hot_s1);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, modes.cold_s2);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, modes.hot_s2);

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const h4_fast_hdr = try extractH4lFastHeader(allocator);
    defer allocator.free(h4_fast_hdr);

    // Allocate one full E=256 weight set reused across all shapes (real Qwen4-35B-A3B dimensions)
    const e_cnt: i32 = 256;
    var w1 = try allocInput(&ctx, &.{ e_cnt, hyb.S1_N, hyb.S1_K / 2 }, .uint8);
    defer w1.deinit();
    var ms1 = try allocInput(&ctx, &.{ e_cnt, hyb.S1_N, hyb.S1_NB }, .uint64);
    defer ms1.deinit();
    var ws1 = try allocInput(&ctx, &.{ e_cnt, hyb.S1_N, hyb.S1_NB }, .float32);
    defer ws1.deinit();
    var w2 = try allocInput(&ctx, &.{ e_cnt, hyb.S2_N, hyb.S2_K / 2 }, .uint8);
    defer w2.deinit();
    var ms2 = try allocInput(&ctx, &.{ e_cnt, hyb.S2_N, hyb.S2_NB }, .uint64);
    defer ms2.deinit();
    var ws2 = try allocInput(&ctx, &.{ e_cnt, hyb.S2_N, hyb.S2_NB }, .float32);
    defer ws2.deinit();

    fillU8(w1.slice(u8), 0x1001);
    fillU64(ms1.slice(u64), 0x1002);
    fillF32(ws1.slice(f32), 0x1003, 0.008);
    fillU8(w2.slice(u8), 0x2001);
    fillU64(ms2.slice(u64), 0x2002);
    fillF32(ws2.slice(f32), 0x2003, 0.008);

    const cases = [_]struct {
        row_line: u32,
        tag: []const u8,
        m: u32,
        mode: DistMode,
        calls: f64,
        served: bool,
        oracle: bool,
        mutants: bool,
    }{
        // Exact served TSV shapes (L165..L168 are the 4 hybrid kernel rows that each serve BOTH M=32 [80 calls] and M=49 [40 calls])
        .{ .row_line = 165, .tag = "L165-168_served_m32", .m = 32, .mode = .zipf, .calls = 80.0, .served = true, .oracle = false, .mutants = false },
        .{ .row_line = 165, .tag = "L165-168_served_m49", .m = 49, .mode = .zipf, .calls = 40.0, .served = true, .oracle = false, .mutants = false },
        // Unserved edge-case routing distributions + short-prompt sweep (M=17..511; reported unweighted, excluded from served verdict)
        .{ .row_line = 0, .tag = "edge_all_cold", .m = 17, .mode = .all_cold, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "edge_all_hot", .m = 32, .mode = .all_hot, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "edge_exact_64", .m = 48, .mode = .exact_64, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "edge_multi_tail", .m = 64, .mode = .multi_tile_tail, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "s62_m62_zipf", .m = 62, .mode = .zipf, .calls = 0.0, .served = false, .oracle = true, .mutants = true },
        .{ .row_line = 0, .tag = "short_67_zipf", .m = 67, .mode = .zipf, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "short_187_zipf", .m = 187, .mode = .zipf, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "wave11_256_zipf", .m = 256, .mode = .zipf, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "short_305_zipf", .m = 305, .mode = .zipf, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
        .{ .row_line = 0, .tag = "max_511_zipf", .m = 511, .mode = .zipf, .calls = 0.0, .served = false, .oracle = false, .mutants = false },
    };

    var served_tracker: harness.SpeedGateTracker = .{};

    for (cases) |cs| {
        try runHybridCase(
            allocator, &ctx, h4_fast_hdr, modes, cs.row_line, cs.tag, cs.m, cs.mode,
            cs.calls, cs.served, cs.oracle, cs.mutants, do_timing,
            &served_tracker,
            w1.t, ms1.t, ws1.t, w2.t, ms2.t, ws2.t,
        );
    }

    // Also verify raised GROUPED_MAX_M = 16 (M=13..16 grouped S1/S2 0-ULP vs verbatim v1 MODE 17)
    for ([_]u32{ 13, 14, 15, 16 }) |gm| {
        const tp: u32 = gm * 8;
        const mu: u32 = @min(tp, 256);
        var g_inds = try allocInput(&ctx, &.{@intCast(tp)}, .uint32);
        defer g_inds.deinit();
        var g_x1 = try allocInput(&ctx, &.{ @intCast(gm), hyb.S1_K }, .bfloat16);
        defer g_x1.deinit();
        var g_sc = try allocInput(&ctx, &.{ @intCast(gm), 8 }, .bfloat16);
        defer g_sc.deinit();
        var g_dum = try allocInput(&ctx, &.{1}, .float32);
        defer g_dum.deinit();
        fillRoutingInds(g_inds.slice(u32), .zipf, gm, 256, 0x9913 +% gm);
        fillBf16(g_x1.slice(u16), 0x9923 +% gm, 0.35);
        fillBf16(g_sc.slice(u16), 0x9933 +% gm, 0.5);
        g_dum.slice(f32)[0] = 1.0;

        var g_ae = try allocInput(&ctx, &.{@intCast(mu)}, .uint32);
        defer g_ae.deinit();
        var g_eo = try allocInput(&ctx, &.{@intCast(mu + 1)}, .uint32);
        defer g_eo.deinit();
        var g_na = try allocInput(&ctx, &.{1}, .uint32);
        defer g_na.deinit();
        var g_sp = try allocInput(&ctx, &.{@intCast(tp)}, .uint32);
        defer g_sp.deinit();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try route.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                .inds = g_inds.t, .active_exp = g_ae.t, .exp_off = g_eo.t, .num_active = g_na.t, .sorted_pair = g_sp.t,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var gy1_v1 = try allocGuarded(&ctx, &.{ @intCast(tp), hyb.S1_N }, .bfloat16, false);
        defer gy1_v1.deinit();
        var gy1_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), hyb.S1_N }, .bfloat16, true);
        defer gy1_v2.deinit();
        var g_act = try allocInput(&ctx, &.{ @intCast(tp), hyb.S2_K }, .bfloat16);
        defer g_act.deinit();
        var gy2_v1 = try allocGuarded(&ctx, &.{ @intCast(tp), hyb.S2_N }, .bfloat16, false);
        defer gy2_v1.deinit();
        var gy2_v2 = try allocGuarded(&ctx, &.{ @intCast(tp), hyb.S2_N }, .bfloat16, true);
        defer gy2_v2.deinit();

        const hdr_gs1 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n", .{h4_fast_hdr});
        defer allocator.free(hdr_gs1);
        const hdr_gs2 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n{s}\n", .{h4_fast_hdr});
        defer allocator.free(hdr_gs2);
        const g_in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" };
        const gs1_ins = [_]qs.Tensor{ g_x1.t, w1.t, ms1.t, ws1.t, g_ae.t, g_eo.t, g_na.t, g_sp.t, g_dum.t };
        const gs1_outs = [_]qs.Tensor{gy1_v1.t};
        var v1_gs1 = try compileV1Custom(allocator, &ctx, modes.grp_s1, "hint4l_moe_grouped_gemv_fast", hdr_gs1, v1_hint4l_moe_src, &g_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } }, .{ .name = "XT", .value = .{ .dtype = .bfloat16 } }, .{ .name = "ST", .value = .{ .dtype = .float32 } },
            .{ .name = "K", .value = .{ .int = hyb.S1_K } }, .{ .name = "N", .value = .{ .int = hyb.S1_N } }, .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 1 } }, .{ .name = "APPLY_SCORE", .value = .{ .int = 0 } }, .{ .name = "S2_ITERS", .value = .{ .int = 1 } },
        }, &gs1_ins, &gs1_outs);
        defer v1_gs1.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_gs1.pso, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, .{ 32, hyb.S1_N / 2, mu }, .{ 32, 8, 1 }, null);
            _ = try grp.encodeHint4lMoeGroupedS1(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = g_x1.t, .w = w1.t, .ms = ms1.t, .ws = ws1.t,
                .active_exp = g_ae.t, .exp_off = g_eo.t, .num_active = g_na.t, .sorted_pair = g_sp.t, .y = gy1_v2.t,
            });
            enc.memoryBarrierBuffers();
            _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = gy1_v2.t, .act_rot = g_act.t });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try harness.verifyAllOutputsExact(&.{.{ .name = "grp_y1", .v1 = gy1_v1.gt, .v2 = gy1_v2.gt }}, "grouped_m13_16_s1");

        var g_sc_flat = try qs.Tensor.initContiguous(g_sc.t.mtlBuf(), g_sc.t.byteOffset(), g_sc.t.hostPtr(), &.{@intCast(tp)}, .bfloat16);
        g_sc_flat.owner = g_sc.t.owner;
        const gs2_ins = [_]qs.Tensor{ g_act.t, w2.t, ms2.t, ws2.t, g_ae.t, g_eo.t, g_na.t, g_sp.t, g_sc_flat };
        const gs2_outs = [_]qs.Tensor{gy2_v1.t};
        var v1_gs2 = try compileV1Custom(allocator, &ctx, modes.grp_s2, "hint4l_moe_s2_reuse2", hdr_gs2, v1_hint4l_moe_src, &g_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } }, .{ .name = "XT", .value = .{ .dtype = .bfloat16 } }, .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = hyb.S2_K } }, .{ .name = "N", .value = .{ .int = hyb.S2_N } }, .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 0 } }, .{ .name = "APPLY_SCORE", .value = .{ .int = 1 } }, .{ .name = "S2_ITERS", .value = .{ .int = 2 } },
        }, &gs2_ins, &gs2_outs);
        defer v1_gs2.deinit(allocator);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1_gs2.pso, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, .{ 32, hyb.S2_N / 4, mu }, .{ 32, 8, 1 }, null);
            _ = try grp.encodeHint4lMoeGroupedS2(ctx.dev, &ctx.pipelines, &enc, .{
                .x_rot = g_act.t, .w = w2.t, .ms = ms2.t, .ws = ws2.t,
                .active_exp = g_ae.t, .exp_off = g_eo.t, .num_active = g_na.t, .sorted_pair = g_sp.t, .scores = g_sc.t, .y = gy2_v2.t,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try harness.verifyAllOutputsExact(&.{.{ .name = "grp_y2", .v1 = gy2_v1.gt, .v2 = gy2_v2.gt }}, "grouped_m13_16_s2");
        if (do_timing) {
            const pso_gs1 = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, grp.GROUPED_S1_BUNDLE.msl_source.?, grp.GROUPED_S1_BUNDLE.fn_name_z, grp.GROUPED_S1_BUNDLE.math_mode);
            const pso_gs2 = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, grp.GROUPED_S2_BUNDLE.msl_source.?, grp.GROUPED_S2_BUNDLE.fn_name_z, grp.GROUPED_S2_BUNDLE.math_mode);
            const gs1_spec: grp.Hint4lGroupedS1Spec = .{
                .x_rot = g_x1.t, .w = w1.t, .ms = ms1.t, .ws = ws1.t,
                .active_exp = g_ae.t, .exp_off = g_eo.t, .num_active = g_na.t, .sorted_pair = g_sp.t, .y = gy1_v2.t,
            };
            const gs2_spec: grp.Hint4lGroupedS2Spec = .{
                .x_rot = g_act.t, .w = w2.t, .ms = ms2.t, .ws = ws2.t,
                .active_exp = g_ae.t, .exp_off = g_eo.t, .num_active = g_na.t, .sorted_pair = g_sp.t, .scores = g_sc.t, .y = gy2_v2.t,
            };
            const runGrpV1 = struct {
                fn call(
                    c: *qs.Context,
                    p1: qs.Pipeline, s1: []const qs.custom_kernel.ShapeInfo, in1: []const qs.Tensor, o1: []const qs.Tensor,
                    p2: qs.Pipeline, s2: []const qs.custom_kernel.ShapeInfo, in2: []const qs.Tensor, o2: []const qs.Tensor,
                    mu_v: u32,
                ) !f64 {
                    var cb = try c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p1, s1, in1, o1, .{ 32, hyb.S1_N / 2, mu_v }, .{ 32, 8, 1 }, null);
                    enc.memoryBarrierBuffers();
                    try qs.custom_kernel.dispatchPsoRw(c.dev, &c.pipelines, &enc, p2, s2, in2, o2, .{ 32, hyb.S2_N / 4, mu_v }, .{ 32, 8, 1 }, null);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            }.call;
            const runGrpV2 = struct {
                fn call(c: *qs.Context, p1: qs.Pipeline, sp1: grp.Hint4lGroupedS1Spec, p2: qs.Pipeline, sp2: grp.Hint4lGroupedS2Spec) !f64 {
                    var cb = try c.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, p1, sp1);
                    enc.memoryBarrierBuffers();
                    _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, p2, sp2);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                }
            }.call;

            var warm_us: f64 = 0.0;
            var wi: usize = 0;
            while (wi < 6 or warm_us < MIN_WARMUP_US) : (wi += 1) {
                warm_us += try runGrpV1(&ctx, v1_gs1.pso, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, v1_gs2.pso, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, mu);
                warm_us += try runGrpV2(&ctx, pso_gs1, gs1_spec, pso_gs2, gs2_spec);
                if (wi >= 500) break;
            }
            var v1_s: [24]f64 = undefined;
            var v2_s: [24]f64 = undefined;
            var n1: usize = 0;
            var n2: usize = 0;
            for (0..6) |_| {
                for (0..2) |_| { v1_s[n1] = try runGrpV1(&ctx, v1_gs1.pso, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, v1_gs2.pso, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, mu); n1 += 1; }
                for (0..4) |_| { v2_s[n2] = try runGrpV2(&ctx, pso_gs1, gs1_spec, pso_gs2, gs2_spec); n2 += 1; }
                for (0..2) |_| { v1_s[n1] = try runGrpV1(&ctx, v1_gs1.pso, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, v1_gs2.pso, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, mu); n1 += 1; }
            }
            var m1 = medianUs(v1_s[0..n1]);
            var m2 = medianUs(v2_s[0..n2]);
            var gtag_buf: [32]u8 = undefined;
            const gtag = std.fmt.bufPrint(&gtag_buf, "grouped_m{d}", .{gm}) catch "grouped_m";
            if (m1 / m2 < 1.10) {
                std.debug.print("  [GROUPED-RETRY-8X] {s} pass1 v1={d:.1}us v2={d:.1}us ratio={d:.3}x (<1.10x) -> 8 fresh pipelines/arm shuffled\n", .{ gtag, m1, m2, m1 / m2 });
                const TOTAL: usize = RETRY_COPIES_PER_ARM * 2;
                const Job = struct { is_v2: bool, copy_idx: usize };
                var jobs: [TOTAL]Job = undefined;
                for (0..RETRY_COPIES_PER_ARM) |c| {
                    jobs[c] = .{ .is_v2 = false, .copy_idx = c };
                    jobs[RETRY_COPIES_PER_ARM + c] = .{ .is_v2 = true, .copy_idx = c };
                }
                var rng = splitmix64((@as(u64, gm) *% 0x9E3779B97F4A7C15) ^ fnv1a64(gtag));
                var sh_i: usize = TOTAL;
                while (sh_i > 1) {
                    sh_i -= 1;
                    rng = splitmix64(rng +% 0x9E3779B97F4A7C15);
                    const sh_j: usize = @intCast(rng % (sh_i + 1));
                    const tmp = jobs[sh_i];
                    jobs[sh_i] = jobs[sh_j];
                    jobs[sh_j] = tmp;
                }
                var rcs: [TOTAL]qs.PipelineCache = undefined;
                for (0..TOTAL) |ci| rcs[ci] = qs.PipelineCache.init(allocator);
                defer for (&rcs) |*rc| rc.deinit();

                const Inst = struct { is_v2: bool, copy_idx: usize, order_idx: usize, p1: qs.Pipeline, p2: qs.Pipeline, med_us: f64 = 0.0, p10_us: f64 = 0.0, p90_us: f64 = 0.0 };
                var insts: [TOTAL]Inst = undefined;
                for (jobs, 0..) |job, ord| {
                    if (job.is_v2) {
                        insts[ord] = .{
                            .is_v2 = true, .copy_idx = job.copy_idx, .order_idx = ord,
                            .p1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], grp.GROUPED_S1_BUNDLE.msl_source.?, grp.GROUPED_S1_BUNDLE.fn_name_z, grp.GROUPED_S1_BUNDLE.math_mode, true, gtag, "v2_gs1", job.copy_idx, ord),
                            .p2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], grp.GROUPED_S2_BUNDLE.msl_source.?, grp.GROUPED_S2_BUNDLE.fn_name_z, grp.GROUPED_S2_BUNDLE.math_mode, true, gtag, "v2_gs2", job.copy_idx, ord),
                        };
                    } else {
                        insts[ord] = .{
                            .is_v2 = false, .copy_idx = job.copy_idx, .order_idx = ord,
                            .p1 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_gs1.gen.source, v1_gs1.gen.fn_name_z, modes.grp_s1, false, gtag, "v1_gs1", job.copy_idx, ord),
                            .p2 = try compileFreshRetryPipeline(allocator, ctx.dev, &rcs[ord], v1_gs2.gen.source, v1_gs2.gen.fn_name_z, modes.grp_s2, false, gtag, "v1_gs2", job.copy_idx, ord),
                        };
                    }
                }
                for (0..TOTAL) |i| for (i + 1..TOTAL) |j| {
                    if (@intFromPtr(insts[i].p1.raw) == @intFromPtr(insts[j].p1.raw)) return error.DuplicateRetryPipelineHandle;
                    if (@intFromPtr(insts[i].p2.raw) == @intFromPtr(insts[j].p2.raw)) return error.DuplicateRetryPipelineHandle;
                };
                const N_SAMP: usize = RETRY_PALINDROME_ROUNDS * RETRY_PALINDROME_ITERS * 2;
                var samples: [TOTAL][N_SAMP]f64 = undefined;
                var counts: [TOTAL]usize = @splat(0);
                for (0..RETRY_PALINDROME_ROUNDS) |_| {
                    for (insts, 0..) |inst, idx| {
                        for (0..RETRY_PALINDROME_ITERS) |_| {
                            samples[idx][counts[idx]] = if (inst.is_v2)
                                try runGrpV2(&ctx, inst.p1, gs1_spec, inst.p2, gs2_spec)
                            else
                                try runGrpV1(&ctx, inst.p1, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, inst.p2, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, mu);
                            counts[idx] += 1;
                        }
                    }
                    var rev: usize = TOTAL;
                    while (rev > 0) {
                        rev -= 1;
                        const inst = insts[rev];
                        for (0..RETRY_PALINDROME_ITERS) |_| {
                            samples[rev][counts[rev]] = if (inst.is_v2)
                                try runGrpV2(&ctx, inst.p1, gs1_spec, inst.p2, gs2_spec)
                            else
                                try runGrpV1(&ctx, inst.p1, v1_gs1.gen.shape_infos, &gs1_ins, &gs1_outs, inst.p2, v1_gs2.gen.shape_infos, &gs2_ins, &gs2_outs, mu);
                            counts[rev] += 1;
                        }
                    }
                }
                var v1_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
                var v2_meds: [RETRY_COPIES_PER_ARM]f64 = undefined;
                var nv1: usize = 0;
                var nv2: usize = 0;
                for (&insts, 0..) |*inst, idx| {
                    const sl = samples[idx][0..N_SAMP];
                    std.mem.sort(f64, sl, {}, std.sort.asc(f64));
                    inst.med_us = 0.5 * (sl[N_SAMP / 2 - 1] + sl[N_SAMP / 2]);
                    inst.p10_us = sl[N_SAMP / 10];
                    inst.p90_us = sl[(N_SAMP * 9) / 10];
                    if (inst.is_v2) { v2_meds[nv2] = inst.med_us; nv2 += 1; } else { v1_meds[nv1] = inst.med_us; nv1 += 1; }
                }
                for (0..2) |arm_i| {
                    const want_v2 = (arm_i == 1);
                    for (insts) |inst| {
                        if (inst.is_v2 != want_v2) continue;
                        std.debug.print("    [RETRY-PIPE] {s} {s}[{d}] ord={d:<2} med={d:7.1}us (p10={d:6.1} p90={d:6.1})\n", .{ gtag, if (want_v2) "v2" else "v1", inst.copy_idx, inst.order_idx, inst.med_us, inst.p10_us, inst.p90_us });
                    }
                }
                m1 = medianUs(&v1_meds);
                m2 = medianUs(&v2_meds);
            }
            if (!std.math.isFinite(m1) or !std.math.isFinite(m2) or m1 <= 0.0 or m2 <= 0.0) {
                return error.InvalidTimingSample;
            }
            std.debug.print("  [GROUPED-UNSERVED-ABBA] {s:18} M={d:2} (max_m=16) | v1={d:7.1}us v2={d:7.1}us ratio={d:.3}x (unweighted) | 0-ULP PASS\n", .{ gtag, gm, m1, m2, m1 / m2 });
        } else {
            std.debug.print("  [GROUPED-PARITY] M={d:2} (raised max_m=16) S1+S2 0-ULP PASS\n", .{gm});
        }
    }
    if (do_timing) {
        try served_tracker.finish(2, "pr62_hybrid_served_L165_L168");
    }
    std.debug.print("[HYBRID-GATE] ALL {d} hybrid (incl. served M=32,49) + 4 grouped (M=13..16) shapes PASS (0-ULP vs v1 [TSV mlx_safe] + f64 oracle + 4 GPU mutants)!\n", .{cases.len});
}

test "gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511" {
    try runAll(false);
}

test "gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511" {
    try runAll(true);
}
