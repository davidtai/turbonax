// SPDX-License-Identifier: Apache-2.0
//! Served-Dispatch Verification & 1-Process M5 Ultra Speed Gate for PR #15
//! (DFlash2 Drafter + M=4..8 MoE + GDN Linear TL=5..8 / Tree TL=3..8 + Q2 LM-Head & Rerank):
//!
//!   Family A — HINT4L MoE M=4..8 (`groups/nax_int8/`, 38,000 calls):
//!     - L9  `hint4l_moe_grouped_gemv_fast` (19,000 calls): M=4,5,8,12 + f64 oracle + GPU mutant
//!     - L10 `hint4l_moe_s2_reuse2`         (19,000 calls): M=4,5,8,12 + f64 oracle + GPU mutant
//!
//!   Family B — GDN Verify Linear TL=5..8 & Branching-Tree TL=3..8 (`groups/gdn/`, 7,670 calls):
//!     - Linear: L70 (TL=5, 1832), L88 (TL=6, 962), L108 (TL=7, 602), L98 (TL=8, 752) + GPU mutant
//!     - Tree:   L87 (TL=3, 992), L85 (TL=4, 1052), L94 (TL=5, 812), L114 (TL=6, 392),
//!               L135 (TL=7, 212), L202 (TL=8, 62) + read-only live state + GPU mutant
//!
//!   Family C — DFlash2 Drafter & Selector (`groups/dflash2/`, 28,660 calls):
//!     - L38/L39 `dyn_conv_v2` s0/s1 (4772 each), L24 `kv_norm_rope` (8977),
//!       L65 `qkv_norm_rope` (2387), L66 `swiglu` (2387),
//!       L64 `attn_part` (2389, + splits=1 SP & f64 SDPA oracle), L63 `attn_merge` (2389),
//!       L117 `edges_probs` (369, + TRUE_MASS=1 & f64 oracle), L172 `scatter_probs` (112),
//!       L174 `sampled_select` (110, + top_k/top_p/min_p/softcap/true_mass) + 10 GPU mutants
//!
//!   Family D — Q2-G64 LM-Head & HINT8 Top-32 Rerank (`groups/nax_int8/`, 1,810 calls):
//!     - L750 `hint8_to_q2_g64` (2, + f64 oracle),
//!       L116/L126 `q2_g64_nax_smallm_lse{1,0}` (371/263),
//!       L173/L177 `q2_g64_gemv_top32_bm3_lse{0,1}` (111/94, + BM=1,2 parity),
//!       L115/L124/L153/L155 `q2_top32_rerank_blk_{lse,nolse_k16}` (381/273/128/126) + 5 GPU mutants
//!
//! Non-circular v1 provenance:
//!   - Families A, B, D compile verbatim in-tree `src/hint4l/moe.metal`, `src/qwen4/epilogue.metal`,
//!     and `src/w8a8/hint8_decode.metal`.
//!   - Family C extracts verbatim Metal sources from `-Dv1-dflash2=<dflash2.zig>`, verifying its
//!     SHA-256 against the pinned digest and failing closed if missing or altered.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const gdn = @import("turbonax_gdn");
const dflash2 = @import("turbonax_dflash2");
const sign_lut = @import("v1_sign_lut");
const harness = @import("gpu_gate_harness.zig");

const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_hint4l_moe_zig = @embedFile("v1_hint4l_moe_zig");
const v1_epilogue_src = @embedFile("v1_epilogue_metal");
const v1_hint8_decode_src = @embedFile("v1_hint8_decode_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");
const v1_dflash2_zig = @embedFile("v1_dflash2_zig");

const PINNED_DFLASH2_SHA256 = "1d61e116974d281f7ac61a6995bdf590a13b739fddf3776f7f51b4e6a6983545";

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;
const medianUs = harness.medianUs;

const GUARD_BYTES: usize = 4096;
const GUARD_FILL: u8 = 0xA5;

const OwnedGuardedTensor = struct {
    buf: qs.Buffer,
    t: qs.Tensor,
    elems: usize,
    data_bytes: usize,
    total_bytes: usize,

    fn slice(self: OwnedGuardedTensor, comptime T: type) []T {
        return self.buf.sliceAs(T, self.elems).?;
    }

    fn deinit(self: *OwnedGuardedTensor) void {
        if (self.buf.sliceAs(u8, self.total_bytes)) |raw| {
            for (raw[self.data_bytes..]) |b| {
                if (b != GUARD_FILL) @panic("PR15 guard tail corrupted");
            }
        }
        self.buf.deinit();
    }
};

fn allocGuardedTensor(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedGuardedTensor {
    var elems: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const data_bytes = @max(@as(usize, 16), elems * dt.byteSize());
    const total_bytes = data_bytes + GUARD_BYTES;
    var buf = try ctx.allocBuffer(total_bytes);
    errdefer buf.deinit();
    if (buf.sliceAs(u8, total_bytes)) |raw| {
        @memset(raw[0..data_bytes], 0);
        @memset(raw[data_bytes..], GUARD_FILL);
    }
    const t = try buf.asTensor(shape, dt);
    return .{
        .buf = buf,
        .t = t,
        .elems = elems,
        .data_bytes = data_bytes,
        .total_bytes = total_bytes,
    };
}

fn recordGateRow(
    tracker: ?*harness.SpeedGateTracker,
    row_line: u32,
    name: []const u8,
    v2_id: []const u8,
    calls: u64,
    v1_us: f64,
    v2_us: f64,
) void {
    if (tracker) |tr| {
        _ = tr.recordRow(row_line, name, v2_id, v1_us, v2_us, @floatFromInt(calls));
    }
}

const ABBA_WARMUP = harness.ABBA_WARMUP;
const ABBA_ROUNDS = harness.ABBA_ROUNDS;
const ABBA_ITERS_PER_ROUND = harness.ABBA_ITERS_PER_ROUND;
const MIN_WARMUP_US: f64 = 60_000.0;

// ── Shared helpers ──

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn fillF16(dst: []f16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = @floatCast((u * 2.0 - 1.0) * mag);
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

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const q: i32 = @as(i32, @intCast(s % 251)) - 125;
        v.* = @intCast(q);
    }
}

fn fillU64(dst: []u64, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        v.* = s;
    }
}

fn scalarView(base: qs.Tensor) !qs.Tensor {
    var v = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), &.{}, base.dtype);
    v.owner = base.owner;
    return v;
}

const CompiledV1 = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *CompiledV1, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn dispatchV1Custom(
    ctx: *qs.Context,
    v1: *const CompiledV1,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg: [3]u32,
    timed: bool,
) !f64 {
    var cb = try ctx.beginCommandBuffer(timed);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        v1.pso,
        v1.gen.shape_infos,
        ins,
        outs,
        grid_threads,
        tg,
        null,
    );
    enc.end();
    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
}

fn runAbbaPair(
    v1_ctx: anytype,
    comptime runV1: fn (@TypeOf(v1_ctx), bool) anyerror!f64,
    v2_ctx: anytype,
    comptime runV2: fn (@TypeOf(v2_ctx), bool) anyerror!f64,
) !struct { v1_us: f64, v2_us: f64 } {
    var warm_us: f64 = 0.0;
    var warm_iters: usize = 0;
    while (warm_iters < ABBA_WARMUP or warm_us < MIN_WARMUP_US) : (warm_iters += 1) {
        warm_us += try runV1(v1_ctx, true);
        warm_us += try runV2(v2_ctx, true);
        if (warm_iters >= 4000) break;
    }
    var v1_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var v2_samples: [ABBA_ROUNDS * ABBA_ITERS_PER_ROUND * 2]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;
    for (0..ABBA_ROUNDS) |_| {
        for (0..ABBA_ITERS_PER_ROUND) |_| { v1_samples[n1] = try runV1(v1_ctx, true); n1 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v2_samples[n2] = try runV2(v2_ctx, true); n2 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v2_samples[n2] = try runV2(v2_ctx, true); n2 += 1; }
        for (0..ABBA_ITERS_PER_ROUND) |_| { v1_samples[n1] = try runV1(v1_ctx, true); n1 += 1; }
    }
    return .{ .v1_us = medianUs(v1_samples[0..n1]), .v2_us = medianUs(v2_samples[0..n2]) };
}

fn checkExactBytes(name: []const u8, v1: []const u8, v2: []const u8) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PR15 MISMATCH {s}] byte={d} v1=0x{x:0>2} v2=0x{x:0>2}\n", .{ name, i, a, b });
            return error.BitMismatch;
        }
    }
}

fn checkExactU16(name: []const u8, v1: []const u16, v2: []const u16) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PR15 MISMATCH {s}] idx={d} v1=0x{x:0>4} ({d:.6}) v2=0x{x:0>4} ({d:.6})\n", .{
                name, i, a, bf16BitsToF32(a), b, bf16BitsToF32(b),
            });
            return error.BitMismatch;
        }
    }
}

fn checkExactU32(name: []const u8, v1: []const u32, v2: []const u32) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PR15 MISMATCH {s}] idx={d} v1=0x{x:0>8} ({d:.6}) v2=0x{x:0>8} ({d:.6})\n", .{
                name, i, a, @as(f32, @bitCast(a)), b, @as(f32, @bitCast(b)),
            });
            return error.BitMismatch;
        }
    }
}

// ── Verbatim Zig multiline string extractor (for `src/hint4l/moe.zig` and `dflash2.zig`) ──

fn verifyDflash2Digest() !void {
    if (v1_dflash2_zig.len == 0) {
        std.debug.print("[PR15-GATE] FAIL: MissingV1Dflash2Source — pass -Dv1-dflash2=<path to dflash2.zig>\n", .{});
        return error.MissingV1Dflash2Source;
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(v1_dflash2_zig, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &hex, PINNED_DFLASH2_SHA256)) {
        std.debug.print("[PR15-GATE] FAIL: V1Dflash2DigestMismatch got={s} want={s}\n", .{ hex, PINNED_DFLASH2_SHA256 });
        return error.V1Dflash2DigestMismatch;
    }
}

/// Extract the first contiguous Zig `\\...` multiline string literal appearing after `anchor` in `src`.
fn extractZigMultilineAfter(allocator: std.mem.Allocator, src: []const u8, anchor: []const u8) ![]u8 {
    const pos = std.mem.indexOf(u8, src, anchor) orelse return error.MissingSourceAnchor;
    const rest = src[pos + anchor.len ..];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var started = false;
    var it = std.mem.splitScalar(u8, rest, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "\\\\")) {
            started = true;
            const body = std.mem.trimEnd(u8, trimmed[2..], "\r");
            try out.appendSlice(allocator, body);
            try out.append(allocator, '\n');
        } else if (started) {
            break;
        }
    }
    if (out.items.len == 0) return error.EmptyExtractedSource;
    return out.toOwnedSlice(allocator);
}

fn extractH4lFastHeader(allocator: std.mem.Allocator) ![]u8 {
    return extractZigMultilineAfter(allocator, v1_hint4l_moe_zig, "const H4L_FAST_HEADER");
}

fn compileV1Dflash2Custom(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    header: []const u8,
    source: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    tmpls: []const qs.custom_kernel.TemplateBinding,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
) !CompiledV1 {
    var gen = try qs.custom_kernel.generateSource(
        allocator,
        .{
            .name = name,
            .input_names = in_names,
            .output_names = out_names,
            .source = source,
            .header = header,
            .atomic_outputs = false,
        },
        ins,
        outs,
        tmpls,
    );
    errdefer gen.deinit(allocator);
    const pso = ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, .mlx_safe) catch |err| {
        std.debug.print("[PR15-V1-COMPILE-FAIL] name={s} err={s}\n", .{ name, @errorName(err) });
        return err;
    };
    return .{ .gen = gen, .pso = pso };
}

fn replaceUniqueSource(
    allocator: std.mem.Allocator,
    src: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + needle.len, needle) != null) return error.MutantNeedleAmbiguous;
    var out = try allocator.alloc(u8, src.len - needle.len + replacement.len);
    @memcpy(out[0..first], src[0..first]);
    @memcpy(out[first .. first + replacement.len], replacement);
    @memcpy(out[first + replacement.len ..], src[first + needle.len ..]);
    return out;
}

fn compileMutantBundle(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingBundleSource;
    const mutated = try replaceUniqueSource(allocator, src, needle, replacement);
    defer allocator.free(mutated);
    return ctx.pipelines.getOrCompile(ctx.dev, mutated, bundle.fn_name_z, bundle.math_mode) catch |err| {
        std.debug.print("[PR15-MUT-COMPILE-FAIL] fn={s} err={s}\n", .{ bundle.fn_name_z, @errorName(err) });
        return err;
    };
}

// =============================================================================
// Family A: HINT4L MoE M=4..8 (`L9` S1, `L10` S2)
// =============================================================================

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

fn buildGroupedRouting(
    allocator: std.mem.Allocator,
    m: u32,
    e_cnt: u32,
    active_exp: []u32,
    exp_off: []u32,
    num_active: []u32,
    sorted_pair: []u32,
    seed: u64,
) !void {
    const k_top: u32 = 8;
    const total_pairs: usize = @as(usize, m) * k_top;
    // Plant one heavy expert with >= 9 pairs (exercising 8-pair main loop + 4-pair tail),
    // one expert with 3 pairs, and spread the remaining pairs deterministically.
    var pair_exp = try allocator.alloc(u32, total_pairs);
    defer allocator.free(pair_exp);
    var s = seed;
    for (0..m) |tok| {
        for (0..k_top) |slot| {
            const p = tok * k_top + slot;
            if (slot == 0) {
                pair_exp[p] = 0; // hot expert (count == m, >= 8 when m >= 8)
            } else if (slot == 1 and tok < 3) {
                pair_exp[p] = 1; // 3-pair expert
            } else {
                s = splitmix64(s +% 0x9E3779B97F4A7C15);
                pair_exp[p] = @intCast((s % (e_cnt - 2)) + 2);
            }
        }
    }
    var counts = try allocator.alloc(u32, e_cnt);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (pair_exp) |ex| counts[ex] += 1;

    var u: u32 = 0;
    var off: u32 = 0;
    for (0..e_cnt) |ex| {
        if (counts[ex] == 0) continue;
        active_exp[u] = @intCast(ex);
        exp_off[u] = off;
        for (pair_exp, 0..) |pex, pid| {
            if (pex == ex) {
                sorted_pair[off] = @intCast(pid);
                off += 1;
            }
        }
        u += 1;
    }
    exp_off[u] = off;
    num_active[0] = u;
}

fn runFamilyA(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    h4l_hdr: []const u8,
    do_timing: bool,
    tracker: ?*harness.SpeedGateTracker,
) !void {
    const grp = nax_int8.hint4l_moe_grouped;
    const pso_s1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, grp.GROUPED_S1_BUNDLE);
    const pso_s2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, grp.GROUPED_S2_BUNDLE);

    const e_cnt: u32 = 32; // compact expert pool covering active experts in 0..31 (max_u == 32 at M=4)
    const s1_k: u32 = 2048;
    const s1_n: u32 = 1024;
    const s2_k: u32 = 512;
    const s2_n: u32 = 2048;

    var w1 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 2) }, .uint8);
    defer w1.deinit();
    var ms1 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .uint64);
    defer ms1.deinit();
    var ws1 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .float32);
    defer ws1.deinit();
    fillU8(w1.slice(u8), 0xA101);
    fillU64(ms1.slice(u64), 0xA102);
    fillF32(ws1.slice(f32), 0xA103, 0.008);

    var w2 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 2) }, .uint8);
    defer w2.deinit();
    var ms2 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 256) }, .uint64);
    defer ms2.deinit();
    var ws2 = try allocGuardedTensor(ctx, &.{ @intCast(e_cnt), @intCast(s2_n), @intCast(s2_k / 256) }, .float32);
    defer ws2.deinit();
    fillU8(w2.slice(u8), 0xA201);
    fillU64(ms2.slice(u64), 0xA202);
    fillF32(ws2.slice(f32), 0xA203, 0.008);

    const hdr_s1 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n", .{h4l_hdr});
    defer allocator.free(hdr_s1);
    const hdr_s2 = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n{s}\n", .{h4l_hdr});
    defer allocator.free(hdr_s2);

    const test_ms = [_]u32{ 4, 5, 8, 12 };
    for (test_ms) |m| {
        const tp: u32 = m * 8;
        const max_u: u32 = @min(tp, e_cnt);
        var x1 = try allocGuardedTensor(ctx, &.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
        defer x1.deinit();
        var x2 = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s2_k) }, .bfloat16);
        defer x2.deinit();
        var active_exp = try allocGuardedTensor(ctx, &.{@intCast(max_u)}, .uint32);
        defer active_exp.deinit();
        var exp_off = try allocGuardedTensor(ctx, &.{@intCast(max_u + 1)}, .uint32);
        defer exp_off.deinit();
        var num_active = try allocGuardedTensor(ctx, &.{1}, .uint32);
        defer num_active.deinit();
        var sorted_pair = try allocGuardedTensor(ctx, &.{@intCast(tp)}, .uint32);
        defer sorted_pair.deinit();
        var scores_f32 = try allocGuardedTensor(ctx, &.{1}, .float32);
        defer scores_f32.deinit();
        var scores_bf16 = try allocGuardedTensor(ctx, &.{@intCast(tp)}, .bfloat16);
        defer scores_bf16.deinit();
        var y1_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s1_n) }, .bfloat16);
        defer y1_v1.deinit();
        var y1_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s1_n) }, .bfloat16);
        defer y1_v2.deinit();
        var y2_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s2_n) }, .bfloat16);
        defer y2_v1.deinit();
        var y2_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s2_n) }, .bfloat16);
        defer y2_v2.deinit();

        fillBf16(x1.slice(u16), 0xA300 + m, 0.5);
        fillBf16(x2.slice(u16), 0xA400 + m, 0.5);
        scores_f32.slice(f32)[0] = 1.0;
        fillBf16(scores_bf16.slice(u16), 0xA500 + m, 0.4);
        try buildGroupedRouting(allocator, m, e_cnt, active_exp.slice(u32), exp_off.slice(u32), num_active.slice(u32), sorted_pair.slice(u32), 0xA600 + m);

        // Compile & verify L9 (S1)
        const s1_ins = [_]qs.Tensor{ x1.t, w1.t, ms1.t, ws1.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores_f32.t };
        const s1_outs_v1 = [_]qs.Tensor{y1_v1.t};
        const s1_in_names = [_][]const u8{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" };
        var v1_s1 = try compileV1Dflash2Custom(allocator, ctx, "hint4l_moe_grouped_gemv_fast", hdr_s1, v1_hint4l_moe_src, &s1_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .float32 } },
            .{ .name = "K", .value = .{ .int = s1_k } },
            .{ .name = "N", .value = .{ .int = s1_n } },
            .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 1 } },
            .{ .name = "APPLY_SCORE", .value = .{ .int = 0 } },
            .{ .name = "S2_ITERS", .value = .{ .int = 1 } },
        }, &s1_ins, &s1_outs_v1);
        defer v1_s1.deinit(allocator);

        const s1_spec: grp.Hint4lGroupedS1Spec = .{
            .x_rot = x1.t, .w = w1.t, .ms = ms1.t, .ws = ws1.t,
            .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t, .sorted_pair = sorted_pair.t, .y = y1_v2.t,
        };
        const s1_grid_threads = [3]u32{ 32, 64 * 8, max_u };
        const s1_tg = [3]u32{ 32, 8, 1 };
        _ = try dispatchV1Custom(ctx, &v1_s1, &s1_ins, &s1_outs_v1, s1_grid_threads, s1_tg, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, pso_s1, s1_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU16("L9_grouped_s1", y1_v1.slice(u16), y1_v2.slice(u16));

        // Compile & verify L10 (S2)
        const s2_ins = [_]qs.Tensor{ x2.t, w2.t, ms2.t, ws2.t, active_exp.t, exp_off.t, num_active.t, sorted_pair.t, scores_bf16.t };
        const s2_outs_v1 = [_]qs.Tensor{y2_v1.t};
        var v1_s2 = try compileV1Dflash2Custom(allocator, ctx, "hint4l_moe_s2_reuse2", hdr_s2, v1_hint4l_moe_src, &s1_in_names, &.{"Y"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = s2_k } },
            .{ .name = "N", .value = .{ .int = s2_n } },
            .{ .name = "K_TOP", .value = .{ .int = 8 } },
            .{ .name = "IS_STAGE1", .value = .{ .int = 0 } },
            .{ .name = "APPLY_SCORE", .value = .{ .int = 1 } },
            .{ .name = "S2_ITERS", .value = .{ .int = 2 } },
        }, &s2_ins, &s2_outs_v1);
        defer v1_s2.deinit(allocator);

        const s2_spec: grp.Hint4lGroupedS2Spec = .{
            .x_rot = x2.t, .w = w2.t, .ms = ms2.t, .ws = ws2.t,
            .active_exp = active_exp.t, .exp_off = exp_off.t, .num_active = num_active.t, .sorted_pair = sorted_pair.t, .scores = scores_bf16.t, .y = y2_v2.t,
        };
        _ = try dispatchV1Custom(ctx, &v1_s2, &s2_ins, &s2_outs_v1, s1_grid_threads, s1_tg, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, pso_s2, s2_spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU16("L10_grouped_s2", y2_v1.slice(u16), y2_v2.slice(u16));

        // f64 oracle spot-check at M=4 on active expert 0, pair 0, rows 0..3
        if (m == 4) {
            const p0 = sorted_pair.slice(u32)[0];
            const tok = p0 / 8;
            const ex = active_exp.slice(u32)[0];
            for (0..4) |n_idx| {
                var acc: f64 = 0.0;
                for (0..8) |blk| {
                    const ms_val = ms1.slice(u64)[(@as(usize, ex) * s1_n + n_idx) * 8 + blk];
                    const ws_val: f64 = ws1.slice(f32)[(@as(usize, ex) * s1_n + n_idx) * 8 + blk];
                    var blk_dot: f64 = 0.0;
                    for (0..16) |g16| {
                        const m4: usize = @intCast((ms_val >> @intCast(g16 * 4)) & 0xF);
                        const w_off = (@as(usize, ex) * s1_n + n_idx) * (s1_k / 2) + blk * 128 + g16 * 8;
                        for (0..16) |jj| {
                            const bv = w1.slice(u8)[w_off + (jj >> 1)];
                            const nib: usize = if ((jj & 1) == 0) (bv & 0xF) else (bv >> 4);
                            const xv: f64 = bf16BitsToF32(x1.slice(u16)[tok * s1_k + blk * 256 + g16 * 16 + jj]);
                            blk_dot += H4_LUT_G16[m4 * 16 + nib] * xv;
                        }
                    }
                    acc += blk_dot * ws_val;
                }
                const got: f64 = bf16BitsToF32(y1_v2.slice(u16)[p0 * s1_n + n_idx]);
                try std.testing.expect(@abs(got - acc) <= @max(@as(f64, 0.05), @abs(acc) * 0.02));
            }

            // GPU kernel mutants for L9 & L10
            const mut_s1 = try compileMutantBundle(allocator, ctx, grp.GROUPED_S1_BUNDLE, "x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));", "x0 = -float4(as_type<metal::vec<bfloat, 4>>(u0.xy));");
            const mut_s2 = try compileMutantBundle(allocator, ctx, grp.GROUPED_S2_BUNDLE, "v_ *= float(SCORES[id_]);", "v_ *= float(SCORES[id_]) * 0.5f;");
            var y1_m = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s1_n) }, .bfloat16);
            defer y1_m.deinit();
            var y2_m = try allocGuardedTensor(ctx, &.{ @intCast(tp), @intCast(s2_n) }, .bfloat16);
            defer y2_m.deinit();
            var s1_mspec = s1_spec; s1_mspec.y = y1_m.t;
            var s2_mspec = s2_spec; s2_mspec.y = y2_m.t;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, mut_s1, s1_mspec);
                _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, mut_s2, s2_mspec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, y1_v1.slice(u16), y1_m.slice(u16)));
            try std.testing.expect(!std.mem.eql(u16, y2_v1.slice(u16), y2_m.slice(u16)));

            // Modal M=4 timing (L9: 19,000 calls, L10: 19,000 calls)
            if (do_timing) {
                const V1Ctx = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2S1Ctx = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: grp.Hint4lGroupedS1Spec };
                const V2S2Ctx = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: grp.Hint4lGroupedS2Spec };
                const r1 = try runAbbaPair(
                    V1Ctx{ .ctx = ctx, .v1 = &v1_s1, .ins = &s1_ins, .outs = &s1_outs_v1, .g = s1_grid_threads, .tg = s1_tg },
                    struct { fn f(c: V1Ctx, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2S1Ctx{ .ctx = ctx, .pso = pso_s1, .spec = s1_spec },
                    struct { fn f(c: V2S1Ctx, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        _ = try grp.encodeHint4lMoeGroupedS1WithPso(&enc, c.pso, c.spec);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,9, "hint4l_moe_grouped_gemv_fast", "nax_int8_hint4l_moe_grouped_gemv_fast_bf16", 19000, r1.v1_us, r1.v2_us);

                const r2 = try runAbbaPair(
                    V1Ctx{ .ctx = ctx, .v1 = &v1_s2, .ins = &s2_ins, .outs = &s2_outs_v1, .g = s1_grid_threads, .tg = s1_tg },
                    struct { fn f(c: V1Ctx, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2S2Ctx{ .ctx = ctx, .pso = pso_s2, .spec = s2_spec },
                    struct { fn f(c: V2S2Ctx, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        _ = try grp.encodeHint4lMoeGroupedS2WithPso(&enc, c.pso, c.spec);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,10, "hint4l_moe_s2_reuse2", "nax_int8_hint4l_moe_s2_reuse2_bf16", 19000, r2.v1_us, r2.v2_us);
            }
        }
    }
    std.debug.print("[PR15-A] PASS: L9/L10 M=4,5,8,12 0-ULP + f64 oracle + 2 GPU mutants\n", .{});
}

// =============================================================================
// Family B: GDN Verify Linear TL=5..8 & Branching-Tree TL=3..8
// =============================================================================

fn runOneGdnVerify(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    tl: u32,
    is_tree: bool,
    record_line: u32,
    row_name: []const u8,
    calls: u64,
    do_mutant: bool,
    do_timing: bool,
    tracker: ?*harness.SpeedGateTracker,
) !void {
    const k_dim: u32 = 2048;
    const c_dim: u32 = 8192;
    const qs_stride: u32 = 12288;
    const z_off: u32 = 8192;
    const z_stride: u32 = 12288;
    const eps: f32 = 1e-6;
    const eps_bits_i32: i32 = @bitCast(eps);

    var qkv = try allocGuardedTensor(ctx, &.{ @intCast(tl), @intCast(qs_stride) }, .bfloat16);
    defer qkv.deinit();
    var x_in = try allocGuardedTensor(ctx, &.{ @intCast(tl), @intCast(k_dim) }, .bfloat16);
    defer x_in.deinit();
    var w_ab = try allocGuardedTensor(ctx, &.{ @intCast(k_dim), 64 }, .bfloat16);
    defer w_ab.deinit();
    var conv_state = try allocGuardedTensor(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    defer conv_state.deinit();
    var state_in = try allocGuardedTensor(ctx, &.{ 1, 32, 128, 128 }, .bfloat16);
    defer state_in.deinit();
    var conv_w = try allocGuardedTensor(ctx, &.{ @intCast(c_dim), 4 }, .bfloat16);
    defer conv_w.deinit();
    var a_log = try allocGuardedTensor(ctx, &.{32}, .bfloat16);
    defer a_log.deinit();
    var dt_bias = try allocGuardedTensor(ctx, &.{32}, .bfloat16);
    defer dt_bias.deinit();
    var q_sc = try allocGuardedTensor(ctx, &.{1}, .bfloat16);
    defer q_sc.deinit();
    var k_sc = try allocGuardedTensor(ctx, &.{1}, .bfloat16);
    defer k_sc.deinit();
    var parents = try allocGuardedTensor(ctx, &.{@intCast(if (is_tree) 6 * tl else 1)}, .int32);
    defer parents.deinit();
    var norm_w = try allocGuardedTensor(ctx, &.{128}, .bfloat16);
    defer norm_w.deinit();

    fillBf16(qkv.slice(u16), 0xB100 + tl, 0.3);
    fillBf16(x_in.slice(u16), 0xB200 + tl, 0.3);
    fillBf16(w_ab.slice(u16), 0xB300 + tl, 0.05);
    fillBf16(conv_state.slice(u16), 0xB400 + tl, 0.25);
    fillBf16(state_in.slice(u16), 0xB500 + tl, 0.15);
    fillBf16(conv_w.slice(u16), 0xB600 + tl, 0.2);
    fillBf16(a_log.slice(u16), 0xB700 + tl, 0.4);
    fillBf16(dt_bias.slice(u16), 0xB800 + tl, 0.3);
    q_sc.slice(u16)[0] = f32ToBf16Bits(0.08838835);
    k_sc.slice(u16)[0] = f32ToBf16Bits(0.08838835);
    fillBf16(norm_w.slice(u16), 0xB900 + tl, 1.0);

    // Build realistic branching tree for `parents[6 * TL]` (root 0, two branches from 0, deep chain, kept internal nodes).
    if (is_tree) {
        const ps = parents.slice(i32);
        // [0..TL): parent indices (0 -> -1, 1 -> 0, 2 -> 0, 3 -> 1, 4 -> 2, 5 -> 3, 6 -> 4, 7 -> 5)
        for (0..tl) |t| {
            ps[t] = if (t == 0) -1 else if (t <= 2) 0 else @intCast(t - 2);
        }
        // [TL..5*TL): 4 conv taps in [0 .. 3 + TL - 1] (0..2 = live conv_state, 3.. = new nodes)
        for (0..tl) |t| {
            var chain: [4]i32 = .{ 0, 1, 2, @intCast(3 + t) };
            var cur: i32 = ps[t];
            var slot: usize = 3;
            while (slot > 0) {
                slot -= 1;
                if (cur >= 0) {
                    chain[slot] = 3 + cur;
                    cur = ps[@intCast(cur)];
                } else {
                    chain[slot] = @intCast(slot);
                }
            }
            for (0..4) |k| ps[tl + t * 4 + k] = chain[k];
        }
        // [5*TL..6*TL): keep flags (1 for any node that has children!)
        for (0..tl) |t| ps[5 * tl + t] = 0;
        for (1..tl) |t| {
            const par: usize = @intCast(ps[t]);
            ps[5 * tl + par] = 1;
        }
    } else {
        parents.slice(i32)[0] = -1;
    }

    // Snapshot live state to prove verify never writes live state.
    const cs_snap = try allocator.dupe(u16, conv_state.slice(u16));
    defer allocator.free(cs_snap);
    const st_snap = try allocator.dupe(u16, state_in.slice(u16));
    defer allocator.free(st_snap);

    var xrot_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 4096 }, .bfloat16);
    defer xrot_v1.deinit();
    var pk_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 16, 128 }, .float32);
    defer pk_v1.deinit();
    var pv_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 32, 128 }, .float32);
    defer pv_v1.deinit();
    var pg_v1 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 32, 2 }, .float32);
    defer pg_v1.deinit();
    var cin_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(3 + tl), @intCast(c_dim) }, .bfloat16);
    defer cin_v1.deinit();
    var cout_v1 = try allocGuardedTensor(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    defer cout_v1.deinit();
    var sout_v1 = try allocGuardedTensor(ctx, &.{ 1, 32, 128, 128 }, .bfloat16);
    defer sout_v1.deinit();

    var xrot_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 4096 }, .bfloat16);
    defer xrot_v2.deinit();
    var pk_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 16, 128 }, .float32);
    defer pk_v2.deinit();
    var pv_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 32, 128 }, .float32);
    defer pv_v2.deinit();
    var pg_v2 = try allocGuardedTensor(ctx, &.{ @intCast(tl), 32, 2 }, .float32);
    defer pg_v2.deinit();
    var cin_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(3 + tl), @intCast(c_dim) }, .bfloat16);
    defer cin_v2.deinit();
    var cout_v2 = try allocGuardedTensor(ctx, &.{ 1, 3, @intCast(c_dim) }, .bfloat16);
    defer cout_v2.deinit();
    var sout_v2 = try allocGuardedTensor(ctx, &.{ 1, 32, 128, 128 }, .bfloat16);
    defer sout_v2.deinit();

    const q_sc_s = try scalarView(q_sc.t);
    const k_sc_s = try scalarView(k_sc.t);
    const v1_ins = [_]qs.Tensor{ qkv.t, x_in.t, w_ab.t, conv_state.t, state_in.t, conv_w.t, a_log.t, dt_bias.t, q_sc_s, k_sc_s, parents.t, qkv.t, norm_w.t };
    const v1_in_names = [_][]const u8{ "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w" };
    const v1_outs_lin = [_]qs.Tensor{ xrot_v1.t, pk_v1.t, pv_v1.t, pg_v1.t, cin_v1.t, cout_v1.t, sout_v1.t };
    const v1_outs_tree = [_]qs.Tensor{ xrot_v1.t, pk_v1.t, pv_v1.t, pg_v1.t, cin_v1.t };
    const v1_out_names_lin = [_][]const u8{ "x_rot", "pk", "pv", "pg", "conv_in", "conv_out", "state_out" };
    const v1_out_names_tree = [_][]const u8{ "x_rot", "pk", "pv", "pg", "conv_in" };

    const v1_hdr = try std.fmt.allocPrint(allocator, "{s}#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT {d}\n", .{ sign_lut.SIGN_LUT_HEADER, if (is_tree) @as(u32, 0) else @as(u32, 2) });
    defer allocator.free(v1_hdr);
    var v1_k = try compileV1Dflash2Custom(
        allocator,
        ctx,
        if (is_tree) "tnx_gdn_verify_1disp_fused_ab" else "tnx_gdn_verify_1disp_fused_ab_final",
        v1_hdr,
        v1_epilogue_src,
        &v1_in_names,
        if (is_tree) &v1_out_names_tree else &v1_out_names_lin,
        &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GT", .value = .{ .dtype = .float32 } },
            .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "ROT_T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = 16 } },
            .{ .name = "HV", .value = .{ .int = 32 } },
            .{ .name = "DK", .value = .{ .int = 128 } },
            .{ .name = "DV", .value = .{ .int = 128 } },
            .{ .name = "C", .value = .{ .int = c_dim } },
            .{ .name = "TL", .value = .{ .int = @intCast(tl) } },
            .{ .name = "QS", .value = .{ .int = qs_stride } },
            .{ .name = "LINEAR", .value = .{ .int = @intFromBool(!is_tree) } },
            .{ .name = "Z_OFF", .value = .{ .int = z_off } },
            .{ .name = "Z_STRIDE", .value = .{ .int = z_stride } },
            .{ .name = "EPS_BITS", .value = .{ .int = eps_bits_i32 } },
            .{ .name = "K", .value = .{ .int = k_dim } },
        },
        &v1_ins,
        if (is_tree) &v1_outs_tree else &v1_outs_lin,
    );
    defer v1_k.deinit(allocator);

    const grid_th = [3]u32{ 32, 16 * 32, 1 };
    const tg = [3]u32{ 32, 32, 1 };
    _ = try dispatchV1Custom(ctx, &v1_k, &v1_ins, if (is_tree) &v1_outs_tree else &v1_outs_lin, grid_th, tg, false);

    const bundle = if (is_tree) try gdn.verify_1disp.treeBundleForTl(tl) else try gdn.verify_1disp.bundleForTl(tl);
    const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);

    if (is_tree) {
        const spec: gdn.verify_1disp.Verify1DispTreeSpec = .{
            .qkv = qkv.t, .x_in = x_in.t, .w_ab = w_ab.t, .conv_state = conv_state.t, .state_in = state_in.t,
            .conv_w = conv_w.t, .a_log = a_log.t, .dt_bias = dt_bias.t, .q_scale = q_sc_s, .k_scale = k_sc_s,
            .parents = parents.t, .z_buf = qkv.t, .norm_w = norm_w.t,
            .x_rot = xrot_v2.t, .pk = pk_v2.t, .pv = pv_v2.t, .pg = pg_v2.t, .conv_in = cin_v2.t,
            .z_off = z_off, .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso_v2, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU32("gdn_tree_pk", pk_v1.slice(u32), pk_v2.slice(u32));
        try checkExactU32("gdn_tree_pv", pv_v1.slice(u32), pv_v2.slice(u32));
        try checkExactU32("gdn_tree_pg", pg_v1.slice(u32), pg_v2.slice(u32));
        try checkExactU16("gdn_tree_cin", cin_v1.slice(u16), cin_v2.slice(u16));
        try checkExactU16(row_name, xrot_v1.slice(u16), xrot_v2.slice(u16));
        try checkExactU16("gdn_tree_live_cs", cs_snap, conv_state.slice(u16));
        try checkExactU16("gdn_tree_live_st", st_snap, state_in.slice(u16));

        if (do_mutant) {
            const pso_m = try compileMutantBundle(allocator, ctx, bundle, "tap3 = load_tap(b.qs__op_parents[TL + t * 4 + 3]);", "tap3 = load_tap(0);");
            var xrot_m = try allocGuardedTensor(ctx, &.{ @intCast(tl), 4096 }, .bfloat16);
            defer xrot_m.deinit();
            var mspec = spec; mspec.x_rot = xrot_m.t;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, pso_m, mspec);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expect(!std.mem.eql(u16, xrot_v1.slice(u16), xrot_m.slice(u16)));
        }

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: gdn.verify_1disp.Verify1DispTreeSpec };
            const r = try runAbbaPair(
                V1C{ .ctx = ctx, .v1 = &v1_k, .ins = &v1_ins, .outs = &v1_outs_tree, .g = grid_th, .tg = tg },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try gdn.verify_1disp.encodeVerify1DispTreeWithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
            recordGateRow(tracker,record_line, row_name, bundle.fn_name_z, calls, r.v1_us, r.v2_us);
        }
    } else {
        const spec: gdn.verify_1disp.Verify1DispSpec = .{
            .qkv = qkv.t, .x_in = x_in.t, .w_ab = w_ab.t, .conv_state = conv_state.t, .state_in = state_in.t,
            .conv_w = conv_w.t, .a_log = a_log.t, .dt_bias = dt_bias.t, .q_scale = q_sc_s, .k_scale = k_sc_s,
            .z_buf = qkv.t, .norm_w = norm_w.t,
            .x_rot = xrot_v2.t, .pk = pk_v2.t, .pv = pv_v2.t, .pg = pg_v2.t, .conv_in = cin_v2.t,
            .conv_out = cout_v2.t, .state_out = sout_v2.t,
            .z_off = z_off, .eps = eps,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, pso_v2, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU16("gdn_lin_xrot", xrot_v1.slice(u16), xrot_v2.slice(u16));
        try checkExactU32("gdn_lin_pk", pk_v1.slice(u32), pk_v2.slice(u32));
        try checkExactU32("gdn_lin_pv", pv_v1.slice(u32), pv_v2.slice(u32));
        try checkExactU32("gdn_lin_pg", pg_v1.slice(u32), pg_v2.slice(u32));
        try checkExactU16("gdn_lin_cin", cin_v1.slice(u16), cin_v2.slice(u16));
        try checkExactU16("gdn_lin_cout", cout_v1.slice(u16), cout_v2.slice(u16));
        try checkExactU16("gdn_lin_sout", sout_v1.slice(u16), sout_v2.slice(u16));
        try checkExactU16("gdn_lin_live_cs", cs_snap, conv_state.slice(u16));
        try checkExactU16("gdn_lin_live_st", st_snap, state_in.slice(u16));

        if (do_mutant) {
            const pso_m = try compileMutantBundle(allocator, ctx, bundle, "const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f);", "const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f) * 0.5f;");
            var xrot_m = try allocGuardedTensor(ctx, &.{ @intCast(tl), 4096 }, .bfloat16);
            defer xrot_m.deinit();
            var mspec = spec; mspec.x_rot = xrot_m.t;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, pso_m, mspec);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expect(!std.mem.eql(u16, xrot_v1.slice(u16), xrot_m.slice(u16)));
        }

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: gdn.verify_1disp.Verify1DispSpec };
            const r = try runAbbaPair(
                V1C{ .ctx = ctx, .v1 = &v1_k, .ins = &v1_ins, .outs = &v1_outs_lin, .g = grid_th, .tg = tg },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    _ = try gdn.verify_1disp.encodeVerify1DispWithPso(&enc, c.pso, c.spec);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
            recordGateRow(tracker,record_line, row_name, bundle.fn_name_z, calls, r.v1_us, r.v2_us);
        }
    }
}

fn runFamilyB(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    // Linear TL=5..8
    try runOneGdnVerify(allocator, ctx, 5, false, 70, "gdn_verify_lin_tl5", 1832, true, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 6, false, 88, "gdn_verify_lin_tl6", 962, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 7, false, 108, "gdn_verify_lin_tl7", 602, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 8, false, 98, "gdn_verify_lin_tl8", 752, false, do_timing, tracker);
    // Branching-tree TL=3..8
    try runOneGdnVerify(allocator, ctx, 3, true, 87, "gdn_verify_tree_tl3", 992, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 4, true, 85, "gdn_verify_tree_tl4", 1052, true, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 5, true, 94, "gdn_verify_tree_tl5", 812, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 6, true, 114, "gdn_verify_tree_tl6", 392, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 7, true, 135, "gdn_verify_tree_tl7", 212, false, do_timing, tracker);
    try runOneGdnVerify(allocator, ctx, 8, true, 202, "gdn_verify_tree_tl8", 62, false, do_timing, tracker);
    std.debug.print("[PR15-B] PASS: GDN linear TL=5..8 + tree TL=3..8 0-ULP + live-state RO + 2 GPU mutants\n", .{});
}

// =============================================================================
// Family C: DFlash2 Drafter & Selector (L38, L39, L24, L65, L66, L64+SP, L63, L117, L172, L174)
// =============================================================================

fn runFamilyC(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    try verifyDflash2Digest();

    const attn_hdr = "#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n";
    const simd_hdr = "#include <metal_simdgroup>\n";

    // 1. DynConv V2 (L38 s0, L39 s1)
    {
        const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DYN_CONV_V2_SOURCE:");
        defer allocator.free(src);
        const l_len: u32 = 8;
        var x = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 2048 }, .bfloat16);
        defer x.deinit();
        var dyn = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 512 }, .bfloat16);
        defer dyn.deinit();
        var base = try allocGuardedTensor(ctx, &.{ 2, 2, 2048 }, .bfloat16);
        defer base.deinit();
        var res = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 2048 }, .bfloat16);
        defer res.deinit();
        var y_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 2048 }, .bfloat16);
        defer y_v1.deinit();
        var y_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 2048 }, .bfloat16);
        defer y_v2.deinit();
        fillBf16(x.slice(u16), 0xC101, 0.5);
        fillBf16(dyn.slice(u16), 0xC102, 0.25);
        fillBf16(base.slice(u16), 0xC103, 0.25);
        fillBf16(res.slice(u16), 0xC104, 0.5);

        const ins = [_]qs.Tensor{ x.t, dyn.t, base.t, res.t };
        const outs = [_]qs.Tensor{y_v1.t};
        inline for (.{ 0, 1 }) |st| {
            var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_dyn_conv_v2", "", src, &.{ "x", "dyn_flat", "base", "res" }, &.{"y"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "L", .value = .{ .int = l_len } },
                .{ .name = "LB", .value = .{ .int = l_len } },
                .{ .name = "H", .value = .{ .int = 2048 } },
                .{ .name = "KS", .value = .{ .int = 2 } },
                .{ .name = "GS", .value = .{ .int = 16 } },
                .{ .name = "STAGE", .value = .{ .int = st } },
            }, &ins, &outs);
            defer v1.deinit(allocator);
            const bundle = if (st == 0) dflash2.dyn_conv_s0_bundle else dflash2.dyn_conv_s1_bundle;
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
            const spec: dflash2.DynConvSpec = .{ .l_len = l_len, .lb_len = l_len, .stage = st };
            const res_opt: ?qs.Tensor = if (st == 1) res.t else null;
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ l_len * 2048, 1, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeDynConvWithPso(&enc, pso_v2, spec, x.t, dyn.t, base.t, res_opt, y_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU16(if (st == 0) "L38_dyn_conv_s0" else "L39_dyn_conv_s1", y_v1.slice(u16), y_v2.slice(u16));

            // Mutant
            const pso_m = try compileMutantBundle(allocator, ctx, bundle, "acc += bv * v + dv * v;", "acc += bv * v - dv * v;");
            var ym = try allocGuardedTensor(ctx, &.{ 1, @intCast(l_len), 2048 }, .bfloat16);
            defer ym.deinit();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeDynConvWithPso(&enc, pso_m, spec, x.t, dyn.t, base.t, res_opt, ym.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, y_v1.slice(u16), ym.slice(u16)));

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.DynConvSpec, x: qs.Tensor, d: qs.Tensor, b: qs.Tensor, r: ?qs.Tensor, y: qs.Tensor };
                const r = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 8 * 2048, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .x = x.t, .d = dyn.t, .b = base.t, .r = res_opt, .y = y_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeDynConvWithPso(&enc, c.pso, c.spec, c.x, c.d, c.b, c.r, c.y);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,if (st == 0) 38 else 39, if (st == 0) "dflash2_dyn_conv_s0" else "dflash2_dyn_conv_s1", bundle.fn_name_z, 4772, r.v1_us, r.v2_us);
            }
        }
    }

    // 2. KV Norm+RoPE (L24)
    {
        const hdr_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const int B_len = pos_arr_shape[0];\n    else");
        defer allocator.free(hdr_part);
        const pos_part = "const int pos = pos_arr[0] + t;\n";
        const mid_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "return header ++ \"\\n\" ++");
        defer allocator.free(mid_part);
        const tail_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "++ \"\\n\" ++ pos_decl ++ \"\\n\" ++");
        defer allocator.free(tail_part);
        const src = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n{s}\n", .{ hdr_part, mid_part, pos_part, tail_part });
        defer allocator.free(src);

        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        for ([_]u32{ 1, 4, 8 }) |b_len| {
            var kv = try allocGuardedTensor(ctx, &.{ 1, @intCast(b_len), 512 }, .bfloat16);
            defer kv.deinit();
            var kn = try allocGuardedTensor(ctx, &.{128}, .bfloat16);
            defer kn.deinit();
            var pos_arr = try allocGuardedTensor(ctx, &.{2}, .int32);
            defer pos_arr.deinit();
            var fmeta = try allocGuardedTensor(ctx, &.{2}, .float32);
            defer fmeta.deinit();
            var ko_v1 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16);
            defer ko_v1.deinit();
            var vo_v1 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16);
            defer vo_v1.deinit();
            var ko_v2 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16);
            defer ko_v2.deinit();
            var vo_v2 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(b_len), 128 }, .bfloat16);
            defer vo_v2.deinit();

            fillBf16(kv.slice(u16), 0xC200 + b_len, 0.5);
            fillBf16(kn.slice(u16), 0xC210 + b_len, 1.0);
            pos_arr.slice(i32)[0] = 317;
            pos_arr.slice(i32)[1] = @intCast(b_len);
            fmeta.slice(f32)[0] = eps;
            fmeta.slice(f32)[1] = @floatCast(@log(@as(f64, theta)));

            const ins = [_]qs.Tensor{ kv.t, kn.t, pos_arr.t, fmeta.t };
            const outs = [_]qs.Tensor{ ko_v1.t, vo_v1.t };
            var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_kv_norm_rope", simd_hdr, src, &.{ "kv", "k_norm", "pos_arr", "fmeta" }, &.{ "k_out", "v_out" }, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "TRAD", .value = .{ .int = 0 } },
            }, &ins, &outs);
            defer v1.deinit(allocator);

            const spec: dflash2.KvNormRopeSpec = .{ .b_len = b_len, .eps = eps, .rope_theta = theta };
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, b_len, 4 }, .{ 32, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeKvNormRopeWithPso(&enc, pso_v2, spec, kv.t, kn.t, pos_arr.t, ko_v2.t, vo_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU16("L24_kv_k", ko_v1.slice(u16), ko_v2.slice(u16));
            try checkExactU16("L24_kv_v", vo_v1.slice(u16), vo_v2.slice(u16));

            if (b_len == 1) {
                const pso_m = try compileMutantBundle(allocator, ctx, dflash2.kv_norm_rope_bundle, "const int pos = b.qs__op_pos_arr[0] + t;", "const int pos = b.qs__op_pos_arr[0] + t + 7;");
                var km = try allocGuardedTensor(ctx, &.{ 1, 2, 1, 128 }, .bfloat16);
                defer km.deinit();
                var vm = try allocGuardedTensor(ctx, &.{ 1, 2, 1, 128 }, .bfloat16);
                defer vm.deinit();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeKvNormRopeWithPso(&enc, pso_m, spec, kv.t, kn.t, pos_arr.t, km.t, vm.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(!std.mem.eql(u16, ko_v1.slice(u16), km.slice(u16)));

                if (do_timing) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                    const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.KvNormRopeSpec, kv: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
                    const r = try runAbbaPair(
                        V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 32, 1, 4 }, .{ 32, 1, 1 }, t); } }.f,
                        V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .kv = kv.t, .kn = kn.t, .pa = pos_arr.t, .ko = ko_v2.t, .vo = vo_v2.t },
                        struct { fn f(c: V2C, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try dflash2.encodeKvNormRopeWithPso(&enc, c.pso, c.spec, c.kv, c.kn, c.pa, c.ko, c.vo);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                    recordGateRow(tracker,24, "dflash2_kv_norm_rope", dflash2.kv_norm_rope_bundle.fn_name_z, 8977, r.v1_us, r.v2_us);
                }
            }
        }
    }

    // 3. QKV Norm+RoPE (L65)
    {
        const p_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const float pos = float(pos_arr[bi] + t);\n    else");
        defer allocator.free(p_part);
        const b_part = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const float pos = float(pos_arr[0] + t);\n    ;\n\n    const body =");
        defer allocator.free(b_part);
        const src = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ p_part, b_part });
        defer allocator.free(src);

        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_bundle);
        const q_len: u32 = 8;
        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        var qkv = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2560 }, .bfloat16);
        defer qkv.deinit();
        var qn = try allocGuardedTensor(ctx, &.{128}, .bfloat16);
        defer qn.deinit();
        var kn = try allocGuardedTensor(ctx, &.{128}, .bfloat16);
        defer kn.deinit();
        var pos_arr = try allocGuardedTensor(ctx, &.{1}, .int32);
        defer pos_arr.deinit();
        var fmeta = try allocGuardedTensor(ctx, &.{2}, .float32);
        defer fmeta.deinit();
        var qo_v1 = try allocGuardedTensor(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
        defer qo_v1.deinit();
        var ko_v1 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer ko_v1.deinit();
        var vo_v1 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer vo_v1.deinit();
        var qo_v2 = try allocGuardedTensor(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
        defer qo_v2.deinit();
        var ko_v2 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer ko_v2.deinit();
        var vo_v2 = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer vo_v2.deinit();

        fillBf16(qkv.slice(u16), 0xC301, 0.5);
        fillBf16(qn.slice(u16), 0xC302, 1.0);
        fillBf16(kn.slice(u16), 0xC303, 1.0);
        pos_arr.slice(i32)[0] = 512;
        fmeta.slice(f32)[0] = eps;
        fmeta.slice(f32)[1] = @floatCast(@log(@as(f64, theta)));

        const ins = [_]qs.Tensor{ qkv.t, qn.t, kn.t, pos_arr.t, fmeta.t };
        const outs = [_]qs.Tensor{ qo_v1.t, ko_v1.t, vo_v1.t };
        var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_qkv_norm_rope", simd_hdr, src, &.{ "qkv", "q_norm", "k_norm", "pos_arr", "fmeta" }, &.{ "q_out", "k_out", "v_out" }, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "B", .value = .{ .int = q_len } },
            .{ .name = "HQ", .value = .{ .int = 16 } },
            .{ .name = "HKV", .value = .{ .int = 2 } },
            .{ .name = "D", .value = .{ .int = 128 } },
            .{ .name = "TRAD", .value = .{ .int = 0 } },
        }, &ins, &outs);
        defer v1.deinit(allocator);

        const spec: dflash2.QkvNormRopeSpec = .{ .q_len = q_len, .eps = eps, .rope_theta = theta };
        _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 32, q_len, 20 }, .{ 32, 1, 1 }, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.encodeQkvNormRopeWithPso(&enc, pso_v2, spec, qkv.t, qn.t, kn.t, pos_arr.t, qo_v2.t, ko_v2.t, vo_v2.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU16("L65_qkv_q", qo_v1.slice(u16), qo_v2.slice(u16));
        try checkExactU16("L65_qkv_k", ko_v1.slice(u16), ko_v2.slice(u16));
        try checkExactU16("L65_qkv_v", vo_v1.slice(u16), vo_v2.slice(u16));

        const pso_m = try compileMutantBundle(allocator, ctx, dflash2.qkv_norm_rope_bundle, "const float pos = float(b.qs__op_pos_arr[0] + t);", "const float pos = float(b.qs__op_pos_arr[0] + t + 7);");
        var qm = try allocGuardedTensor(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
        defer qm.deinit();
        var km = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer km.deinit();
        var vm = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
        defer vm.deinit();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.encodeQkvNormRopeWithPso(&enc, pso_m, spec, qkv.t, qn.t, kn.t, pos_arr.t, qm.t, km.t, vm.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(u16, qo_v1.slice(u16), qm.slice(u16)));

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.QkvNormRopeSpec, qkv: qs.Tensor, qn: qs.Tensor, kn: qs.Tensor, pa: qs.Tensor, qo: qs.Tensor, ko: qs.Tensor, vo: qs.Tensor };
            const r = try runAbbaPair(
                V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 32, 8, 20 }, .{ 32, 1, 1 }, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .qkv = qkv.t, .qn = qn.t, .kn = kn.t, .pa = pos_arr.t, .qo = qo_v2.t, .ko = ko_v2.t, .vo = vo_v2.t },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeQkvNormRopeWithPso(&enc, c.pso, c.spec, c.qkv, c.qn, c.kn, c.pa, c.qo, c.ko, c.vo);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
            recordGateRow(tracker,65, "dflash2_qkv_norm_rope", dflash2.qkv_norm_rope_bundle.fn_name_z, 2387, r.v1_us, r.v2_us);
        }
    }

    // 4. SwiGLU (L66)
    {
        const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SWIGLU_SOURCE:");
        defer allocator.free(src);
        const b_len: u32 = 8;
        var gu = try allocGuardedTensor(ctx, &.{ 1, @intCast(b_len), 12288 }, .bfloat16);
        defer gu.deinit();
        var a_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(b_len), 6144 }, .bfloat16);
        defer a_v1.deinit();
        var a_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(b_len), 6144 }, .bfloat16);
        defer a_v2.deinit();
        fillBf16(gu.slice(u16), 0xC401, 1.5);
        const ins = [_]qs.Tensor{gu.t};
        const outs = [_]qs.Tensor{a_v1.t};
        var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_swiglu", "", src, &.{"gu"}, &.{"act"}, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "B", .value = .{ .int = b_len } },
            .{ .name = "I", .value = .{ .int = 6144 } },
        }, &ins, &outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.swiglu_bundle);
        _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ b_len * 6144, 1, 1 }, .{ 256, 1, 1 }, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.encodeSwigluWithPso(&enc, pso_v2, b_len, gu.t, a_v2.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactU16("L66_swiglu", a_v1.slice(u16), a_v2.slice(u16));

        const pso_m = try compileMutantBundle(allocator, ctx, dflash2.swiglu_bundle, "bfloat((g / (1.0f + exp(-g))) * u);", "bfloat((g / (1.0f + exp(g))) * u);");
        var am = try allocGuardedTensor(ctx, &.{ 1, @intCast(b_len), 6144 }, .bfloat16);
        defer am.deinit();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.encodeSwigluWithPso(&enc, pso_m, b_len, gu.t, am.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(u16, a_v1.slice(u16), am.slice(u16)));

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, gu: qs.Tensor, act: qs.Tensor };
            const r = try runAbbaPair(
                V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 8 * 6144, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .gu = gu.t, .act = a_v2.t },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeSwigluWithPso(&enc, c.pso, 8, c.gu, c.act);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
            recordGateRow(tracker,66, "dflash2_swiglu", dflash2.swiglu_bundle.fn_name_z, 2387, r.v1_us, r.v2_us);
        }
    }

    // 5. Split-K Attention Part (L64 + Single-Pass) & Merge (L63)
    {
        const p_pro = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const device T* v_own = vb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;\n    else");
        defer allocator.free(p_pro);
        const p_body = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const device T* v_own = vb + size_t(kvh) * Q_LEN * D;\n    ;\n\n    const body =");
        defer allocator.free(p_body);
        const p_epi_mp = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "ml[at * 2 + 1] = row_sum;\n        \\\\  }\n        \\\\}\n    else");
        defer allocator.free(p_epi_mp);
        const p_epi_sp = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "out[at * D + db * 8 + fn + 1] = T(has_s ? (o1 / row_sum) : 0.0f);\n        \\\\  }\n        \\\\}\n    else");
        defer allocator.free(p_epi_sp);
        const src_mp = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n", .{ p_pro, p_body, p_epi_mp });
        defer allocator.free(src_mp);
        const src_sp = try std.fmt.allocPrint(allocator, "{s}\n{s}\n{s}\n", .{ p_pro, p_body, p_epi_sp });
        defer allocator.free(src_sp);
        const src_merge = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_ATTN_MERGE_SOURCE:");
        defer allocator.free(src_merge);

        const pso_part = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_bundle);
        const pso_sp = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_sp_bundle);
        const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);

        // 5a. Small window single-pass (`splits == 1`, ctx_len=16, q_len=8, cap=32) + f64 SDPA oracle
        {
            const q_len: u32 = 8;
            const ctx_len: u32 = 16;
            const cap: u32 = 32;
            const sk = try dflash2.planAttnSplits(ctx_len + q_len, 0);
            try std.testing.expectEqual(@as(u32, 1), sk.splits);

            var q = try allocGuardedTensor(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
            defer q.deinit();
            var kb = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer kb.deinit();
            var vb = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer vb.deinit();
            var k_ctx = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer k_ctx.deinit();
            var v_ctx = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer v_ctx.deinit();
            var meta = try allocGuardedTensor(ctx, &.{5}, .int32);
            defer meta.deinit();
            var out_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16);
            defer out_v1.deinit();
            var out_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16);
            defer out_v2.deinit();

            fillBf16(q.slice(u16), 0xC501, 0.3);
            fillBf16(kb.slice(u16), 0xC502, 0.3);
            fillBf16(vb.slice(u16), 0xC503, 0.3);
            fillBf16(k_ctx.slice(u16), 0xC504, 0.3);
            fillBf16(v_ctx.slice(u16), 0xC505, 0.3);
            meta.slice(i32)[0] = 20; // wrapped ring start!
            meta.slice(i32)[1] = @intCast(ctx_len);
            meta.slice(i32)[2] = @intCast(cap);
            meta.slice(i32)[3] = @intCast(sk.kps);
            meta.slice(i32)[4] = 2048;

            const ins = [_]qs.Tensor{ q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t };
            const outs = [_]qs.Tensor{out_v1.t};
            var v1_sp = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_attn_sp", attn_hdr, src_sp, &.{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" }, &.{"out"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "B", .value = .{ .int = q_len } },
                .{ .name = "IS_CAUSAL", .value = .{ .int = 1 } },
            }, &ins, &outs);
            defer v1_sp.deinit(allocator);

            const spec: dflash2.AttnPartSpec = .{ .q_len = q_len, .cap = cap, .splits = 1, .is_causal = true };
            _ = try dispatchV1Custom(ctx, &v1_sp, &ins, &outs, .{ 256, 2, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeAttnPartSpWithPso(&enc, pso_sp, spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, out_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU16("dflash2_attn_sp", out_v1.slice(u16), out_v2.slice(u16));

            // f64 SDPA oracle for head 0, row 0, dim 0
            var scores: [24]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            const scale: f64 = 1.0 / @sqrt(128.0);
            for (0..17) |key| {
                var dot: f64 = 0.0;
                for (0..128) |dd| {
                    const qv: f64 = bf16BitsToF32(q.slice(u16)[dd]);
                    const kv_val: f64 = if (key < ctx_len)
                        bf16BitsToF32(k_ctx.slice(u16)[((20 + key) % cap) * 128 + dd])
                    else
                        bf16BitsToF32(kb.slice(u16)[(key - ctx_len) * 128 + dd]);
                    dot += qv * kv_val;
                }
                scores[key] = dot * scale;
                if (scores[key] > max_s) max_s = scores[key];
            }
            var sum_e: f64 = 0.0;
            var acc_v: f64 = 0.0;
            for (0..17) |key| {
                const e = @exp(scores[key] - max_s);
                sum_e += e;
                const vv: f64 = if (key < ctx_len)
                    bf16BitsToF32(v_ctx.slice(u16)[((20 + key) % cap) * 128])
                else
                    bf16BitsToF32(vb.slice(u16)[(key - ctx_len) * 128]);
                acc_v += e * vv;
            }
            const ref_val = acc_v / sum_e;
            const got_val: f64 = bf16BitsToF32(out_v2.slice(u16)[0]);
            try std.testing.expect(@abs(got_val - ref_val) <= 0.02);
        }

        // 5b. Served full-window split-K (`ctx_len=2048, q_len=8 -> splits=43, kps=48, cap=2048`)
        {
            const q_len: u32 = 8;
            const ctx_len: u32 = 2048;
            const cap: u32 = 2048;
            const sk = try dflash2.planAttnSplits(ctx_len + q_len, 0);
            try std.testing.expectEqual(@as(u32, 43), sk.splits);
            try std.testing.expectEqual(@as(u32, 48), sk.kps);
            const rows: u32 = q_len * 16; // 128

            var q = try allocGuardedTensor(ctx, &.{ 1, 16, @intCast(q_len), 128 }, .bfloat16);
            defer q.deinit();
            var kb = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer kb.deinit();
            var vb = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(q_len), 128 }, .bfloat16);
            defer vb.deinit();
            var k_ctx = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer k_ctx.deinit();
            var v_ctx = try allocGuardedTensor(ctx, &.{ 1, 2, @intCast(cap), 128 }, .bfloat16);
            defer v_ctx.deinit();
            var meta = try allocGuardedTensor(ctx, &.{5}, .int32);
            defer meta.deinit();
            var part_v1 = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 128 }, .float32);
            defer part_v1.deinit();
            var ml_v1 = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 2 }, .float32);
            defer ml_v1.deinit();
            var part_v2 = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 128 }, .float32);
            defer part_v2.deinit();
            var ml_v2 = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 2 }, .float32);
            defer ml_v2.deinit();
            var out_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16);
            defer out_v1.deinit();
            var out_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16);
            defer out_v2.deinit();

            fillBf16(q.slice(u16), 0xC601, 0.25);
            fillBf16(kb.slice(u16), 0xC602, 0.25);
            fillBf16(vb.slice(u16), 0xC603, 0.25);
            fillBf16(k_ctx.slice(u16), 0xC604, 0.25);
            fillBf16(v_ctx.slice(u16), 0xC605, 0.25);
            meta.slice(i32)[0] = 777;
            meta.slice(i32)[1] = @intCast(ctx_len);
            meta.slice(i32)[2] = @intCast(cap);
            meta.slice(i32)[3] = @intCast(sk.kps);
            meta.slice(i32)[4] = 2048;

            const p_ins = [_]qs.Tensor{ q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t };
            const p_outs = [_]qs.Tensor{ part_v1.t, ml_v1.t };
            var v1_part = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_attn_part", attn_hdr, src_mp, &.{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" }, &.{ "part", "ml" }, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = 128 } },
                .{ .name = "HQ", .value = .{ .int = 16 } },
                .{ .name = "HKV", .value = .{ .int = 2 } },
                .{ .name = "B", .value = .{ .int = q_len } },
                .{ .name = "IS_CAUSAL", .value = .{ .int = 1 } },
            }, &p_ins, &p_outs);
            defer v1_part.deinit(allocator);

            const m_ins = [_]qs.Tensor{ part_v1.t, ml_v1.t };
            const m_outs = [_]qs.Tensor{out_v1.t};
            var v1_merge = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_attn_merge", "", src_merge, &.{ "part", "ml" }, &.{"out"}, &.{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "ROWS", .value = .{ .int = rows } },
                .{ .name = "D", .value = .{ .int = 128 } },
            }, &m_ins, &m_outs);
            defer v1_merge.deinit(allocator);

            const p_spec: dflash2.AttnPartSpec = .{ .q_len = q_len, .cap = cap, .splits = sk.splits, .is_causal = true };
            const m_spec: dflash2.AttnMergeSpec = .{ .splits = sk.splits, .rows = rows };
            _ = try dispatchV1Custom(ctx, &v1_part, &p_ins, &p_outs, .{ sk.splits * 256, 2, 1 }, .{ 256, 1, 1 }, false);
            _ = try dispatchV1Custom(ctx, &v1_merge, &m_ins, &m_outs, .{ 128, rows, 1 }, .{ 128, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeAttnPartWithPso(&enc, pso_part, p_spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, part_v2.t, ml_v2.t);
                enc.memoryBarrierBuffers();
                try dflash2.encodeAttnMergeWithPso(&enc, pso_merge, m_spec, part_v2.t, ml_v2.t, out_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU32("L64_attn_part", part_v1.slice(u32), part_v2.slice(u32));
            try checkExactU32("L64_attn_ml", ml_v1.slice(u32), ml_v2.slice(u32));
            try checkExactU16("L63_attn_merge", out_v1.slice(u16), out_v2.slice(u16));

            // Mutants for L64 & L63
            const pso_pm = try compileMutantBundle(allocator, ctx, dflash2.attn_part_bundle, "const float qscale = rsqrt(float(D)) * LOG2E;", "const float qscale = rsqrt(float(D)) * LOG2E * 0.5f;");
            const pso_mm = try compileMutantBundle(allocator, ctx, dflash2.attn_merge_bundle, "num += b.qs__op_part[off * size_t(D) + size_t(col)] * w;", "num += b.qs__op_part[off * size_t(D) + size_t(col)] * w + 0.25f;");
            var pm = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 128 }, .float32);
            defer pm.deinit();
            var mlm = try allocGuardedTensor(ctx, &.{ @intCast(sk.splits), @intCast(rows), 2 }, .float32);
            defer mlm.deinit();
            var om = try allocGuardedTensor(ctx, &.{ 1, @intCast(q_len), 2048 }, .bfloat16);
            defer om.deinit();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeAttnPartWithPso(&enc, pso_pm, p_spec, q.t, kb.t, vb.t, k_ctx.t, v_ctx.t, meta.t, pm.t, mlm.t);
                try dflash2.encodeAttnMergeWithPso(&enc, pso_mm, m_spec, part_v1.t, ml_v1.t, om.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u32, part_v1.slice(u32), pm.slice(u32)));
            try std.testing.expect(!std.mem.eql(u16, out_v1.slice(u16), om.slice(u16)));

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2PC = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.AttnPartSpec, q: qs.Tensor, kb: qs.Tensor, vb: qs.Tensor, kc: qs.Tensor, vc: qs.Tensor, m: qs.Tensor, p: qs.Tensor, ml: qs.Tensor };
                const V2MC = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.AttnMergeSpec, p: qs.Tensor, ml: qs.Tensor, o: qs.Tensor };
                const rp = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1_part, .ins = &p_ins, .outs = &p_outs, .g = .{ sk.splits * 256, 2, 1 }, .tg = .{ 256, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2PC{ .ctx = ctx, .pso = pso_part, .spec = p_spec, .q = q.t, .kb = kb.t, .vb = vb.t, .kc = k_ctx.t, .vc = v_ctx.t, .m = meta.t, .p = part_v2.t, .ml = ml_v2.t },
                    struct { fn f(c: V2PC, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnPartWithPso(&enc, c.pso, c.spec, c.q, c.kb, c.vb, c.kc, c.vc, c.m, c.p, c.ml);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,64, "dflash2_attn_part", dflash2.attn_part_bundle.fn_name_z, 2389, rp.v1_us, rp.v2_us);

                const rm = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1_merge, .ins = &m_ins, .outs = &m_outs, .g = .{ 128, rows, 1 }, .tg = .{ 128, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2MC{ .ctx = ctx, .pso = pso_merge, .spec = m_spec, .p = part_v2.t, .ml = ml_v2.t, .o = out_v2.t },
                    struct { fn f(c: V2MC, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeAttnMergeWithPso(&enc, c.pso, c.spec, c.p, c.ml, c.o);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,63, "dflash2_attn_merge", dflash2.attn_merge_bundle.fn_name_z, 2389, rm.v1_us, rm.v2_us);
            }
        }
    }

    // 6. Selector: Edges Probs (L117), Scatter Probs (L172), Sampled Select (L174)
    {
        const r_steps: u32 = 7;
        const k_sel: u32 = 16;
        const cb_vocab: u32 = 1024;
        var cands = try allocGuardedTensor(ctx, &.{@intCast(r_steps * k_sel)}, .int32);
        defer cands.deinit();
        var unary = try allocGuardedTensor(ctx, &.{@intCast(r_steps * k_sel)}, .float32);
        defer unary.deinit();
        var hp = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps), 256 }, .bfloat16);
        defer hp.deinit();
        var pred = try allocGuardedTensor(ctx, &.{ @intCast(cb_vocab), 256 }, .bfloat16);
        defer pred.deinit();
        var succ = try allocGuardedTensor(ctx, &.{ @intCast(cb_vocab), 256 }, .bfloat16);
        defer succ.deinit();
        var anchor = try allocGuardedTensor(ctx, &.{1}, .int32);
        defer anchor.deinit();

        var s: u64 = 0xC701;
        for (cands.slice(i32)) |*c_id| {
            s = splitmix64(s +% 0x9E3779B97F4A7C15);
            c_id.* = @intCast(s % cb_vocab);
        }
        fillF32(unary.slice(f32), 0xC702, 2.5);
        for (unary.slice(f32)) |*u_v| u_v.* -= 3.5; // log-prob range
        fillBf16(hp.slice(u16), 0xC703, 0.4);
        fillBf16(pred.slice(u16), 0xC704, 0.3);
        fillBf16(succ.slice(u16), 0xC705, 0.3);
        anchor.slice(i32)[0] = 42;

        // 6a. L117 edges_probs
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_EDGES_PROBS_SOURCE:");
            defer allocator.free(src);
            var probs_v1 = try allocGuardedTensor(ctx, &.{ @intCast(r_steps), @intCast(k_sel), @intCast(k_sel) }, .float32);
            defer probs_v1.deinit();
            var probs_v2 = try allocGuardedTensor(ctx, &.{ @intCast(r_steps), @intCast(k_sel), @intCast(k_sel) }, .float32);
            defer probs_v2.deinit();
            const ins = [_]qs.Tensor{ cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t };
            const outs = [_]qs.Tensor{probs_v1.t};
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_bundle);

            inline for (.{ false, true }) |tm| {
                var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_edges_probs", simd_hdr, src, &.{ "cands", "unary", "hp", "pred", "succ", "anchor" }, &.{"probs"}, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "R", .value = .{ .int = r_steps } },
                    .{ .name = "K", .value = .{ .int = k_sel } },
                    .{ .name = "RANK", .value = .{ .int = 256 } },
                    .{ .name = "TRUE_MASS", .value = .{ .int = @intFromBool(tm) } },
                }, &ins, &outs);
                defer v1.deinit(allocator);
                const spec: dflash2.EdgesProbsSpec = .{ .r = r_steps, .k_sel = k_sel, .vocab_size = cb_vocab, .true_mass = tm };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ k_sel * 32, r_steps, 1 }, .{ 32, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeEdgesProbsWithPso(&enc, pso_v2, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, probs_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try checkExactU32(if (tm) "L117_edges_tm1" else "L117_edges_tm0", probs_v1.slice(u32), probs_v2.slice(u32));

                if (!tm) {
                    const pso_m = try compileMutantBundle(allocator, ctx, dflash2.edges_probs_bundle, "if (lane == 0) sc[j] = b.qs__op_unary[t * K + j] + edge;", "if (lane == 0) sc[j] = b.qs__op_unary[t * K + j] - edge;");
                    var pm = try allocGuardedTensor(ctx, &.{ @intCast(r_steps), @intCast(k_sel), @intCast(k_sel) }, .float32);
                    defer pm.deinit();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeEdgesProbsWithPso(&enc, pso_m, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, pm.t);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expect(!std.mem.eql(u32, probs_v1.slice(u32), pm.slice(u32)));

                    if (do_timing) {
                        const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                        const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.EdgesProbsSpec, c: qs.Tensor, u: qs.Tensor, hp: qs.Tensor, pr: qs.Tensor, su: qs.Tensor, an: qs.Tensor, out: qs.Tensor };
                        const r = try runAbbaPair(
                            V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                            struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 16 * 32, 7, 1 }, .{ 32, 1, 1 }, t); } }.f,
                            V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .c = cands.t, .u = unary.t, .hp = hp.t, .pr = pred.t, .su = succ.t, .an = anchor.t, .out = probs_v2.t },
                            struct { fn f(c: V2C, t: bool) !f64 {
                                var cb = try c.ctx.beginCommandBuffer(t);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeEdgesProbsWithPso(&enc, c.pso, c.spec, c.c, c.u, c.hp, c.pr, c.su, c.an, c.out);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            } }.f,
                        );
                        recordGateRow(tracker,117, "dflash2_edges_probs", dflash2.edges_probs_bundle.fn_name_z, 369, r.v1_us, r.v2_us);
                    }
                }
            }
        }

        // 6b. L172 scatter_probs (modal rows=3, K=16, V=248320)
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SCATTER_PROBS_SOURCE:");
            defer allocator.free(src);
            const rows_s: u32 = 3;
            const vocab_s: u32 = 248320;
            var sc_ids = try allocGuardedTensor(ctx, &.{ 1, @intCast(rows_s), @intCast(k_sel) }, .int32);
            defer sc_ids.deinit();
            var sc_pr = try allocGuardedTensor(ctx, &.{ 1, @intCast(rows_s), @intCast(k_sel) }, .float32);
            defer sc_pr.deinit();
            var sc_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(rows_s), @intCast(vocab_s) }, .float32);
            defer sc_v1.deinit();
            var sc_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(rows_s), @intCast(vocab_s) }, .float32);
            defer sc_v2.deinit();
            for (sc_ids.slice(i32), 0..) |*id, ii| id.* = @intCast((ii * 9973 + 17) % vocab_s);
            for (sc_pr.slice(f32), 0..) |*pr, ii| pr.* = @as(f32, @floatFromInt(ii % k_sel + 1)) / 136.0;

            const ins = [_]qs.Tensor{ sc_ids.t, sc_pr.t };
            const outs = [_]qs.Tensor{sc_v1.t};
            var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_scatter_probs", "", src, &.{ "ids", "probs" }, &.{"out"}, &.{
                .{ .name = "K", .value = .{ .int = k_sel } },
                .{ .name = "V", .value = .{ .int = vocab_s } },
            }, &ins, &outs);
            defer v1.deinit(allocator);
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.scatter_probs_bundle);
            const spec: dflash2.ScatterProbsSpec = .{ .rows = rows_s, .k_sel = k_sel, .vocab_size = vocab_s };
            _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ vocab_s, rows_s, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeScatterProbsWithPso(&enc, pso_v2, spec, sc_ids.t, sc_pr.t, sc_v2.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU32("L172_scatter_probs", sc_v1.slice(u32), sc_v2.slice(u32));

            const pso_m = try compileMutantBundle(allocator, ctx, dflash2.scatter_probs_bundle, "pv = (sm.s_ids[j] == col) ? sm.s_probs[j] : pv;", "pv = (sm.s_ids[j] == col) ? (sm.s_probs[j] * 0.5f) : pv;");
            var scm = try allocGuardedTensor(ctx, &.{ 1, @intCast(rows_s), @intCast(vocab_s) }, .float32);
            defer scm.deinit();
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try dflash2.encodeScatterProbsWithPso(&enc, pso_m, spec, sc_ids.t, sc_pr.t, scm.t);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u32, sc_v1.slice(u32), scm.slice(u32)));

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.ScatterProbsSpec, ids: qs.Tensor, pr: qs.Tensor, out: qs.Tensor };
                const r = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 248320, 3, 1 }, .{ 256, 1, 1 }, t); } }.f,
                    V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .ids = sc_ids.t, .pr = sc_pr.t, .out = sc_v2.t },
                    struct { fn f(c: V2C, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeScatterProbsWithPso(&enc, c.pso, c.spec, c.ids, c.pr, c.out);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,172, "dflash2_scatter_probs", dflash2.scatter_probs_bundle.fn_name_z, 112, r.v1_us, r.v2_us);
            }
        }

        // 6c. L174 sampled_select
        {
            const src = try extractZigMultilineAfter(allocator, v1_dflash2_zig, "const DFLASH_SAMPLED_SELECT_SOURCE:");
            defer allocator.free(src);
            var inv_t = try allocGuardedTensor(ctx, &.{1}, .float32);
            defer inv_t.deinit();
            var fmeta = try allocGuardedTensor(ctx, &.{4}, .float32);
            defer fmeta.deinit();
            var seeds = try allocGuardedTensor(ctx, &.{2}, .uint32);
            defer seeds.deinit();
            var pk_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .int32);
            defer pk_v1.deinit();
            var op_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps), @intCast(k_sel) }, .float32);
            defer op_v1.deinit();
            var cq_v1 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .float32);
            defer cq_v1.deinit();
            var pk_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .int32);
            defer pk_v2.deinit();
            var op_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps), @intCast(k_sel) }, .float32);
            defer op_v2.deinit();
            var cq_v2 = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .float32);
            defer cq_v2.deinit();

            inv_t.slice(f32)[0] = 1.25;
            seeds.slice(u32)[0] = 0x12345678;
            seeds.slice(u32)[1] = 0x9ABCDEF0;
            const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.sampled_select_bundle);

            const Case = struct { top_k: u32, top_p: f32, min_p: f32, softcap: f32, tm: bool };
            const cases = [_]Case{
                .{ .top_k = 0, .top_p = 1.0, .min_p = 0.0, .softcap = 0.0, .tm = false }, // served L174
                .{ .top_k = 8, .top_p = 0.9, .min_p = 0.05, .softcap = 30.0, .tm = true }, // all filters active
            };
            const ins = [_]qs.Tensor{ cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t };
            const outs = [_]qs.Tensor{ pk_v1.t, op_v1.t, cq_v1.t };

            for (cases, 0..) |cs, ci| {
                fmeta.slice(f32)[0] = cs.softcap;
                fmeta.slice(f32)[1] = cs.top_p;
                fmeta.slice(f32)[2] = cs.min_p;
                fmeta.slice(f32)[3] = std.math.clamp(cs.top_p, 1e-6, 1.0);
                var v1 = try compileV1Dflash2Custom(allocator, ctx, "msv_q4dflash2_sampled_select", simd_hdr, src, &.{ "cands", "unary", "hp", "pred", "succ", "anchor", "inv_temps", "fmeta", "seeds" }, &.{ "picks", "out_probs", "chosen_q" }, &.{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "EFF", .value = .{ .int = r_steps } },
                    .{ .name = "K", .value = .{ .int = k_sel } },
                    .{ .name = "RANK", .value = .{ .int = 256 } },
                    .{ .name = "TOP_K", .value = .{ .int = @intCast(cs.top_k) } },
                    .{ .name = "TRUE_MASS", .value = .{ .int = @intFromBool(cs.tm) } },
                }, &ins, &outs);
                defer v1.deinit(allocator);
                const spec: dflash2.SampledSelectSpec = .{ .batch = 1, .eff = r_steps, .k_sel = k_sel, .top_k = cs.top_k, .vocab_size = cb_vocab, .true_mass = cs.tm };
                _ = try dispatchV1Custom(ctx, &v1, &ins, &outs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try dflash2.encodeSampledSelectWithPso(&enc, pso_v2, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t, pk_v2.t, op_v2.t, cq_v2.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try checkExactU32("L174_picks", pk_v1.slice(u32), pk_v2.slice(u32));
                try checkExactU32("L174_out_probs", op_v1.slice(u32), op_v2.slice(u32));
                try checkExactU32("L174_chosen_q", cq_v1.slice(u32), cq_v2.slice(u32));

                if (ci == 0) {
                    const pso_m = try compileMutantBundle(allocator, ctx, dflash2.sampled_select_bundle, "sm.tg_scores[j] = sc * inv_t;", "sm.tg_scores[j] = -sc * inv_t;");
                    var opm = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps), @intCast(k_sel) }, .float32);
                    defer opm.deinit();
                    var pkm = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .int32);
                    defer pkm.deinit();
                    var cqm = try allocGuardedTensor(ctx, &.{ 1, @intCast(r_steps) }, .float32);
                    defer cqm.deinit();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try dflash2.encodeSampledSelectWithPso(&enc, pso_m, spec, cands.t, unary.t, hp.t, pred.t, succ.t, anchor.t, inv_t.t, fmeta.t, seeds.t, pkm.t, opm.t, cqm.t);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expect(!std.mem.eql(u32, op_v1.slice(u32), opm.slice(u32)));

                    if (do_timing) {
                        const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor };
                        const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: dflash2.SampledSelectSpec, ins: [9]qs.Tensor, outs: [3]qs.Tensor };
                        const r = try runAbbaPair(
                            V1C{ .ctx = ctx, .v1 = &v1, .ins = &ins, .outs = &outs },
                            struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ 256, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                            V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .ins = ins, .outs = .{ pk_v2.t, op_v2.t, cq_v2.t } },
                            struct { fn f(c: V2C, t: bool) !f64 {
                                var cb = try c.ctx.beginCommandBuffer(t);
                                var enc = try cb.beginCompute();
                                try dflash2.encodeSampledSelectWithPso(&enc, c.pso, c.spec, c.ins[0], c.ins[1], c.ins[2], c.ins[3], c.ins[4], c.ins[5], c.ins[6], c.ins[7], c.ins[8], c.outs[0], c.outs[1], c.outs[2]);
                                enc.end();
                                return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                            } }.f,
                        );
                        recordGateRow(tracker,174, "dflash2_sampled_select", dflash2.sampled_select_bundle.fn_name_z, 110, r.v1_us, r.v2_us);
                    }
                }
            }
        }
    }
    std.debug.print("[PR15-C] PASS: all 10 DFlash2 kernels 0-ULP + f64 SDPA oracle + 9 GPU mutants\n", .{});
}

// =============================================================================
// Family D: Q2-G64 LM-Head + HINT8 Top-32 Rerank (`L750`, `L115`..`L261`)
// =============================================================================

fn runFamilyD(allocator: std.mem.Allocator, ctx: *qs.Context, do_timing: bool, tracker: ?*harness.SpeedGateTracker) !void {
    const q2 = nax_int8.q2_lm_head;
    const vocab: u32 = if (do_timing) 248320 else 2048; // full 248320 vocab on M5 Ultra gate; compact 2048 for fast parity!
    const k_dim: u32 = 2048;
    const ng64: u32 = k_dim / 64; // 32
    const nb: u32 = k_dim / 256; // 8

    var wq = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    defer wq.deinit();
    var ws = try allocGuardedTensor(ctx, &.{ @intCast(nb), @intCast(vocab) }, .float32);
    defer ws.deinit();
    fillI8(wq.slice(i8), 0xD101);
    fillF32(ws.slice(f32), 0xD102, 0.01);

    var wq_q2_v1 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    defer wq_q2_v1.deinit();
    var ws_q2_v1 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
    defer ws_q2_v1.deinit();
    var wb_q2_v1 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
    defer wb_q2_v1.deinit();
    var wq_q2_v2 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    defer wq_q2_v2.deinit();
    var ws_q2_v2 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
    defer ws_q2_v2.deinit();
    var wb_q2_v2 = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
    defer wb_q2_v2.deinit();

    // 1. L750 hint8_to_q2_g64
    {
        const q2_ins = [_]qs.Tensor{ wq.t, ws.t };
        const q2_outs = [_]qs.Tensor{ wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t };
        var v1 = try compileV1Dflash2Custom(allocator, ctx, "tnx_hint8_to_q2_g64", "#define HINT8_STEP 14\n", v1_hint8_decode_src, &.{ "wq", "ws" }, &.{ "wq_q2", "ws_q2", "wb_q2" }, &.{}, &q2_ins, &q2_outs);
        defer v1.deinit(allocator);
        const pso_v2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.hint8_to_q2_bundle);
        const spec: q2.Hint8ToQ2Spec = .{ .n_rows = vocab, .k_dim = k_dim };
        const total_g: u32 = vocab * ng64;
        _ = try dispatchV1Custom(ctx, &v1, &q2_ins, &q2_outs, .{ total_g, 1, 1 }, .{ 256, 1, 1 }, false);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeHint8ToQ2WithPso(&enc, pso_v2, spec, wq.t, ws.t, wq_q2_v2.t, ws_q2_v2.t, wb_q2_v2.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try checkExactBytes("L750_wq_q2", wq_q2_v1.slice(u8), wq_q2_v2.slice(u8));
        try checkExactU16("L750_ws_q2", ws_q2_v1.slice(u16), ws_q2_v2.slice(u16));
        try checkExactU16("L750_wb_q2", wb_q2_v1.slice(u16), wb_q2_v2.slice(u16));

        const pso_m = try compileMutantBundle(allocator, ctx, q2.hint8_to_q2_bundle, "const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);", "const half qs_h = half((span > 0.0f) ? (span / 4.0f) : 0.0f);");
        var wsm = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
        defer wsm.deinit();
        var wqm = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        defer wqm.deinit();
        var wbm = try allocGuardedTensor(ctx, &.{ @intCast(vocab), @intCast(ng64) }, .float16);
        defer wbm.deinit();
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeHint8ToQ2WithPso(&enc, pso_m, spec, wq.t, ws.t, wqm.t, wsm.t, wbm.t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!std.mem.eql(u16, ws_q2_v1.slice(u16), wsm.slice(u16)));

        if (do_timing) {
            const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: u32 };
            const V2C = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Hint8ToQ2Spec, wq: qs.Tensor, ws: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor };
            const r = try runAbbaPair(
                V1C{ .ctx = ctx, .v1 = &v1, .ins = &q2_ins, .outs = &q2_outs, .g = total_g },
                struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, .{ c.g, 1, 1 }, .{ 256, 1, 1 }, t); } }.f,
                V2C{ .ctx = ctx, .pso = pso_v2, .spec = spec, .wq = wq.t, .ws = ws.t, .wqq = wq_q2_v2.t, .wsq = ws_q2_v2.t, .wbq = wb_q2_v2.t },
                struct { fn f(c: V2C, t: bool) !f64 {
                    var cb = try c.ctx.beginCommandBuffer(t);
                    var enc = try cb.beginCompute();
                    try q2.encodeHint8ToQ2WithPso(&enc, c.pso, c.spec, c.wq, c.ws, c.wqq, c.wsq, c.wbq);
                    enc.end();
                    return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                } }.f,
            );
            recordGateRow(tracker,750, "hint8_to_q2_g64", q2.hint8_to_q2_bundle.fn_name_z, 2, r.v1_us, r.v2_us);
        }
    }

    var mask = try allocGuardedTensor(ctx, &.{@intCast(vocab)}, .bool_);
    defer mask.deinit();
    for (mask.slice(u8), 0..) |*mv, ii| mv.* = if ((ii % 113) == 0) 1 else 0;

    // 2. Q2 NAX SmallM (`L116` M=7 lse1, `L126` M=4 lse0) + Chained Rerank (`L115` lse, `L124` nolse_k16)
    {
        const ntgs = q2.numTgsForNaxSmallM(vocab);
        const pso_nax_lse1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse1_bundle);
        const pso_nax_lse0 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse0_bundle);
        const pso_rr_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_lse_bundle);
        const pso_rr_k16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_nolse_k16_bundle);

        const Case = struct { m: u32, lse: bool, p1_line: u32, p1_calls: u64, p2_line: u32, p2_calls: u64, topk: u32 };
        const cases = [_]Case{
            .{ .m = 7, .lse = true, .p1_line = 116, .p1_calls = 371, .p2_line = 115, .p2_calls = 381, .topk = 16 },
            .{ .m = 4, .lse = false, .p1_line = 126, .p1_calls = 263, .p2_line = 124, .p2_calls = 273, .topk = 1 },
        };
        for (cases) |cs| {
            var x_rot = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(k_dim) }, .float16);
            defer x_rot.deinit();
            fillF16(x_rot.slice(f16), 0xD200 + cs.m, 0.4);
            var ov1 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32);
            defer ov1.deinit();
            var oi1 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32);
            defer oi1.deinit();
            var om1 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
            defer om1.deinit();
            var os1 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
            defer os1.deinit();
            var ov2 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32);
            defer ov2.deinit();
            var oi2 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32);
            defer oi2.deinit();
            var om2 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
            defer om2.deinit();
            var os2 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
            defer os2.deinit();

            const p1_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HINT8_STEP 15\n#define Q2_WIDE_NAX_SMALLM 1\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n", .{ v1_mpp_src, @intFromBool(cs.lse) });
            defer allocator.free(p1_hdr);
            const p1_ins = [_]qs.Tensor{ x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t };
            const p1_outs_l1 = [_]qs.Tensor{ ov1.t, oi1.t, om1.t, os1.t };
            const p1_outs_l0 = [_]qs.Tensor{ ov1.t, oi1.t };
            const p1_onames_l1 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
            const p1_onames_l0 = [_][]const u8{ "out_v", "out_i" };
            var v1_p1 = try compileV1Dflash2Custom(allocator, ctx, if (cs.lse) "tnx_q2_g64_nax_smallm_lse1_k10" else "tnx_q2_g64_nax_smallm_lse0_k10", p1_hdr, v1_hint8_decode_src, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (cs.lse) &p1_onames_l1 else &p1_onames_l0, &.{
                .{ .name = "HAS_MASK", .value = .{ .int = 1 } },
                .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "XT", .value = .{ .dtype = .float16 } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            }, &p1_ins, if (cs.lse) &p1_outs_l1 else &p1_outs_l0);
            defer v1_p1.deinit(allocator);

            const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = cs.m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = true, .need_lse = cs.lse };
            const pso_p1 = if (cs.lse) pso_nax_lse1 else pso_nax_lse0;
            _ = try dispatchV1Custom(ctx, &v1_p1, &p1_ins, if (cs.lse) &p1_outs_l1 else &p1_outs_l0, .{ ntgs * 128, 1, 1 }, .{ 128, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (cs.lse) om2.t else null, if (cs.lse) os2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU32("q2_nax_out_v", ov1.slice(u32), ov2.slice(u32));
            try checkExactU32("q2_nax_out_i", oi1.slice(u32), oi2.slice(u32));
            if (cs.lse) {
                try checkExactU32("q2_nax_out_max", om1.slice(u32), om2.slice(u32));
                try checkExactU32("q2_nax_out_sum", os1.slice(u32), os2.slice(u32));
            }

            // Also verify HAS_MASK=0 (`L291`/`L292`) 0-ULP parity on the same shape
            {
                var ov1_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32);
                defer ov1_nm.deinit();
                var oi1_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32);
                defer oi1_nm.deinit();
                var om1_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer om1_nm.deinit();
                var os1_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer os1_nm.deinit();
                var ov2_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32);
                defer ov2_nm.deinit();
                var oi2_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32);
                defer oi2_nm.deinit();
                var om2_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer om2_nm.deinit();
                var os2_nm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer os2_nm.deinit();
                const nm_outs_l1 = [_]qs.Tensor{ ov1_nm.t, oi1_nm.t, om1_nm.t, os1_nm.t };
                const nm_outs_l0 = [_]qs.Tensor{ ov1_nm.t, oi1_nm.t };
                var v1_nm = try compileV1Dflash2Custom(allocator, ctx, if (cs.lse) "tnx_q2_g64_nax_smallm_lse1_k10_nomask" else "tnx_q2_g64_nax_smallm_lse0_k10_nomask", p1_hdr, v1_hint8_decode_src, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (cs.lse) &p1_onames_l1 else &p1_onames_l0, &.{
                    .{ .name = "HAS_MASK", .value = .{ .int = 0 } },
                    .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                    .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                    .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                    .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "XT", .value = .{ .dtype = .float16 } },
                    .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
                }, &p1_ins, if (cs.lse) &nm_outs_l1 else &nm_outs_l0);
                defer v1_nm.deinit(allocator);
                _ = try dispatchV1Custom(ctx, &v1_nm, &p1_ins, if (cs.lse) &nm_outs_l1 else &nm_outs_l0, .{ ntgs * 128, 1, 1 }, .{ 128, 1, 1 }, false);
                var nm_spec = p1_spec;
                nm_spec.has_mask = false;
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2NaxSmallMWithPso(&enc, pso_p1, nm_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2_nm.t, oi2_nm.t, if (cs.lse) om2_nm.t else null, if (cs.lse) os2_nm.t else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try checkExactU32("q2_nax_nomask_out_v", ov1_nm.slice(u32), ov2_nm.slice(u32));
                try checkExactU32("q2_nax_nomask_out_i", oi1_nm.slice(u32), oi2_nm.slice(u32));
                if (cs.lse) {
                    try checkExactU32("q2_nax_nomask_out_max", om1_nm.slice(u32), om2_nm.slice(u32));
                    try checkExactU32("q2_nax_nomask_out_sum", os1_nm.slice(u32), os2_nm.slice(u32));
                }
            }

            // Pass 2 rerank
            var tid1 = try allocGuardedTensor(ctx, if (cs.lse) &.{ @intCast(cs.m), @intCast(cs.topk) } else &.{@intCast(cs.m)}, .int32);
            defer tid1.deinit();
            var tlp1 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(cs.topk) }, .float32);
            defer tlp1.deinit();
            var tid2 = try allocGuardedTensor(ctx, if (cs.lse) &.{ @intCast(cs.m), @intCast(cs.topk) } else &.{@intCast(cs.m)}, .int32);
            defer tid2.deinit();
            var tlp2 = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(cs.topk) }, .float32);
            defer tlp2.deinit();

            const p2_hdr = if (cs.lse)
                "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n#define RETURN_TOPK 1\n#define RERANK_K 32\n"
            else
                "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 16\n";
            const p2_ins_l1 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t, om1.t, os1.t };
            const p2_ins_l0 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t };
            const p2_in_l1 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
            const p2_in_l0 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
            const p2_outs_l1 = [_]qs.Tensor{ tid1.t, tlp1.t };
            const p2_outs_l0 = [_]qs.Tensor{tid1.t};
            const p2_on_l1 = [_][]const u8{ "top_ids", "top_lps" };
            const p2_on_l0 = [_][]const u8{"top_ids"};
            var v1_p2 = try compileV1Dflash2Custom(allocator, ctx, if (cs.lse) "tnx_q2_top32_rerank_blk_lse" else "tnx_q2_top32_rerank_blk_nolse_k16", p2_hdr, v1_hint8_decode_src, if (cs.lse) &p2_in_l1 else &p2_in_l0, if (cs.lse) &p2_on_l1 else &p2_on_l0, &.{
                .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                .{ .name = "TOPK", .value = .{ .int = @intCast(cs.topk) } },
                .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                .{ .name = "XT", .value = .{ .dtype = .float16 } },
                .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
            }, if (cs.lse) &p2_ins_l1 else &p2_ins_l0, if (cs.lse) &p2_outs_l1 else &p2_outs_l0);
            defer v1_p2.deinit(allocator);

            const p2_spec: q2.Q2RerankBlkSpec = .{ .m_rows = cs.m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = ntgs, .topk = cs.topk, .need_lse = cs.lse };
            const pso_p2 = if (cs.lse) pso_rr_lse else pso_rr_k16;
            _ = try dispatchV1Custom(ctx, &v1_p2, if (cs.lse) &p2_ins_l1 else &p2_ins_l0, if (cs.lse) &p2_outs_l1 else &p2_outs_l0, .{ 256, cs.m, 1 }, .{ 256, 1, 1 }, false);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2RerankBlkWithPso(&enc, pso_p2, p2_spec, x_rot.t, wq.t, ws.t, ov2.t, oi2.t, if (cs.lse) om2.t else null, if (cs.lse) os2.t else null, tid2.t, if (cs.lse) tlp2.t else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try checkExactU32("q2_rerank_ids", tid1.slice(u32), tid2.slice(u32));
            if (cs.lse) try checkExactU32("q2_rerank_lps", tlp1.slice(u32), tlp2.slice(u32));

            // Mutants for NAX SmallM & Rerank
            if (cs.lse) {
                const pm1 = try compileMutantBundle(allocator, ctx, q2.q2_nax_smallm_lse1_bundle, "const half4 qs4 = half4(qs_cur);", "const half4 qs4 = half4(qs_cur * 0.5h);");
                var ovm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .float32);
                defer ovm.deinit();
                var oim = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs), 4 }, .int32);
                defer oim.deinit();
                var omm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer omm.deinit();
                var osm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(ntgs) }, .float32);
                defer osm.deinit();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2NaxSmallMWithPso(&enc, pm1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ovm.t, oim.t, omm.t, osm.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(!std.mem.eql(u32, ov1.slice(u32), ovm.slice(u32)));

                const pm2 = try compileMutantBundle(allocator, ctx, q2.q2_rerank_blk_lse_bundle, "acc = fma(d, ws_cur, acc);", "acc = fma(-d, ws_cur, acc);");
                var tidm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(cs.topk) }, .int32);
                defer tidm.deinit();
                var tlpm = try allocGuardedTensor(ctx, &.{ @intCast(cs.m), @intCast(cs.topk) }, .float32);
                defer tlpm.deinit();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2RerankBlkWithPso(&enc, pm2, p2_spec, x_rot.t, wq.t, ws.t, ov2.t, oi2.t, om2.t, os2.t, tidm.t, tlpm.t);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(!std.mem.eql(u32, tlp1.slice(u32), tlpm.slice(u32)));
            } else {
                const pm2 = try compileMutantBundle(allocator, ctx, q2.q2_rerank_blk_nolse_k16_bundle, "acc = fma(d, ws_cur, acc);", "acc = fma(-d, ws_cur, acc);");
                var tidm = try allocGuardedTensor(ctx, &.{@intCast(cs.m)}, .int32);
                defer tidm.deinit();
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2RerankBlkWithPso(&enc, pm2, p2_spec, x_rot.t, wq.t, ws.t, ov2.t, oi2.t, null, null, tidm.t, null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(!std.mem.eql(u32, tid1.slice(u32), tidm.slice(u32)));
            }

            if (do_timing) {
                const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                const V2P1 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                const V2P2 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2RerankBlkSpec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, tid: qs.Tensor, tlp: ?qs.Tensor };
                const r1 = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1_p1, .ins = &p1_ins, .outs = if (cs.lse) &p1_outs_l1 else &p1_outs_l0, .g = .{ ntgs * 128, 1, 1 }, .tg = .{ 128, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2P1{ .ctx = ctx, .pso = pso_p1, .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null },
                    struct { fn f(c: V2P1, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2NaxSmallMWithPso(&enc, c.pso, c.spec, c.xr, c.wqq, c.wsq, c.wbq, c.m, c.ov, c.oi, c.om, c.os);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,cs.p1_line, if (cs.lse) "q2_nax_smallm_lse1" else "q2_nax_smallm_lse0", if (cs.lse) q2.q2_nax_smallm_lse1_bundle.fn_name_z else q2.q2_nax_smallm_lse0_bundle.fn_name_z, cs.p1_calls, r1.v1_us, r1.v2_us);

                const r2 = try runAbbaPair(
                    V1C{ .ctx = ctx, .v1 = &v1_p2, .ins = if (cs.lse) &p2_ins_l1 else &p2_ins_l0, .outs = if (cs.lse) &p2_outs_l1 else &p2_outs_l0, .g = .{ 256, cs.m, 1 }, .tg = .{ 256, 1, 1 } },
                    struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                    V2P2{ .ctx = ctx, .pso = pso_p2, .spec = p2_spec, .xr = x_rot.t, .wq = wq.t, .ws = ws.t, .ov = ov2.t, .oi = oi2.t, .om = if (cs.lse) om2.t else null, .os = if (cs.lse) os2.t else null, .tid = tid2.t, .tlp = if (cs.lse) tlp2.t else null },
                    struct { fn f(c: V2P2, t: bool) !f64 {
                        var cb = try c.ctx.beginCommandBuffer(t);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2RerankBlkWithPso(&enc, c.pso, c.spec, c.xr, c.wq, c.ws, c.ov, c.oi, c.om, c.os, c.tid, c.tlp);
                        enc.end();
                        return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                    } }.f,
                );
                recordGateRow(tracker,cs.p2_line, if (cs.lse) "q2_rerank_lse_3880" else "q2_rerank_k16_3880", if (cs.lse) q2.q2_rerank_blk_lse_bundle.fn_name_z else q2.q2_rerank_blk_nolse_k16_bundle.fn_name_z, cs.p2_calls, r2.v1_us, r2.v2_us);
            }
        }
    }

    // 3. Q2 GEMV Top-32 (`BM=1,2,3`, `L173`/`L177`/`L260`/`L261`) + Rerank (`L153`/`L155`)
    {
        const ntgs = q2.numTgsForGemv(vocab);
        const pso_rr_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_lse_bundle);
        const pso_rr_k16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_nolse_k16_bundle);

        for ([_]u32{ 1, 2, 3 }) |bm| {
            for ([_]bool{ false, true }) |lse| {
                var x_rot = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(k_dim) }, .float16);
                defer x_rot.deinit();
                fillF16(x_rot.slice(f16), 0xD400 + bm * 2 + @intFromBool(lse), 0.4);
                var ov1 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .float32);
                defer ov1.deinit();
                var oi1 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .int32);
                defer oi1.deinit();
                var om1 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs) }, .float32);
                defer om1.deinit();
                var os1 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs) }, .float32);
                defer os1.deinit();
                var ov2 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .float32);
                defer ov2.deinit();
                var oi2 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .int32);
                defer oi2.deinit();
                var om2 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs) }, .float32);
                defer om2.deinit();
                var os2 = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs) }, .float32);
                defer os2.deinit();

                const p1_hdr = try std.fmt.allocPrint(allocator, "#define HINT8_STEP 15\n#define NEED_LSE {d}\n#define TOP_K_P1_IS_1 0\n#define STAGE_X 1\n#define SUM64_TG 1\n", .{@intFromBool(lse)});
                defer allocator.free(p1_hdr);
                const p1_ins = [_]qs.Tensor{ x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t };
                const p1_outs_l1 = [_]qs.Tensor{ ov1.t, oi1.t, om1.t, os1.t };
                const p1_outs_l0 = [_]qs.Tensor{ ov1.t, oi1.t };
                const p1_onames_l1 = [_][]const u8{ "out_v", "out_i", "out_max", "out_sum" };
                const p1_onames_l0 = [_][]const u8{ "out_v", "out_i" };
                var v1_p1 = try compileV1Dflash2Custom(allocator, ctx, if (lse) "tnx_q2_g64_gemv_top32_lse1_k10_sx1_sg1" else "tnx_q2_g64_gemv_top32_lse0_k10_sx1_sg1", p1_hdr, v1_hint8_decode_src, &.{ "x_rot", "wq_q2", "ws_q2", "wb_q2", "mask" }, if (lse) &p1_onames_l1 else &p1_onames_l0, &.{
                    .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
                    .{ .name = "HAS_MASK", .value = .{ .int = 1 } },
                    .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                    .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                    .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                    .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                    .{ .name = "XT", .value = .{ .dtype = .float16 } },
                    .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
                }, &p1_ins, if (lse) &p1_outs_l1 else &p1_outs_l0);
                defer v1_p1.deinit(allocator);

                const bundle = try q2.q2GemvBundleFor(bm, lse);
                const pso_p1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = bm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = true, .need_lse = lse };
                _ = try dispatchV1Custom(ctx, &v1_p1, &p1_ins, if (lse) &p1_outs_l1 else &p1_outs_l0, .{ ntgs * 256, 1, 1 }, .{ 256, 1, 1 }, false);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2GemvTop32WithPso(&enc, pso_p1, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ov2.t, oi2.t, if (lse) om2.t else null, if (lse) os2.t else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try checkExactU32("q2_gemv_out_v", ov1.slice(u32), ov2.slice(u32));
                try checkExactU32("q2_gemv_out_i", oi1.slice(u32), oi2.slice(u32));
                if (lse) {
                    try checkExactU32("q2_gemv_out_max", om1.slice(u32), om2.slice(u32));
                    try checkExactU32("q2_gemv_out_sum", os1.slice(u32), os2.slice(u32));
                }

                if (bm == 3 and !lse) {
                    const pm = try compileMutantBundle(allocator, ctx, bundle, "(ACC_) = fma(d_, qs_f, fma(sx_, qb_f, (ACC_)));", "(ACC_) = fma(d_, qs_f * 0.5f, fma(sx_, qb_f, (ACC_)));");
                    var ovm = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .float32);
                    defer ovm.deinit();
                    var oim = try allocGuardedTensor(ctx, &.{ @intCast(bm), @intCast(ntgs), 4 }, .int32);
                    defer oim.deinit();
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2GemvTop32WithPso(&enc, pm, p1_spec, x_rot.t, wq_q2_v1.t, ws_q2_v1.t, wb_q2_v1.t, mask.t, ovm.t, oim.t, null, null);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try std.testing.expect(!std.mem.eql(u32, ov1.slice(u32), ovm.slice(u32)));
                }

                if (do_timing and bm == 3) {
                    const V1C = struct { ctx: *qs.Context, v1: *const CompiledV1, ins: []const qs.Tensor, outs: []const qs.Tensor, g: [3]u32, tg: [3]u32 };
                    const V2P1 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2Pass1Spec, xr: qs.Tensor, wqq: qs.Tensor, wsq: qs.Tensor, wbq: qs.Tensor, m: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor };
                    const r1 = try runAbbaPair(
                        V1C{ .ctx = ctx, .v1 = &v1_p1, .ins = &p1_ins, .outs = if (lse) &p1_outs_l1 else &p1_outs_l0, .g = .{ ntgs * 256, 1, 1 }, .tg = .{ 256, 1, 1 } },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                        V2P1{ .ctx = ctx, .pso = pso_p1, .spec = p1_spec, .xr = x_rot.t, .wqq = wq_q2_v1.t, .wsq = ws_q2_v1.t, .wbq = wb_q2_v1.t, .m = mask.t, .ov = ov2.t, .oi = oi2.t, .om = if (lse) om2.t else null, .os = if (lse) os2.t else null },
                        struct { fn f(c: V2P1, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2GemvTop32WithPso(&enc, c.pso, c.spec, c.xr, c.wqq, c.wsq, c.wbq, c.m, c.ov, c.oi, c.om, c.os);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                    recordGateRow(tracker,if (lse) 177 else 173, if (lse) "q2_gemv_bm3_lse1" else "q2_gemv_bm3_lse0", bundle.fn_name_z, if (lse) 94 else 111, r1.v1_us, r1.v2_us);

                    // Time L153 (lse, num_tgs=1940) & L155 (nolse_k16, num_tgs=1940)
                    const topk: u32 = if (lse) 16 else 1;
                    var tid1 = try allocGuardedTensor(ctx, if (lse) &.{ 3, 16 } else &.{3}, .int32);
                    defer tid1.deinit();
                    var tlp1 = try allocGuardedTensor(ctx, &.{ 3, 16 }, .float32);
                    defer tlp1.deinit();
                    var tid2 = try allocGuardedTensor(ctx, if (lse) &.{ 3, 16 } else &.{3}, .int32);
                    defer tid2.deinit();
                    var tlp2 = try allocGuardedTensor(ctx, &.{ 3, 16 }, .float32);
                    defer tlp2.deinit();
                    const p2_hdr = if (lse)
                        "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 1\n#define RETURN_TOPK 1\n#define RERANK_K 32\n"
                    else
                        "#define HINT8_STEP 17\n#define IS_ROW_MODE 0\n#define NEED_LSE 0\n#define RETURN_TOPK 0\n#define RERANK_K 16\n";
                    const p2_ins_l1 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t, om1.t, os1.t };
                    const p2_ins_l0 = [_]qs.Tensor{ x_rot.t, wq.t, ws.t, ov1.t, oi1.t };
                    const p2_in_l1 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i", "out_max", "out_sum" };
                    const p2_in_l0 = [_][]const u8{ "x_rot", "wq", "ws", "out_v", "out_i" };
                    const p2_outs_l1 = [_]qs.Tensor{ tid1.t, tlp1.t };
                    const p2_outs_l0 = [_]qs.Tensor{tid1.t};
                    const p2_on_l1 = [_][]const u8{ "top_ids", "top_lps" };
                    const p2_on_l0 = [_][]const u8{"top_ids"};
                    var v1_p2 = try compileV1Dflash2Custom(allocator, ctx, if (lse) "tnx_q2_top32_rerank_blk_lse" else "tnx_q2_top32_rerank_blk_nolse_k16", p2_hdr, v1_hint8_decode_src, if (lse) &p2_in_l1 else &p2_in_l0, if (lse) &p2_on_l1 else &p2_on_l0, &.{
                        .{ .name = "VOCAB", .value = .{ .int = @intCast(vocab) } },
                        .{ .name = "NUM_TGS", .value = .{ .int = @intCast(ntgs) } },
                        .{ .name = "TOP_K_P1", .value = .{ .int = 4 } },
                        .{ .name = "TOPK", .value = .{ .int = @intCast(topk) } },
                        .{ .name = "SOFTCAP_BITS", .value = .{ .int = 0 } },
                        .{ .name = "INV_SOFTCAP_BITS", .value = .{ .int = 0 } },
                        .{ .name = "XT", .value = .{ .dtype = .float16 } },
                        .{ .name = "TY", .value = .{ .dtype = .bfloat16 } },
                    }, if (lse) &p2_ins_l1 else &p2_ins_l0, if (lse) &p2_outs_l1 else &p2_outs_l0);
                    defer v1_p2.deinit(allocator);
                    const p2_spec: q2.Q2RerankBlkSpec = .{ .m_rows = 3, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = ntgs, .topk = topk, .need_lse = lse };
                    const pso_p2 = if (lse) pso_rr_lse else pso_rr_k16;
                    const V2P2 = struct { ctx: *qs.Context, pso: qs.Pipeline, spec: q2.Q2RerankBlkSpec, xr: qs.Tensor, wq: qs.Tensor, ws: qs.Tensor, ov: qs.Tensor, oi: qs.Tensor, om: ?qs.Tensor, os: ?qs.Tensor, tid: qs.Tensor, tlp: ?qs.Tensor };
                    const r2 = try runAbbaPair(
                        V1C{ .ctx = ctx, .v1 = &v1_p2, .ins = if (lse) &p2_ins_l1 else &p2_ins_l0, .outs = if (lse) &p2_outs_l1 else &p2_outs_l0, .g = .{ 256, 3, 1 }, .tg = .{ 256, 1, 1 } },
                        struct { fn f(c: V1C, t: bool) !f64 { return dispatchV1Custom(c.ctx, c.v1, c.ins, c.outs, c.g, c.tg, t); } }.f,
                        V2P2{ .ctx = ctx, .pso = pso_p2, .spec = p2_spec, .xr = x_rot.t, .wq = wq.t, .ws = ws.t, .ov = ov2.t, .oi = oi2.t, .om = if (lse) om2.t else null, .os = if (lse) os2.t else null, .tid = tid2.t, .tlp = if (lse) tlp2.t else null },
                        struct { fn f(c: V2P2, t: bool) !f64 {
                            var cb = try c.ctx.beginCommandBuffer(t);
                            var enc = try cb.beginCompute();
                            try q2.encodeQ2RerankBlkWithPso(&enc, c.pso, c.spec, c.xr, c.wq, c.ws, c.ov, c.oi, c.om, c.os, c.tid, c.tlp);
                            enc.end();
                            return (try cb.commitAndWait()).elapsedMs() * 1000.0;
                        } }.f,
                    );
                    recordGateRow(tracker,if (lse) 153 else 155, if (lse) "q2_rerank_lse_1940" else "q2_rerank_k16_1940", if (lse) q2.q2_rerank_blk_lse_bundle.fn_name_z else q2.q2_rerank_blk_nolse_k16_bundle.fn_name_z, if (lse) 128 else 126, r2.v1_us, r2.v2_us);
                }
            }
        }
    }
    std.debug.print("[PR15-D] PASS: L750 + Q2 NAX SmallM + Q2 GEMV BM=1..3 + Rerank 0-ULP + 5 GPU mutants\n", .{});
}

// =============================================================================
// Entry points: parity (no timing) and 1-process A/B/B/A speed gate
// =============================================================================

fn runAll(do_timing: bool) !void {
    try verifyDflash2Digest();

    const allocator = std.heap.c_allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const h4l_hdr = try extractH4lFastHeader(allocator);
    defer allocator.free(h4l_hdr);

    var tracker: harness.SpeedGateTracker = .{};
    const tr_opt: ?*harness.SpeedGateTracker = if (do_timing) &tracker else null;

    try runFamilyA(allocator, &ctx, h4l_hdr, do_timing, tr_opt);
    try runFamilyB(allocator, &ctx, do_timing, tr_opt);
    try runFamilyC(allocator, &ctx, do_timing, tr_opt);
    try runFamilyD(allocator, &ctx, do_timing, tr_opt);

    if (do_timing) {
        // 2 (A) + 10 (B) + 10 (C) + 9 (D) = 31 served rows
        try tracker.finish(31, "pr15_dflash2_verify");
    }
}

test "gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 18 GPU mutants across all 4 families" {
    try runAll(false);
}

test "gpu-pr15-dflash2-verify-abba: 0-ULP + 1-process M5 Ultra speed gate across 31 served rows" {
    try runAll(true);
}
