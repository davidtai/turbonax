// SPDX-License-Identifier: Apache-2.0
//! Package A (`groups/attn/`) GPU Verification Gate (`davidtai/turbonax#79` / `#104`):
//!   - 0-ULP bit-exact parity against verbatim v1 Metal sources (`src/attention/*.metal`, `src/dit/*.metal`)
//!     on identical `MTLBuffer`s with distinct V1/V2 guarded sentinels across all v1 test & model shapes
//!     (BF16 + FP16, chains + verify trees, multi-pass, strided views, all `MPAD`/`GS`/`BITS`, all quant arms).
//!   - Rule-7 0-ULP equivalence proof between `groups/qsa` `Int8RowQuantCore` and `AttnInt8QuantCore`.
//!   - Independent `f64` CPU reference oracles with planted controls.
//!   - Compiled GPU kernel mutants across every family (dropped key/page/block, wrong rounding) verified RED.
//!   - Null-validated paired A/B/B/A GPU speed suite across all 10 Package A entry points.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const attn = @import("turbonax_attn");
const qsa = @import("turbonax_qsa");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const v1_mpp = @embedFile("v1_mpp_metal");
// v1's kernel texts, kept unchanged as the bit reference (`ref/v1/ORIGIN.txt`, `v1_reference_test.zig`).
const v1_nax_tiles = @embedFile("ref/v1/attention/nax_tiles.metal");
const v1_nax_attn = @embedFile("ref/v1/attention/nax_attention.metal");
const v1_nax_entry = @embedFile("ref/v1/attention/nax_attention_entry.metal");
const v1_nax_256q8_entry = @embedFile("ref/v1/attention/nax_attention_256q8_entry.metal");
const v1_lane_partial = @embedFile("ref/v1/attention/lane_attn_partial.metal");
const v1_lane_tail = @embedFile("ref/v1/attention/lane_attn_tail.metal");
const v1_lane_merge = @embedFile("ref/v1/attention/lane_attn_merge.metal");
const v1_qsa_score_hdr = @embedFile("ref/v1/attention/qsa_score_header.metal");
const v1_qkv_mpp = @embedFile("ref/v1/attention/qkv_mpp.metal");
const v1_i8_quant = @embedFile("v1_int8_attn_quant_metal");
const v1_i8_vprep = @embedFile("v1_int8_attn_vprep_metal");
const v1_i8_attn = @embedFile("v1_int8_attn_metal");

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f16ToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

fn elemToF32(dt: qs.DType, b: u16) f32 {
    return if (dt == .float16) f16ToF32(b) else bf16ToF32(b);
}

fn makeStridedView4(base: qs.Tensor, shape: [4]i32, strides: [4]i64) qs.Tensor {
    var v = base;
    v.ndim = 4;
    v.shape = @splat(0);
    v.strides = @splat(0);
    for (0..4) |i| {
        v.shape[i] = shape[i];
        v.strides[i] = strides[i];
    }
    return v;
}

fn rintF32(x: f32) i32 {
    const fl = @floor(x);
    const diff = x - fl;
    if (diff > 0.5) return @intFromFloat(fl + 1.0);
    if (diff < 0.5) return @intFromFloat(fl);
    const i: i32 = @intFromFloat(fl);
    return if (@mod(i, 2) == 0) i else i + 1;
}

/// Counts exact host-predicted int8 code flips between `v / sc` and `v * (1 / sc)` on contiguous bf16 blocks.
fn countHostDivideFlips(bf16_vals: []const u16, block_elems: usize, eps: f32) usize {
    var flips: usize = 0;
    const n_blocks = bf16_vals.len / block_elems;
    for (0..n_blocks) |bi| {
        const blk = bf16_vals[bi * block_elems ..][0..block_elems];
        var amax: f32 = 0.0;
        for (blk) |b| amax = @max(amax, @abs(bf16ToF32(b)));
        const sc = @max(amax, eps) / 127.0;
        const inv = 1.0 / sc;
        for (blk) |b| {
            const v = bf16ToF32(b);
            const q_div = std.math.clamp(rintF32(v / sc), -127, 127);
            const q_mul = std.math.clamp(rintF32(v * inv), -127, 127);
            if (q_div != q_mul) flips += 1;
        }
    }
    return flips;
}

/// Ported verbatim from `src/attention/nax_attention.zig:tieBlocks`:
/// fills `block`-element chunks with bf16 values whose int8 codes differ between `x / sc` and
/// `x * (1 / sc)` (`blk[0] = a` is each block's absmax), followed by one block below the `1e-6`
/// scale floor. Returns the planted tie count (sum of `at - 1` across non-floor blocks).
fn tieBlocks(rnd: std.Random, v: []f32, block: usize) usize {
    const n = v.len / block;
    var planted_ties: usize = 0;
    for (0..n - 1) |bi| {
        const a: f32 = 1.0 + @as(f32, @floatFromInt(rnd.uintLessThan(u32, 64))) / 64.0;
        const sc = a / 127.0;
        const inv = 1.0 / sc;
        const blk = v[bi * block ..][0..block];
        @memset(blk, 0);
        blk[0] = a;
        var at: usize = 1;
        var bits: u32 = 0x3c80_0000;
        while (at < block and bits < @as(u32, @bitCast(a))) : (bits += 0x1_0000) {
            const x: f32 = @bitCast(bits);
            if (@round(x / sc) == @round(x * inv)) continue;
            blk[at] = if (at % 2 == 0) x else -x;
            at += 1;
        }
        planted_ties += at - 1;
    }
    for (v[(n - 1) * block ..][0..block]) |*x| x.* = rnd.floatNorm(f32) * 1e-8;
    return planted_ties;
}

const QuantPinData = struct {
    vals: []f32,
    planted_ties: usize,
};

/// Ported verbatim from `src/attention/nax_attention.zig:quantPinInput`.
fn quantPinInput(allocator: std.mem.Allocator, rnd: std.Random, h: usize, l: usize, d: usize, rows: usize, key: bool) !QuantPinData {
    const v = try allocator.alloc(f32, h * l * d);
    for (v) |*x| x.* = rnd.floatNorm(f32) * 0.4;
    const head = l * d;
    var planted_ties: usize = 0;
    if (!key) {
        for (0..h) |hh| planted_ties += tieBlocks(rnd, v[hh * head ..][0 .. l / rows * rows * d], rows * d);
        return .{ .vals = v, .planted_ties = planted_ties };
    }
    for (v[0..head], 0..) |*x, i| x.* += 2.0 * @as(f32, @floatFromInt(i % d)) / @as(f32, @floatFromInt(d)) - 1.0;
    const half = v[head..][0 .. l / 2 * d];
    planted_ties += tieBlocks(rnd, half[0 .. half.len / (rows * d) * rows * d], rows * d);
    for (v[head + half.len ..][0..half.len], half) |*m, x| m.* = -x;
    for (v[2 * head ..][0..head]) |*x| x.* = rnd.floatNorm(f32) * 1e-8;
    return .{ .vals = v, .planted_ties = planted_ties };
}

/// FNV-1a 64-bit hash over `(i32(codes), f32(scales))` matching `src/attention/nax_attention.zig:quantHash`.
fn quantHash(allocator: std.mem.Allocator, codes: []const i8, scales: []const f32) !u64 {
    const c32 = try allocator.alloc(i32, codes.len);
    defer allocator.free(c32);
    for (codes, c32) |c, *dst| dst.* = c;
    var hs = std.hash.Fnv1a_64.init();
    hs.update(std.mem.sliceAsBytes(c32));
    hs.update(std.mem.sliceAsBytes(scales));
    return hs.final();
}

fn fillBf16(dst: []u16, seed: u64, amp: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5 - 1.0;
        slot.* = harness.f32ToBf16Bits(u * amp);
    }
}

fn fillF16(dst: []u16, seed: u64, amp: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32767.5 - 1.0;
        const h: f16 = @floatCast(u * amp);
        slot.* = @bitCast(h);
    }
}

fn fillFloat16OrBf16(t: qs.Tensor, seed: u64, amp: f32) void {
    if (t.dtype == .float16) {
        fillF16(t.hostSlice(u16).?, seed, amp);
    } else {
        fillBf16(t.hostSlice(u16).?, seed, amp);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const raw: i16 = @intCast((r >> 56) & 0xFF);
        slot.* = @intCast(@mod(raw, 255) - 127);
    }
}

fn fillU32(dst: []u32, seed: u64) void {
    for (dst, 0..) |*slot, i| {
        slot.* = @truncate(harness.splitmix64(seed +% @as(u64, @intCast(i))));
    }
}

fn allocScalarF32(arena: *qs.Arena, val: f32) !qs.Tensor {
    const raw = try arena.allocTensor(&.{1}, .float32);
    raw.hostSlice(f32).?[0] = val;
    var s = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), &.{}, .float32);
    s.owner = raw.owner;
    return s;
}

fn fillF32Pos(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = harness.splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 65535.0;
        slot.* = lo + u * (hi - lo);
    }
}

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    name: []const u8,
    in_names: []const []const u8,
    out_names: []const []const u8,
    source: []const u8,
    header: []const u8,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    targs: []const qmlx.custom_kernel.TemplateBinding,
) !V1Compiled {
    const desc: qmlx.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, inputs, outputs, targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn execV1(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    grid_th: [3]u32,
    tg_th: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, inputs, outputs, grid_th, tg_th, null);
    enc.end();
    _ = try cb.commitAndWait();
}

fn verifyGuardedExact(label: []const u8, v1: harness.GuardedTensor, v2: harness.GuardedTensor, expected_elems: usize) !void {
    try std.testing.expectEqual(expected_elems, v1.elems);
    const mis = try harness.assertGuardedEqualAndUntouched(v1, v2, label);
    try std.testing.expectEqual(@as(usize, 0), mis);
}

fn expectMissingFcCompileError(dev: qs.Device, msl: []const u8, fn_name_z: [:0]const u8) !void {
    if (dev.compileKernelFc(.msl, msl, fn_name_z, .mlx_safe, &.none)) |p_bad| {
        var p_mut = p_bad;
        p_mut.deinit();
        return error.MissingFnConstantWasNotRefused;
    } else |err| {
        try std.testing.expectEqual(qs.Error.PipelineCompileFailed, err);
    }
}

fn patchSingleOccurrence(allocator: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const pos = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, pos + 1, needle) != null) return error.MutantNeedleAmbiguous;
    var out = try allocator.alloc(u8, src.len - needle.len + repl.len);
    @memcpy(out[0..pos], src[0..pos]);
    @memcpy(out[pos .. pos + repl.len], repl);
    @memcpy(out[pos + repl.len ..], src[pos + needle.len ..]);
    return out;
}

// ══════════════════════════════════════════════════════════════════════════════
// 1. NAX Dense Prefill Attention (`dk128/192, dv128, wn1/2, bf16/f16, multi-pass)
// ══════════════════════════════════════════════════════════════════════════════

fn runDenseNaxCase(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    b: u32,
    dk: u32,
    h: u32,
    hk: u32,
    ql: u32,
    kl: u32,
    kv_cap: u32,
    transposed_qkv: bool,
    window: u32,
    has_sinks: bool,
    wn: u32,
    dt: qs.DType,
    edges: []const u32,
    seed: u64,
    v1_hdr: []const u8,
) !void {
    try arena.reset();
    const wm: u32 = 4 / wn;
    const bq: u32 = 16 * wm;
    const nq = (ql + bq - 1) / bq;
    const nk = (kl + 31) / 32;
    const cap = @max(kv_cap, kl);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));

    const q = if (transposed_qkv) blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(ql), @intCast(h), @intCast(dk) }, dt);
        fillFloat16OrBf16(raw, seed, 0.5);
        break :blk makeStridedView4(
            raw,
            .{ @intCast(b), @intCast(h), @intCast(ql), @intCast(dk) },
            .{ @intCast(@as(usize, ql) * h * dk), @intCast(dk), @intCast(@as(usize, h) * dk), 1 },
        );
    } else blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(h), @intCast(ql), @intCast(dk) }, dt);
        fillFloat16OrBf16(raw, seed, 0.5);
        break :blk raw;
    };
    const k = if (transposed_qkv) blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(cap), @intCast(hk), @intCast(dk) }, dt);
        fillFloat16OrBf16(raw, seed + 1, 0.5);
        break :blk makeStridedView4(
            raw,
            .{ @intCast(b), @intCast(hk), @intCast(kl), @intCast(dk) },
            .{ @intCast(@as(usize, cap) * hk * dk), @intCast(dk), @intCast(@as(usize, hk) * dk), 1 },
        );
    } else if (cap > kl) blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(hk), @intCast(cap), @intCast(dk) }, dt);
        fillFloat16OrBf16(raw, seed + 1, 0.5);
        break :blk makeStridedView4(
            raw,
            .{ @intCast(b), @intCast(hk), @intCast(kl), @intCast(dk) },
            .{ @intCast(@as(usize, hk) * cap * dk), @intCast(@as(usize, cap) * dk), @intCast(dk), 1 },
        );
    } else blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(hk), @intCast(kl), @intCast(dk) }, dt);
        fillFloat16OrBf16(raw, seed + 1, 0.5);
        break :blk raw;
    };
    const v = if (transposed_qkv) blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(cap), @intCast(hk), 128 }, dt);
        fillFloat16OrBf16(raw, seed + 2, 0.5);
        break :blk makeStridedView4(
            raw,
            .{ @intCast(b), @intCast(hk), @intCast(kl), 128 },
            .{ @intCast(@as(usize, cap) * hk * 128), 128, @intCast(@as(usize, hk) * 128), 1 },
        );
    } else if (cap > kl) blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(hk), @intCast(cap), 128 }, dt);
        fillFloat16OrBf16(raw, seed + 2, 0.5);
        break :blk makeStridedView4(
            raw,
            .{ @intCast(b), @intCast(hk), @intCast(kl), 128 },
            .{ @intCast(@as(usize, hk) * cap * 128), @intCast(@as(usize, cap) * 128), 128, 1 },
        );
    } else blk: {
        const raw = try arena.allocTensor(&.{ @intCast(b), @intCast(hk), @intCast(kl), 128 }, dt);
        fillFloat16OrBf16(raw, seed + 2, 0.5);
        break :blk raw;
    };
    const sinks = try arena.allocTensor(&.{@intCast(if (has_sinks) h else 1)}, dt);
    fillFloat16OrBf16(sinks, seed + 3, 1.0);

    const multi_pass = (edges.len > 2);
    const state_elems: usize = @as(usize, b) * @as(usize, h) * @as(usize, nq) * @as(usize, bq) * 130;
    const dummy_s_in = try arena.allocTensor(&.{1}, .float32);
    const dummy_s_out = try arena.allocTensor(&.{1}, .float32);
    const st_a_v1 = if (multi_pass) try arena.allocTensor(&.{@intCast(state_elems)}, .float32) else dummy_s_out;
    const st_b_v1 = if (multi_pass) try arena.allocTensor(&.{@intCast(state_elems)}, .float32) else dummy_s_out;
    const st_a_v2 = if (multi_pass) try arena.allocTensor(&.{@intCast(state_elems)}, .float32) else dummy_s_out;
    const st_b_v2 = if (multi_pass) try arena.allocTensor(&.{@intCast(state_elems)}, .float32) else dummy_s_out;
    const out_v1_g = try harness.allocGuardedTensor(arena, &.{ @intCast(b), @intCast(ql), @intCast(h), 128 }, dt, false);
    const out_v2_g = try harness.allocGuardedTensor(arena, &.{ @intCast(b), @intCast(ql), @intCast(h), 128 }, dt, true);
    const params_t = try arena.allocTensor(&.{16}, .int32);
    const dummy_o = try arena.allocTensor(&.{1}, dt);

    var cur_in_v1 = dummy_s_in;
    var cur_in_v2 = dummy_s_in;
    const nq_aligned = ql / bq;
    const nk_aligned = kl / 32;

    for (edges[0 .. edges.len - 1], edges[1..], 0..) |kb_beg, kb_end, pi| {
        const first = (pi == 0);
        const last = (pi == edges.len - 2);
        const cur_out_v1 = if (last) dummy_s_out else (if (pi % 2 == 0) st_a_v1 else st_b_v1);
        const cur_out_v2 = if (last) dummy_s_out else (if (pi % 2 == 0) st_a_v2 else st_b_v2);
        const y1 = if (last) out_v1_g.view else dummy_o;
        const y2 = if (last) out_v2_g.view else dummy_o;

        const pvals = [16]i32{
            @intCast(b),             @intCast(h),               @intCast(dk),             @intCast(ql),
            @intCast(kl),            @intCast(h / hk),          @bitCast(scale),          @intCast(nq),
            @intCast(nk),            @intCast(nq_aligned),      @intCast(nk_aligned),     @intCast(ql - nq_aligned * bq),
            @intCast(kl - nk_aligned * 32), @as(i32, @intCast(kl)) - @as(i32, @intCast(ql)), @intCast(kb_beg), @intCast(kb_end),
        };
        @memcpy(params_t.hostSlice(i32).?, &pvals);

        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "WM", .value = .{ .int = @intCast(wm) } },
            .{ .name = "WN", .value = .{ .int = @intCast(wn) } },
            .{ .name = "WINDOW", .value = .{ .int = @intCast(window) } },
            .{ .name = "DK", .value = .{ .int = @intCast(dk) } },
            .{ .name = "ALIGN_Q", .value = .{ .bool_ = (ql % bq) == 0 } },
            .{ .name = "ALIGN_K", .value = .{ .bool_ = (kl % 32) == 0 } },
            .{ .name = "HAS_SINKS", .value = .{ .bool_ = has_sinks } },
            .{ .name = "FIRST", .value = .{ .bool_ = first } },
            .{ .name = "LAST", .value = .{ .bool_ = last } },
        };
        const ins_v1 = [_]qs.Tensor{ q, k, v, sinks, cur_in_v1, params_t };
        const outs_v1 = [_]qs.Tensor{ y1, cur_out_v1 };
        var v1c = try compileV1(allocator, ctx, "msv_nax_attn_dk_128", &.{ "q", "k", "v", "sinks", "state", "params" }, &.{ "out", "state_out" }, v1_nax_entry, v1_hdr, &ins_v1, &outs_v1, &targs);
        defer v1c.deinit(allocator);
        try execV1(ctx, &v1c, &ins_v1, &outs_v1, .{ nq * 128, h, b }, .{ 128, 1, 1 });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k, .v = v, .sinks = sinks, .state_in = cur_in_v2, .out = y2, .state_out = cur_out_v2,
        }, .{
            .B = b, .H = h, .HKV = hk, .DK = dk, .qL = ql, .kL = kl, .wn = wn, .scale = scale, .window = window,
            .do_causal = true, .has_sinks = has_sinks, .first_pass = first, .last_pass = last,
            .kb_begin = kb_beg, .kb_end = kb_end,
            .q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
            .k_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
            .v_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
            .o_strides = .{ @intCast(@as(usize, ql) * h * 128), 128, @intCast(@as(usize, h) * 128) },
        });
        enc.end();
        _ = try cb.commitAndWait();

        cur_in_v1 = cur_out_v1;
        cur_in_v2 = cur_out_v2;
    }

    try verifyGuardedExact("dense_nax", out_v1_g, out_v2_g, @as(usize, b) * @as(usize, ql) * @as(usize, h) * 128);
}

test "gpu-pkg-a-attn-parity: 1. nax_attention dense dk128/192 wn1/2 (bf16 + f16 + strided + B=2 + multi-pass + mutant)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const v1_hdr = try std.fmt.allocPrint(alloc, "{s}\n{s}\n", .{ v1_nax_tiles, v1_nax_attn });
    defer alloc.free(v1_hdr);

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const cases = [_]struct { h: u32, hk: u32, ql: u32, kl: u32, window: u32, sinks: bool }{
        .{ .h = 4, .hk = 2, .ql = 100, .kl = 300, .window = 0, .sinks = false },
        .{ .h = 8, .hk = 1, .ql = 128, .kl = 128, .window = 0, .sinks = false },
        .{ .h = 8, .hk = 2, .ql = 200, .kl = 333, .window = 128, .sinks = true },
        .{ .h = 4, .hk = 4, .ql = 64, .kl = 64, .window = 16, .sinks = false },
        .{ .h = 4, .hk = 4, .ql = 40, .kl = 40, .window = 8, .sinks = true },
        .{ .h = 32, .hk = 4, .ql = 700, .kl = 1300, .window = 513, .sinks = true },
    };
    var case_count: usize = 0;
    for ([_]u32{ 128, 192 }) |dk| {
        for (cases, 0..) |cs, ci| {
            const nk = (cs.kl + 31) / 32;
            for ([_]u32{ 1, 2 }) |wn| {
                try runDenseNaxCase(alloc, &ctx, &arena, 1, dk, cs.h, cs.hk, cs.ql, cs.kl, cs.kl, false, cs.window, cs.sinks, wn, .bfloat16, &.{ 0, nk }, 100 + ci * 7 + dk + wn, v1_hdr);
                case_count += 1;
            }
        }
        // FP16 coverage + genuine transposed [B, L, H, D] & padded KV-cache views + B=2
        for ([_]u32{ 1, 2 }) |wn| {
            try runDenseNaxCase(alloc, &ctx, &arena, 2, dk, 8, 2, 100, 220, 320, true, 128, true, wn, .bfloat16, &.{ 0, 7 }, 400 + dk + wn, v1_hdr);
            try runDenseNaxCase(alloc, &ctx, &arena, 2, dk, 8, 2, 100, 220, 320, false, 0, false, wn, .float16, &.{ 0, 7 }, 500 + dk + wn, v1_hdr);
            try runDenseNaxCase(alloc, &ctx, &arena, 1, dk, 8, 2, 200, 333, 400, true, 128, true, wn, .float16, &.{ 0, 11 }, 600 + dk + wn, v1_hdr);
            case_count += 3;
        }
    }
    // Multi-pass bit-exactness across dk128 + dk192, WN=1 + WN=2, bf16 + f16, sinks=true/false, B=2, strided views
    try runDenseNaxCase(alloc, &ctx, &arena, 2, 128, 4, 2, 100, 300, 352, false, 0, true, 1, .bfloat16, &.{ 0, 3, 6, 10 }, 901, v1_hdr);
    try runDenseNaxCase(alloc, &ctx, &arena, 1, 128, 4, 2, 100, 300, 352, true, 0, true, 2, .float16, &.{ 0, 3, 6, 10 }, 902, v1_hdr);
    try runDenseNaxCase(alloc, &ctx, &arena, 1, 192, 4, 2, 100, 300, 300, false, 0, true, 1, .bfloat16, &.{ 0, 3, 6, 10 }, 903, v1_hdr);
    try runDenseNaxCase(alloc, &ctx, &arena, 2, 192, 4, 2, 100, 300, 352, true, 0, false, 2, .bfloat16, &.{ 0, 3, 6, 10 }, 904, v1_hdr);
    try runDenseNaxCase(alloc, &ctx, &arena, 1, 192, 4, 2, 100, 300, 300, false, 0, false, 1, .float16, &.{ 0, 3, 6, 10 }, 905, v1_hdr);
    case_count += 5;

    // Deliberate GPU mutant: drop last key block in dk192_wn2 -> must diverge from v1!
    try arena.reset();
    // Rule-2 fail-closed check: missing required function constants MUST fail pipeline creation.
    try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_msl, fusion_gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_fn);

    const mut_src = try patchSingleOccurrence(alloc, fusion_gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_msl, "for (int kb = kb_lo; kb < kb_hi; ++kb)", "for (int kb = kb_lo; kb + 1 < kb_hi; ++kb)");
    defer alloc.free(mut_src);
    var dense_mut_fc: qs.FnConstants = .{};
    try dense_mut_fc.putBool(0, true);
    try dense_mut_fc.putBool(1, false);
    try dense_mut_fc.putBool(2, true);
    try dense_mut_fc.putBool(3, true);
    try dense_mut_fc.putBool(4, true);
    try dense_mut_fc.putBool(5, true);
    try dense_mut_fc.putBool(6, false);
    var mut_pso = try ctx.dev.compileKernelFc(.msl, mut_src, fusion_gen.attn_dense_nax_dk192_dv128_wn2_bf16_metal_fn, .mlx_safe, &dense_mut_fc);
    defer mut_pso.deinit();
    const q = try arena.allocTensor(&.{ 1, 4, 64, 192 }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, 2, 128, 192 }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, 2, 128, 128 }, .bfloat16);
    const sk = try arena.allocTensor(&.{1}, .bfloat16);
    const st_in = try arena.allocTensor(&.{1}, .float32);
    const st_out = try arena.allocTensor(&.{1}, .float32);
    const y_ok_g = try harness.allocGuardedTensor(&arena, &.{ 1, 64, 4, 128 }, .bfloat16, false);
    const y_mut_g = try harness.allocGuardedTensor(&arena, &.{ 1, 64, 4, 128 }, .bfloat16, true);
    fillBf16(q.hostSlice(u16).?, 777, 0.5);
    fillBf16(k.hostSlice(u16).?, 778, 0.5);
    fillBf16(v.hostSlice(u16).?, 779, 0.5);
    const meta: attn.nax_attention.DenseNaxMeta = .{
        .B = 1, .H = 4, .HKV = 2, .DK = 192, .qL = 64, .kL = 128, .wn = 2, .scale = 1.0 / @sqrt(192.0), .window = 0,
        .kb_begin = 0, .kb_end = 4,
        .q_strides = .{ 4 * 64 * 192, 64 * 192, 192 }, .k_strides = .{ 2 * 128 * 192, 128 * 192, 192 },
        .v_strides = .{ 2 * 128 * 128, 128 * 128, 128 }, .o_strides = .{ 64 * 4 * 128, 128, 4 * 128 },
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sk, .state_in = st_in, .out = y_ok_g.view, .state_out = st_out }, meta);
        enc.end();
        _ = try cb.commitAndWait();
    }
    {
        const p: attn.AttnDenseNaxParams = .{
            .H = 4, .gqa_factor = 2, .scale = meta.scale, .NQ = 2, .NK = 4, .NQ_aligned = 2, .NK_aligned = 4,
            .qL_rem = 0, .kL_rem = 0, .qL_off = 64, .kb_begin = 0, .kb_end = 4, .window = 0,
            .q_str0_lo = 4 * 64 * 192, .q_str0_hi = 0, .q_str1_lo = 64 * 192, .q_str1_hi = 0, .q_str2_lo = 192, .q_str2_hi = 0,
            .k_str0_lo = 2 * 128 * 192, .k_str0_hi = 0, .k_str1_lo = 128 * 192, .k_str1_hi = 0, .k_str2_lo = 192, .k_str2_hi = 0,
            .v_str0_lo = 2 * 128 * 128, .v_str0_hi = 0, .v_str1_lo = 128 * 128, .v_str1_hi = 0, .v_str2_lo = 128, .v_str2_hi = 0,
            .o_str0_lo = 64 * 4 * 128, .o_str0_hi = 0, .o_str1_lo = 128, .o_str1_hi = 0, .o_str2_lo = 4 * 128, .o_str2_hi = 0,
        };
        const m_facts: qs.op_contract.Facts(attn.nax_attention.DenseNaxArg) = .init(.{
            .q = q.facts(), .k = k.facts(), .v = v.facts(), .sinks = sk.facts(),
            .state_in = st_in.facts(), .out = y_mut_g.view.facts(), .state_out = st_out.facts(),
        });
        const m_v = try qs.op_contract.validate(&attn.nax_attention.DENSE_NAX_CONTRACT, .metal, &m_facts, meta);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const root = attn.graphs.graph_attn_dense_nax_dk192_dv128_wn2_bf16.single;
        try enc.bindSpecializedPipeline(m_v.ticket(), mut_pso, &dense_mut_fc);
        try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
        try enc.setTensorReadOnly(k, comptime attn.common.bufSlot(root, "k"));
        try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
        try enc.setTensorReadOnly(sk, comptime attn.common.bufSlot(root, "sinks"));
        try enc.setTensorReadOnly(st_in, comptime attn.common.bufSlot(root, "state_in"));
        try enc.setTensor(y_mut_g.view, comptime attn.common.bufSlot(root, "out"));
        try enc.setTensor(st_out, comptime attn.common.bufSlot(root, "state_out"));
        try enc.setValue(attn.AttnDenseNaxParams, &p, comptime attn.common.paramsSlot(root));
        try enc.launchThreadgroups(m_v.ticket(), .{ 2, 4, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const killed = try harness.assertGuardedEqualAndUntouched(y_ok_g, y_mut_g, "dense_nax_mut");
    try std.testing.expect(killed > 100);
    std.debug.print("[pkg-a] 1. nax_attention dense: ALL {d} 0-ULP cases PASS (bf16+f16+strided+B=2+multi-pass), mutant killed ({d} diffs)\n", .{ case_count, killed });

    // Independent f64 causal+window+sinks oracle tuned so dropping the last key, dropping the sink,
    // AND widening the window by 1 key each shift the output by > 0.3 while the kernel matches f64.
    try arena.reset();
    {
        const h: u32 = 4;
        const hk: u32 = 2;
        const ql: u32 = 64;
        const kl: u32 = 96;
        const win: u32 = 32;
        const scale: f32 = 1.0 / @sqrt(128.0);
        const q_f = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ql), 128 }, .bfloat16);
        const k_f = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(kl), 128 }, .bfloat16);
        const v_f = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(kl), 128 }, .bfloat16);
        const sk_f = try arena.allocTensor(&.{@intCast(h)}, .bfloat16);
        const sti = try arena.allocTensor(&.{1}, .float32);
        const sto = try arena.allocTensor(&.{1}, .float32);
        const out_f = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(h), 128 }, .bfloat16);
        fillBf16(q_f.hostSlice(u16).?, 1901, 0.05);
        fillBf16(k_f.hostSlice(u16).?, 1902, 0.05);
        fillBf16(v_f.hostSlice(u16).?, 1903, 0.3);
        const k_lo_idx: usize = kl - win; // 64
        for (0..hk) |kh| {
            // Dominant in-window last key (ki = kl - 1 = 95): score ~ 4.07, balanced with sink = 4.0.
            const klast = (kh * kl + (kl - 1)) * 128;
            // Dominant just-outside-window key (ki = k_lo - 1 = 63): score ~ 4.75, opposite V sign.
            const kout = (kh * kl + (k_lo_idx - 1)) * 128;
            for (0..128) |d| {
                k_f.hostSlice(u16).?[klast + d] = harness.f32ToBf16Bits(0.6);
                v_f.hostSlice(u16).?[klast + d] = harness.f32ToBf16Bits(if (d % 2 == 0) 3.0 else -3.0);
                k_f.hostSlice(u16).?[kout + d] = harness.f32ToBf16Bits(0.7);
                v_f.hostSlice(u16).?[kout + d] = harness.f32ToBf16Bits(if (d % 2 == 0) -3.0 else 3.0);
            }
        }
        for (0..h) |hi| {
            for (0..128) |d| q_f.hostSlice(u16).?[(hi * ql + (ql - 1)) * 128 + d] = harness.f32ToBf16Bits(0.6);
            sk_f.hostSlice(u16).?[hi] = harness.f32ToBf16Bits(4.0);
        }
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_f, .k = k_f, .v = v_f, .sinks = sk_f, .state_in = sti, .out = out_f, .state_out = sto,
        }, .{
            .B = 1, .H = h, .HKV = hk, .DK = 128, .qL = ql, .kL = kl, .wn = 1, .scale = scale, .window = win,
            .do_causal = true, .has_sinks = true, .kb_begin = 0, .kb_end = 3,
            .q_strides = .{ h * ql * 128, ql * 128, 128 },
            .k_strides = .{ hk * kl * 128, kl * 128, 128 },
            .v_strides = .{ hk * kl * 128, kl * 128, 128 },
            .o_strides = .{ ql * h * 128, 128, h * 128 },
        });
        enc.end();
        _ = try cb.commitAndWait();

        // CPU f64 check on final query row (ql-1, causal pos = kl-1, window [kl-win, kl-1])
        const q_pos: usize = ql - 1;
        const c_pos: usize = kl - 1;
        var max_err: f64 = 0.0;
        var drop_last_err: f64 = 0.0;
        var no_sink_err: f64 = 0.0;
        var wider_win_err: f64 = 0.0;
        for (0..h) |hi| {
            const kh = hi / (h / hk);
            var scores_full: [96]f64 = undefined;
            const k_lo = c_pos + 1 - win;
            const sink_val: f64 = @floatCast(bf16ToF32(sk_f.hostSlice(u16).?[hi]));
            var m_full: f64 = sink_val;
            var m_drop: f64 = sink_val;
            var m_nosink: f64 = -std.math.inf(f64);
            var m_wide: f64 = sink_val;
            for ((k_lo - 1)..kl) |ki| {
                var dot: f64 = 0.0;
                for (0..128) |d| {
                    dot += @as(f64, bf16ToF32(q_f.hostSlice(u16).?[(hi * ql + q_pos) * 128 + d])) *
                        @as(f64, bf16ToF32(k_f.hostSlice(u16).?[(kh * kl + ki) * 128 + d]));
                }
                scores_full[ki] = dot * @as(f64, scale);
                if (scores_full[ki] > m_wide) m_wide = scores_full[ki];
                if (ki >= k_lo) {
                    if (scores_full[ki] > m_full) m_full = scores_full[ki];
                    if (scores_full[ki] > m_nosink) m_nosink = scores_full[ki];
                    if (ki + 1 < kl and scores_full[ki] > m_drop) m_drop = scores_full[ki];
                }
            }
            var l_full: f64 = @exp(sink_val - m_full);
            var l_drop: f64 = @exp(sink_val - m_drop);
            var l_nosink: f64 = 0.0;
            var l_wide: f64 = @exp(sink_val - m_wide);
            for ((k_lo - 1)..kl) |ki| {
                l_wide += @exp(scores_full[ki] - m_wide);
                if (ki >= k_lo) {
                    l_full += @exp(scores_full[ki] - m_full);
                    l_nosink += @exp(scores_full[ki] - m_nosink);
                    if (ki + 1 < kl) l_drop += @exp(scores_full[ki] - m_drop);
                }
            }
            for (0..128) |d| {
                var acc_f: f64 = 0.0;
                var acc_d: f64 = 0.0;
                var acc_ns: f64 = 0.0;
                var acc_w: f64 = 0.0;
                for ((k_lo - 1)..kl) |ki| {
                    const vv: f64 = @floatCast(bf16ToF32(v_f.hostSlice(u16).?[(kh * kl + ki) * 128 + d]));
                    acc_w += @exp(scores_full[ki] - m_wide) * vv;
                    if (ki >= k_lo) {
                        acc_f += @exp(scores_full[ki] - m_full) * vv;
                        acc_ns += @exp(scores_full[ki] - m_nosink) * vv;
                        if (ki + 1 < kl) acc_d += @exp(scores_full[ki] - m_drop) * vv;
                    }
                }
                const got: f64 = @floatCast(bf16ToF32(out_f.hostSlice(u16).?[(q_pos * h + hi) * 128 + d]));
                max_err = @max(max_err, @abs(got - acc_f / l_full));
                drop_last_err = @max(drop_last_err, @abs(got - acc_d / l_drop));
                no_sink_err = @max(no_sink_err, @abs(got - acc_ns / l_nosink));
                wider_win_err = @max(wider_win_err, @abs(got - acc_w / l_wide));
            }
        }
        try std.testing.expect(max_err < 0.025);
        try std.testing.expect(drop_last_err > 0.3);
        try std.testing.expect(no_sink_err > 0.3);
        try std.testing.expect(wider_win_err > 0.3);
        std.debug.print(
            "[pkg-a] 1. f64 sharp oracle PASS (max_err={d:.5}, drop_last={d:.3}, no_sink={d:.3}, wider_win={d:.3})\n",
            .{ max_err, drop_last_err, no_sink_err, wider_win_err },
        );
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 2. NAX 256-Q8 Prefill Attention (`bf16` + `f16` + mutant)
// ══════════════════════════════════════════════════════════════════════════════

test "gpu-pkg-a-attn-parity: 2. nax_attention 256q8 (bf16 + f16 + HKV>1 + strided V + B=2 + mutant)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const v1_hdr = try std.fmt.allocPrint(alloc, "{s}\n{s}\n", .{ v1_nax_tiles, v1_nax_attn });
    defer alloc.free(v1_hdr);

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const cases = [_]struct { b: u32, h: u32, hk: u32, ql: u32, kl: u32, kv_cap: u32, transposed_v: bool, dt: qs.DType }{
        .{ .b = 1, .h = 6, .hk = 1, .ql = 128, .kl = 512, .kv_cap = 512, .transposed_v = false, .dt = .bfloat16 },
        .{ .b = 1, .h = 6, .hk = 1, .ql = 100, .kl = 300, .kv_cap = 352, .transposed_v = false, .dt = .bfloat16 },
        .{ .b = 1, .h = 6, .hk = 1, .ql = 64, .kl = 64, .kv_cap = 64, .transposed_v = false, .dt = .bfloat16 },
        .{ .b = 2, .h = 24, .hk = 4, .ql = 100, .kl = 260, .kv_cap = 320, .transposed_v = true, .dt = .bfloat16 },
        .{ .b = 1, .h = 6, .hk = 1, .ql = 100, .kl = 300, .kv_cap = 352, .transposed_v = false, .dt = .float16 },
        .{ .b = 2, .h = 24, .hk = 4, .ql = 100, .kl = 260, .kv_cap = 320, .transposed_v = true, .dt = .float16 },
    };

    for (cases, 0..) |cs, ci| {
        try arena.reset();
        const nq = (cs.ql + 63) / 64;
        const nk = (cs.kl + 31) / 32;
        const cap = @max(cs.kv_cap, cs.kl);
        const scale: f32 = 1.0 / 16.0;

        const q_dummy = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.h), @intCast(cs.ql), 256 }, cs.dt);
        const k_dummy = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.hk), @intCast(cs.kl), 256 }, cs.dt);
        const v = if (cs.transposed_v) blk: {
            const raw = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cap), @intCast(cs.hk), 256 }, cs.dt);
            fillFloat16OrBf16(raw, 2000 + ci * 11, 0.5);
            break :blk makeStridedView4(
                raw,
                .{ @intCast(cs.b), @intCast(cs.hk), @intCast(cs.kl), 256 },
                .{ @intCast(@as(usize, cap) * cs.hk * 256), 256, @intCast(@as(usize, cs.hk) * 256), 1 },
            );
        } else if (cap > cs.kl) blk: {
            const raw = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.hk), @intCast(cap), 256 }, cs.dt);
            fillFloat16OrBf16(raw, 2000 + ci * 11, 0.5);
            break :blk makeStridedView4(
                raw,
                .{ @intCast(cs.b), @intCast(cs.hk), @intCast(cs.kl), 256 },
                .{ @intCast(@as(usize, cs.hk) * cap * 256), @intCast(@as(usize, cap) * 256), 256, 1 },
            );
        } else blk: {
            const raw = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.hk), @intCast(cs.kl), 256 }, cs.dt);
            fillFloat16OrBf16(raw, 2000 + ci * 11, 0.5);
            break :blk raw;
        };
        const qi = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.h), @intCast(cs.ql), 256 }, .int8);
        const ki = try arena.allocTensor(&.{ @intCast(cs.b), @intCast(cs.hk), @intCast(cs.kl), 256 }, .int8);
        const qs_t = try arena.allocTensor(&.{@intCast(cs.b * cs.h * nq)}, .float32);
        const ks_t = try arena.allocTensor(&.{@intCast(cs.b * cs.hk * nk)}, .float32);
        const sk = try arena.allocTensor(&.{1}, cs.dt);
        const st_in = try arena.allocTensor(&.{1}, .float32);
        const st_out = try arena.allocTensor(&.{1}, .float32);
        const params_t = try arena.allocTensor(&.{16}, .int32);
        const out_v1_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(cs.b), @intCast(cs.ql), @intCast(cs.h), 256 }, cs.dt, false);
        const out_v2_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(cs.b), @intCast(cs.ql), @intCast(cs.h), 256 }, cs.dt, true);

        fillI8(qi.hostSlice(i8).?, 2001 + ci * 11);
        fillI8(ki.hostSlice(i8).?, 2002 + ci * 11);
        fillF32Pos(qs_t.hostSlice(f32).?, 2003 + ci * 11, 0.005, 0.02);
        fillF32Pos(ks_t.hostSlice(f32).?, 2004 + ci * 11, 0.005, 0.02);

        const nq_al = cs.ql / 64;
        const nk_al = cs.kl / 32;
        const pvals = [16]i32{
            @intCast(cs.b),          @intCast(cs.h),            256,                      @intCast(cs.ql),
            @intCast(cs.kl),         @intCast(cs.h / cs.hk),    @bitCast(scale),          @intCast(nq),
            @intCast(nk),            @intCast(nq_al),           @intCast(nk_al),          @intCast(cs.ql - nq_al * 64),
            @intCast(cs.kl - nk_al * 32), @as(i32, @intCast(cs.kl)) - @as(i32, @intCast(cs.ql)), 0, @intCast(nk),
        };
        @memcpy(params_t.hostSlice(i32).?, &pvals);

        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = cs.dt } },
            .{ .name = "WM", .value = .{ .int = 4 } },
            .{ .name = "ALIGN_Q", .value = .{ .bool_ = (cs.ql % 64) == 0 } },
            .{ .name = "ALIGN_K", .value = .{ .bool_ = (cs.kl % 32) == 0 } },
        };
        const ins_v1 = [_]qs.Tensor{ q_dummy, k_dummy, v, sk, st_in, params_t, qi, ki, qs_t, ks_t };
        const outs_v1 = [_]qs.Tensor{ out_v1_g.view, st_out };
        var v1c = try compileV1(alloc, &ctx, "msv_nax_attn_256_q8", &.{ "q", "k", "v", "sinks", "state", "params", "qi", "ki", "qs", "ks" }, &.{ "out", "state_out" }, v1_nax_256q8_entry, v1_hdr, &ins_v1, &outs_v1, &targs);
        defer v1c.deinit(alloc);
        try execV1(&ctx, &v1c, &ins_v1, &outs_v1, .{ nq * 256, cs.h, cs.b }, .{ 256, 1, 1 });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax256Q8(ctx.dev, &ctx.pipelines, &enc, .{
            .qi = qi, .ki = ki, .qs_buf = qs_t, .ks = ks_t, .v = v, .sinks = sk, .state_in = st_in, .out = out_v2_g.view, .state_out = st_out,
        }, .{
            .B = cs.b, .H = cs.h, .HKV = cs.hk, .qL = cs.ql, .kL = cs.kl, .scale = scale,
            .v_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
            .o_strides = .{ @intCast(@as(usize, cs.ql) * cs.h * 256), 256, @intCast(@as(usize, cs.h) * 256) },
        });
        enc.end();
        _ = try cb.commitAndWait();

        try verifyGuardedExact("nax_256q8", out_v1_g, out_v2_g, @as(usize, cs.b) * @as(usize, cs.ql) * cs.h * 256);
    }
    // Compiled GPU mutant: drop last key block in 256q8_wm4_bf16 -> must diverge.
    {
        try arena.reset();
        try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_msl, fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_fn);
        const mut_src = try patchSingleOccurrence(alloc, fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_msl, "for (int kb = kb_lo; kb < kb_hi; ++kb)", "for (int kb = kb_lo; kb + 1 < kb_hi; ++kb)");
        defer alloc.free(mut_src);
        var q8_mut_fc: qs.FnConstants = .{};
        try q8_mut_fc.putBool(0, true);
        try q8_mut_fc.putBool(1, true);
        var mut_pso = try ctx.dev.compileKernelFc(.msl, mut_src, fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_fn, .mlx_safe, &q8_mut_fc);
        defer mut_pso.deinit();
        const qi = try arena.allocTensor(&.{ 1, 6, 64, 256 }, .int8);
        const ki = try arena.allocTensor(&.{ 1, 1, 128, 256 }, .int8);
        const qs_t = try arena.allocTensor(&.{6}, .float32);
        const ks_t = try arena.allocTensor(&.{4}, .float32);
        const v = try arena.allocTensor(&.{ 1, 1, 128, 256 }, .bfloat16);
        const sk = try arena.allocTensor(&.{1}, .bfloat16);
        const st_in = try arena.allocTensor(&.{1}, .float32);
        const st_out = try arena.allocTensor(&.{1}, .float32);
        const y_ok_g = try harness.allocGuardedTensor(&arena, &.{ 1, 64, 6, 256 }, .bfloat16, false);
        const y_mut_g = try harness.allocGuardedTensor(&arena, &.{ 1, 64, 6, 256 }, .bfloat16, true);
        fillI8(qi.hostSlice(i8).?, 2901);
        fillI8(ki.hostSlice(i8).?, 2902);
        fillF32Pos(qs_t.hostSlice(f32).?, 2903, 0.005, 0.02);
        fillF32Pos(ks_t.hostSlice(f32).?, 2904, 0.005, 0.02);
        fillBf16(v.hostSlice(u16).?, 2905, 0.5);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.nax_attention.encodeDenseNax256Q8(ctx.dev, &ctx.pipelines, &enc, .{
                .qi = qi, .ki = ki, .qs_buf = qs_t, .ks = ks_t, .v = v, .sinks = sk, .state_in = st_in, .out = y_ok_g.view, .state_out = st_out,
            }, .{ .B = 1, .H = 6, .HKV = 1, .qL = 64, .kL = 128, .scale = 1.0 / 16.0, .v_strides = .{ 128 * 256, 128 * 256, 256 }, .o_strides = .{ 64 * 6 * 256, 256, 6 * 256 } });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            const p: attn.AttnDenseNax256Q8Params = .{
                .H = 6, .qL = 64, .kL = 128, .gqa_factor = 6, .scale = 1.0 / 16.0, .NQ = 1, .NK = 4, .NQ_aligned = 1, .NK_aligned = 4,
                .qL_rem = 0, .kL_rem = 0, .qL_off = 64, .kb_begin = 0, .kb_end = 4,
                .v_str0_lo = 128 * 256, .v_str0_hi = 0, .v_str1_lo = 128 * 256, .v_str1_hi = 0, .v_str2_lo = 256, .v_str2_hi = 0,
                .o_str0_lo = 64 * 6 * 256, .o_str0_hi = 0, .o_str1_lo = 256, .o_str1_hi = 0, .o_str2_lo = 6 * 256, .o_str2_hi = 0,
            };
            const m_facts: qs.op_contract.Facts(attn.nax_attention.DenseNax256Q8Arg) = .init(.{
                .qi = qi.facts(), .ki = ki.facts(), .qs_buf = qs_t.facts(), .ks = ks_t.facts(),
                .v = v.facts(), .sinks = sk.facts(), .state_in = st_in.facts(), .out = y_mut_g.view.facts(), .state_out = st_out.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.nax_attention.DENSE_256Q8_CONTRACT, .metal, &m_facts, .{
                .B = 1, .H = 6, .HKV = 1, .qL = 64, .kL = 128, .scale = 1.0 / 16.0,
                .v_strides = .{ 128 * 256, 128 * 256, 256 }, .o_strides = .{ 64 * 6 * 256, 256, 6 * 256 },
            });
            const root = attn.graphs.graph_attn_dense_nax_256q8_wm4_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mut_pso, &q8_mut_fc);
            try enc.setTensorReadOnly(qi, comptime attn.common.bufSlot(root, "qi"));
            try enc.setTensorReadOnly(ki, comptime attn.common.bufSlot(root, "ki"));
            try enc.setTensorReadOnly(qs_t, comptime attn.common.bufSlot(root, "qs"));
            try enc.setTensorReadOnly(ks_t, comptime attn.common.bufSlot(root, "ks"));
            try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensorReadOnly(sk, comptime attn.common.bufSlot(root, "sinks"));
            try enc.setTensorReadOnly(st_in, comptime attn.common.bufSlot(root, "state_in"));
            try enc.setTensor(y_mut_g.view, comptime attn.common.bufSlot(root, "out"));
            try enc.setTensor(st_out, comptime attn.common.bufSlot(root, "state_out"));
            try enc.setValue(attn.AttnDenseNax256Q8Params, &p, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 1, 6, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const killed = try harness.assertGuardedEqualAndUntouched(y_ok_g, y_mut_g, "nax_256q8_mut");
        try std.testing.expect(killed > 100);
        std.debug.print("[pkg-a] 2. nax_attention 256q8: ALL {d} 0-ULP cases PASS (bf16+f16+HKV>1+stridedV+B=2), mutant killed ({d} diffs)\n", .{ cases.len, killed });
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 3. Lane BF16 Attention (`partial` + `tail` + `merge`, chains + trees + mutants)
// ══════════════════════════════════════════════════════════════════════════════

fn runLaneCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    h: u32,
    hkv: u32,
    w: u32,
    total_keys: u32,
    k_cap: u32,
    v_cap: u32,
    transposed_kv: bool,
    max_depth: u32,
    depths_slice: []const i32,
    paths_slice: []const i32,
    seed: u64,
) !void {
    try arena.reset();
    const plan = try attn.lane_attn.LanePlan.init(h, hkv, w, total_keys, max_depth);
    const scale: f32 = 1.0 / 16.0;
    const k_cap_use = @max(k_cap, total_keys);
    const v_cap_use = @max(v_cap, total_keys);

    const q = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(w), 256 }, .bfloat16);
    fillBf16(q.hostSlice(u16).?, seed, 0.8);

    const k_view = if (transposed_kv) blk: {
        const raw = try arena.allocTensor(&.{ 1, @intCast(k_cap_use), @intCast(hkv), 256 }, .bfloat16);
        fillBf16(raw.hostSlice(u16).?, seed + 1, 0.8);
        break :blk makeStridedView4(
            raw,
            .{ 1, @intCast(hkv), @intCast(total_keys), 256 },
            .{ @intCast(@as(usize, k_cap_use) * hkv * 256), 256, @intCast(@as(usize, hkv) * 256), 1 },
        );
    } else blk: {
        const raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_cap_use), 256 }, .bfloat16);
        fillBf16(raw.hostSlice(u16).?, seed + 1, 0.8);
        break :blk makeStridedView4(
            raw,
            .{ 1, @intCast(hkv), @intCast(total_keys), 256 },
            .{ @intCast(@as(usize, hkv) * k_cap_use * 256), @intCast(@as(usize, k_cap_use) * 256), 256, 1 },
        );
    };
    const v_view = if (transposed_kv) blk: {
        const raw = try arena.allocTensor(&.{ 1, @intCast(v_cap_use), @intCast(hkv), 256 }, .bfloat16);
        fillBf16(raw.hostSlice(u16).?, seed + 2, 0.8);
        break :blk makeStridedView4(
            raw,
            .{ 1, @intCast(hkv), @intCast(total_keys), 256 },
            .{ @intCast(@as(usize, v_cap_use) * hkv * 256), 256, @intCast(@as(usize, hkv) * 256), 1 },
        );
    } else blk: {
        const raw = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(v_cap_use), 256 }, .bfloat16);
        fillBf16(raw.hostSlice(u16).?, seed + 2, 0.8);
        break :blk makeStridedView4(
            raw,
            .{ 1, @intCast(hkv), @intCast(total_keys), 256 },
            .{ @intCast(@as(usize, hkv) * v_cap_use * 256), @intCast(@as(usize, v_cap_use) * 256), 256, 1 },
        );
    };

    const paths_t = try arena.allocTensor(&.{@intCast(w * plan.maxd)}, .int32);
    const depths_t = try arena.allocTensor(&.{@intCast(w)}, .int32);
    @memcpy(paths_t.hostSlice(i32).?, paths_slice);
    @memcpy(depths_t.hostSlice(i32).?, depths_slice);

    const scale_t = try arena.allocTensor(&.{1}, .float32);
    scale_t.hostSlice(f32).?[0] = scale;
    const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
    @memset(dummy_f32.hostSlice(f32).?, 0.0);

    const pa_rows: usize = @as(usize, hkv) * @as(usize, @max(plan.ca, 1)) * @as(usize, plan.rp);
    const pb_rows: usize = @as(usize, hkv) * @as(usize, plan.ncb) * @as(usize, w) * 16;

    const poa_v1 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32) else dummy_f32;
    const pma_v1 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows)}, .float32) else dummy_f32;
    const pla_v1 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows)}, .float32) else dummy_f32;
    const pob_v1 = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
    const pmb_v1 = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
    const plb_v1 = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);

    const poa_v2 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32) else dummy_f32;
    const pma_v2 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows)}, .float32) else dummy_f32;
    const pla_v2 = if (plan.ca > 0) try arena.allocTensor(&.{@intCast(pa_rows)}, .float32) else dummy_f32;
    const pob_v2 = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
    const pmb_v2 = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
    const plb_v2 = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);

    const out_v1_g = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(h), @intCast(w), 256 }, .bfloat16, false);
    const out_v2_g = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(h), @intCast(w), 256 }, .bfloat16, true);

    // Run V1 pipeline (partial -> tail -> merge)
    if (plan.ca > 0) {
        const da = try arena.allocTensor(&.{4}, .int32);
        @memcpy(da.hostSlice(i32).?, &[_]i32{ @intCast(plan.pt), @intCast(plan.ca), @intCast(w), @intCast(plan.sga) });
        const ins = [_]qs.Tensor{ q, k_view, v_view, scale_t, da };
        const outs = [_]qs.Tensor{ poa_v1, pma_v1, pla_v1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "G", .value = .{ .int = @intCast(plan.gqa) } },
            .{ .name = "D", .value = .{ .int = 256 } },
            .{ .name = "CK", .value = .{ .int = 512 } },
            .{ .name = "TK", .value = .{ .int = 64 } },
            .{ .name = "SG", .value = .{ .int = @intCast(plan.sg) } },
        };
        var c_p = try compileV1(alloc, ctx, "msv_lane_attn_partial", &.{ "Qp", "K", "V", "scale", "dims" }, &.{ "PO", "PM", "PL" }, v1_lane_partial, v1_mpp, &ins, &outs, &targs);
        defer c_p.deinit(alloc);
        try execV1(ctx, &c_p, &ins, &outs, .{ hkv * 32 * plan.sg, plan.ca, (plan.sga + plan.sg - 1) / plan.sg }, .{ 32 * plan.sg, 1, 1 });
    }
    const db = try arena.allocTensor(&.{6}, .int32);
    @memcpy(db.hostSlice(i32).?, &[_]i32{ @intCast(plan.p), @intCast(plan.pt), @intCast(w), @intCast(plan.ncb), @intCast(@max(plan.ca, 1)), @intCast(plan.rp) });
    {
        const ins = [_]qs.Tensor{ q, k_view, v_view, scale_t, db, paths_t, depths_t, poa_v1, pma_v1, pla_v1 };
        const outs = [_]qs.Tensor{ pob_v1, pmb_v1, plb_v1 };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "G", .value = .{ .int = @intCast(plan.gqa) } },
            .{ .name = "D", .value = .{ .int = 256 } },
            .{ .name = "CK", .value = .{ .int = 512 } },
            .{ .name = "TK", .value = .{ .int = 64 } },
            .{ .name = "MAXD", .value = .{ .int = @intCast(plan.maxd) } },
            .{ .name = "TSG", .value = .{ .int = 4 } },
        };
        var c_t = try compileV1(alloc, ctx, "msv_lane_attn_tail", &.{ "QB", "K", "V", "scale", "dims", "paths", "depths", "POA", "PMA", "PLA" }, &.{ "PO", "PM", "PL" }, v1_lane_tail, v1_mpp, &ins, &outs, &targs);
        defer c_t.deinit(alloc);
        try execV1(ctx, &c_t, &ins, &outs, .{ hkv * 128, plan.ncb, w }, .{ 128, 1, 1 });
    }
    {
        const ins = [_]qs.Tensor{ poa_v1, pma_v1, pla_v1, pob_v1, pmb_v1, plb_v1, db };
        const outs = [_]qs.Tensor{out_v1_g.view};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "G", .value = .{ .int = @intCast(plan.gqa) } },
            .{ .name = "D", .value = .{ .int = 256 } },
            .{ .name = "CK", .value = .{ .int = 512 } },
            .{ .name = "TK", .value = .{ .int = 64 } },
        };
        var c_m = try compileV1(alloc, ctx, "msv_lane_attn_merge", &.{ "POA", "PMA", "PLA", "POB", "PMB", "PLB", "dims" }, &.{"OUT"}, v1_lane_merge, v1_mpp, &ins, &outs, &targs);
        defer c_m.deinit(alloc);
        try execV1(ctx, &c_m, &ins, &outs, .{ hkv * 32, w * plan.gqa, 1 }, .{ 32, 1, 1 });
    }

    // Run V2 pipeline in one CommandBuffer with buffer barriers
    const k_sh = k_view.strides[1];
    const k_ss = k_view.strides[2];
    const v_sh = v_view.strides[1];
    const v_ss = v_view.strides[2];
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        if (plan.ca > 0) {
            _ = try attn.lane_attn.encodeLanePartial(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q, .k = k_view, .v = v_view, .po = poa_v2, .pm = pma_v2, .pl = pla_v2,
            }, .{ .plan = plan, .scale = scale, .k_sh = k_sh, .k_ss = k_ss, .v_sh = v_sh, .v_ss = v_ss });
            enc.memoryBarrierBuffers();
        }
        _ = try attn.lane_attn.encodeLaneTail(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k_view, .v = v_view, .paths = paths_t, .depths = depths_t,
            .poa = poa_v2, .pma = pma_v2, .pla = pla_v2, .po = pob_v2, .pm = pmb_v2, .pl = plb_v2,
        }, .{ .plan = plan, .scale = scale, .k_sh = k_sh, .k_ss = k_ss, .v_sh = v_sh, .v_ss = v_ss });
        enc.memoryBarrierBuffers();
        _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .poa = poa_v2, .pma = pma_v2, .pla = pla_v2, .pob = pob_v2, .pmb = pmb_v2, .plb = plb_v2, .out = out_v2_g.view,
        }, plan);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try verifyGuardedExact("lane_attn", out_v1_g, out_v2_g, @as(usize, h) * w * 256);
}

test "gpu-pkg-a-attn-parity: 3. lane_attn partial+tail+merge (W=1 + chains + trees + transposed KV + isolated mutants)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Serial decode W=1 (tail-only L=24, split partial+tail+merge L=1100, and transposed [1,cap,HKV,D] KV)
    const w1_depths = [_]i32{0};
    const w1_paths = [_]i32{0};
    try runLaneCase(alloc, &ctx, &arena, 24, 4, 1, 24, 64, 64, false, 0, &w1_depths, &w1_paths, 2901);
    try runLaneCase(alloc, &ctx, &arena, 24, 4, 1, 1100, 1536, 1536, false, 0, &w1_depths, &w1_paths, 2902);
    try runLaneCase(alloc, &ctx, &arena, 24, 4, 1, 600, 768, 768, true, 0, &w1_depths, &w1_paths, 2903);

    // Chains: W=16 at L in {24, 40, 300, 330, 600, 1100} with strided CAP=1536 (plus transposed KV at L=600
    // and asymmetric K/V head strides k_cap=1280 != v_cap=1536 at L=1100)
    var chain_depths: [16]i32 = undefined;
    var chain_paths: [16 * 16]i32 = undefined;
    for (0..16) |r| {
        chain_depths[r] = @intCast(r);
        for (0..16) |i| chain_paths[r * 16 + i] = @intCast(i);
    }
    for ([_]u32{ 24, 40, 300, 330, 600, 1100 }, 0..) |L, li| {
        try runLaneCase(alloc, &ctx, &arena, 24, 4, 16, L, 1536, 1536, false, 15, &chain_depths, &chain_paths, 3000 + li * 13);
    }
    try runLaneCase(alloc, &ctx, &arena, 24, 4, 16, 600, 768, 768, true, 15, &chain_depths, &chain_paths, 3199);
    try runLaneCase(alloc, &ctx, &arena, 24, 4, 16, 1100, 1280, 1536, false, 15, &chain_depths, &chain_paths, 3205);

    // Tree: W=6, MAXD=4 (0 root, 1&2 children of 0, 3 child of 1, 4 child of 2, 5 child of 3) at P in {10, 150, 1021}
    const parents = [_]i32{ -1, 0, 0, 1, 2, 3 };
    var t_depths: [6]i32 = undefined;
    var t_paths: [6 * 4]i32 = @splat(0);
    for (0..6) |r| {
        t_depths[r] = if (parents[r] < 0) 0 else t_depths[@intCast(parents[r])] + 1;
        var cur: i32 = @intCast(r);
        var d = t_depths[r];
        while (cur >= 0) : (d -= 1) {
            t_paths[r * 4 + @as(usize, @intCast(d))] = cur;
            cur = parents[@intCast(cur)];
        }
    }
    for ([_]u32{ 10, 150, 1021 }, 0..) |P, pi| {
        try runLaneCase(alloc, &ctx, &arena, 24, 4, 6, P + 6, P + 6, P + 6, false, 3, &t_depths, &t_paths, 3500 + pi * 17);
    }

    // Compiled GPU mutants for lane_partial, lane_tail, and lane_merge — strictly isolated output
    // buffers so 3a/3b/3d/3e NEVER overwrite clean pma/pla/pmb/plb consumed by 3c.
    // Asymmetric K/V head capacities (k_cap=1280 < v_cap=1536) ensure k_sh != v_sh while keeping
    // the v_sh = k_sh mutants (3d, 3e) strictly in-bounds of `v`.
    {
        try arena.reset();
        const plan = try attn.lane_attn.LanePlan.init(24, 4, 16, 1100, 15);
        const q = try arena.allocTensor(&.{ 1, 24, 16, 256 }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ 1, 4, 1280, 256 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ 1, 4, 1536, 256 }, .bfloat16);
        const paths_t = try arena.allocTensor(&.{@intCast(16 * plan.maxd)}, .int32);
        const depths_t = try arena.allocTensor(&.{16}, .int32);
        fillBf16(q.hostSlice(u16).?, 3801, 0.8);
        fillBf16(k_raw.hostSlice(u16).?, 3802, 0.8);
        fillBf16(v_raw.hostSlice(u16).?, 3803, 0.8);
        @memcpy(paths_t.hostSlice(i32).?, &chain_paths);
        @memcpy(depths_t.hostSlice(i32).?, &chain_depths);

        const k_sh: i64 = 1280 * 256;
        const v_sh: i64 = 1536 * 256;
        const k = makeStridedView4(k_raw, .{ 1, 4, 1100, 256 }, .{ 4 * 1280 * 256, k_sh, 256, 1 });
        const v = makeStridedView4(v_raw, .{ 1, 4, 1100, 256 }, .{ 4 * 1536 * 256, v_sh, 256, 1 });

        const pa_rows: usize = 4 * @as(usize, plan.ca) * plan.rp;
        const pb_rows: usize = 4 * @as(usize, plan.ncb) * 16 * 16;
        // Clean golden intermediate & output buffers (never written by any mutant)
        const poa_ok = try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32);
        const pma_ok = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pla_ok = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pob_ok = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
        const pmb_ok = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const plb_ok = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const out_ok_g = try harness.allocGuardedTensor(&arena, &.{ 1, 24, 16, 256 }, .bfloat16, false);

        // Dedicated mutant output buffers (all mutants disjoint from clean golden buffers)
        const poa_m = try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32);
        const pma_m = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pla_m = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const poa_vsh_m = try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32);
        const pob_m = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
        const pmb_m = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const plb_m = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const pob_vsh_m = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
        const out_ctrl_g = try harness.allocGuardedTensor(&arena, &.{ 1, 24, 16, 256 }, .bfloat16, true);
        const out_m_g = try harness.allocGuardedTensor(&arena, &.{ 1, 24, 16, 256 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.lane_attn.encodeLanePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .po = poa_ok, .pm = pma_ok, .pl = pla_ok }, .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256 });
            enc.memoryBarrierBuffers();
            _ = try attn.lane_attn.encodeLaneTail(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .paths = paths_t, .depths = depths_t, .poa = poa_ok, .pma = pma_ok, .pla = pla_ok, .po = pob_ok, .pm = pmb_ok, .pl = plb_ok }, .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256 });
            enc.memoryBarrierBuffers();
            _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{ .poa = poa_ok, .pma = pma_ok, .pla = pla_ok, .pob = pob_ok, .pmb = pmb_ok, .plb = plb_ok, .out = out_ok_g.view }, plan);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Mutant 3a: lane_partial drops a key -> writes ONLY to poa_m/pma_m/pla_m
        const mp_src = try patchSingleOccurrence(alloc, fusion_gen.attn_lane_partial_d256_bf16_metal_msl, "const float s0 = (base_key + 0 < n0) ? (S[base_i + 0] * p.qs__op_scale) : -INFINITY;", "const float s0 = (base_key + 16 < n0) ? (S[base_i + 0] * p.qs__op_scale) : -INFINITY;");
        defer alloc.free(mp_src);
        const mp_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_lane_partial_d256_bf16_metal_fn, .msl_source = mp_src, .math_mode = .mlx_safe });
        const pp_base: attn.AttnLanePartialParams = .{
            .gqa = @intCast(plan.gqa), .nq = @intCast(plan.w), .L = @intCast(plan.pt), .nch = @intCast(plan.ca),
            .sga = @intCast(plan.sga), .sg = @intCast(plan.sg), .scale = 1.0 / 16.0,
            .k_sh_lo = attn.common.packI64Lo(k_sh), .k_sh_hi = attn.common.packI64Hi(k_sh), .k_ss_lo = 256, .k_ss_hi = 0,
            .v_sh_lo = attn.common.packI64Lo(v_sh), .v_sh_hi = attn.common.packI64Hi(v_sh), .v_ss_lo = 256, .v_ss_hi = 0,
        };
        {
            const m_facts: qs.op_contract.Facts(attn.lane_attn.LanePartialArg) = .init(.{
                .q = q.facts(), .k = k.facts(), .v = v.facts(), .po = poa_m.facts(), .pm = pma_m.facts(), .pl = pla_m.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.lane_attn.LANE_PARTIAL_CONTRACT, .metal, &m_facts, .{
                .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256,
            });
            const root = attn.graphs.graph_attn_lane_partial_d256_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), mp_pso);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(k, comptime attn.common.bufSlot(root, "k"));
            try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensor(poa_m, comptime attn.common.bufSlot(root, "po"));
            try enc.setTensor(pma_m, comptime attn.common.bufSlot(root, "pm"));
            try enc.setTensor(pla_m, comptime attn.common.bufSlot(root, "pl"));
            try enc.setValue(attn.AttnLanePartialParams, &pp_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 4, plan.ca, attn.common.ceilDivPos(plan.sga, plan.sg) }, .{ 32 * plan.sg, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var kp: usize = 0;
        for (poa_ok.hostSlice(u32).?, poa_m.hostSlice(u32).?) |a, b| if (a != b) { kp += 1; };
        try std.testing.expect(kp > 100);

        // Mutant 3d: lane_partial conflates `v_sh = k_sh` on asymmetric K/V head strides (k_cap=1280 != v_cap=1536)
        const mp_vsh_src = try patchSingleOccurrence(
            alloc,
            fusion_gen.attn_lane_partial_d256_bf16_metal_msl,
            "const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);\n        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);\n\n        const short qid = short(lane >> 2);",
            "const int64_t v_sh = k_sh;\n        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);\n\n        const short qid = short(lane >> 2);",
        );
        defer alloc.free(mp_vsh_src);
        const mp_vsh_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_lane_partial_d256_bf16_metal_fn, .msl_source = mp_vsh_src, .math_mode = .mlx_safe });
        {
            const m_facts: qs.op_contract.Facts(attn.lane_attn.LanePartialArg) = .init(.{
                .q = q.facts(), .k = k.facts(), .v = v.facts(), .po = poa_vsh_m.facts(), .pm = pma_m.facts(), .pl = pla_m.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.lane_attn.LANE_PARTIAL_CONTRACT, .metal, &m_facts, .{
                .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256,
            });
            const root = attn.graphs.graph_attn_lane_partial_d256_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), mp_vsh_pso);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(k, comptime attn.common.bufSlot(root, "k"));
            try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensor(poa_vsh_m, comptime attn.common.bufSlot(root, "po"));
            try enc.setTensor(pma_m, comptime attn.common.bufSlot(root, "pm"));
            try enc.setTensor(pla_m, comptime attn.common.bufSlot(root, "pl"));
            try enc.setValue(attn.AttnLanePartialParams, &pp_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 4, plan.ca, attn.common.ceilDivPos(plan.sga, plan.sg) }, .{ 32 * plan.sg, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var kp_vsh: usize = 0;
        for (poa_ok.hostSlice(u32).?, poa_vsh_m.hostSlice(u32).?) |a, b| if (a != b) { kp_vsh += 1; };
        try std.testing.expect(kp_vsh > 100);

        // Mutant 3b: lane_tail drops last key -> reads CLEAN poa_ok/pma_ok/pla_ok, writes ONLY to pob_m/pmb_m/plb_m
        try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_lane_tail_d256_bf16_metal_msl, fusion_gen.attn_lane_tail_d256_bf16_metal_fn);
        var lt_fc: qs.FnConstants = .{};
        try lt_fc.putInt32(0, @intCast(plan.gqa));
        try lt_fc.putInt32(1, @intCast(plan.maxd));
        const mt_src = try patchSingleOccurrence(alloc, fusion_gen.attn_lane_tail_d256_bf16_metal_msl, "(base_key + 0 < lim) ? (v.x * p.qs__op_scale) : -INFINITY,", "(base_key + 1 < lim) ? (v.x * p.qs__op_scale) : -INFINITY,");
        defer alloc.free(mt_src);
        var mt_pso = try ctx.dev.compileKernelFc(.msl, mt_src, fusion_gen.attn_lane_tail_d256_bf16_metal_fn, .mlx_safe, &lt_fc);
        defer mt_pso.deinit();
        const pt_base: attn.AttnLaneTailParams = .{
            .P = @intCast(plan.p), .PT = @intCast(plan.pt), .W = @intCast(plan.w),
            .ncb = @intCast(plan.ncb), .ca = @intCast(@max(plan.ca, 1)), .rpa = @intCast(plan.rp), .scale = 1.0 / 16.0,
            .k_sh_lo = attn.common.packI64Lo(k_sh), .k_sh_hi = attn.common.packI64Hi(k_sh), .k_ss_lo = 256, .k_ss_hi = 0,
            .v_sh_lo = attn.common.packI64Lo(v_sh), .v_sh_hi = attn.common.packI64Hi(v_sh), .v_ss_lo = 256, .v_ss_hi = 0,
        };
        {
            const m_facts: qs.op_contract.Facts(attn.lane_attn.LaneTailArg) = .init(.{
                .q = q.facts(), .k = k.facts(), .v = v.facts(), .paths = paths_t.facts(), .depths = depths_t.facts(),
                .poa = poa_ok.facts(), .pma = pma_ok.facts(), .pla = pla_ok.facts(),
                .po = pob_m.facts(), .pm = pmb_m.facts(), .pl = plb_m.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.lane_attn.LANE_TAIL_CONTRACT, .metal, &m_facts, .{
                .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256,
            });
            const root = attn.graphs.graph_attn_lane_tail_d256_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mt_pso, &lt_fc);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(k, comptime attn.common.bufSlot(root, "k"));
            try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensorReadOnly(paths_t, comptime attn.common.bufSlot(root, "paths"));
            try enc.setTensorReadOnly(depths_t, comptime attn.common.bufSlot(root, "depths"));
            try enc.setTensorReadOnly(poa_ok, comptime attn.common.bufSlot(root, "poa"));
            try enc.setTensorReadOnly(pma_ok, comptime attn.common.bufSlot(root, "pma"));
            try enc.setTensorReadOnly(pla_ok, comptime attn.common.bufSlot(root, "pla"));
            try enc.setTensor(pob_m, comptime attn.common.bufSlot(root, "po"));
            try enc.setTensor(pmb_m, comptime attn.common.bufSlot(root, "pm"));
            try enc.setTensor(plb_m, comptime attn.common.bufSlot(root, "pl"));
            try enc.setValue(attn.AttnLaneTailParams, &pt_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 4, plan.ncb, plan.w }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var kt_mut: usize = 0;
        for (pob_ok.hostSlice(u32).?, pob_m.hostSlice(u32).?) |a, b| if (a != b) { kt_mut += 1; };
        try std.testing.expect(kt_mut > 100);

        // Mutant 3e: lane_tail conflates `v_sh = k_sh` on asymmetric K/V head strides (k_cap=1280 != v_cap=1536)
        const mt_vsh_src = try patchSingleOccurrence(
            alloc,
            fusion_gen.attn_lane_tail_d256_bf16_metal_msl,
            "const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);\n        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);\n\n        const device bfloat* kbase",
            "const int64_t v_sh = k_sh;\n        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);\n\n        const device bfloat* kbase",
        );
        defer alloc.free(mt_vsh_src);
        var mt_vsh_pso = try ctx.dev.compileKernelFc(.msl, mt_vsh_src, fusion_gen.attn_lane_tail_d256_bf16_metal_fn, .mlx_safe, &lt_fc);
        defer mt_vsh_pso.deinit();
        {
            const m_facts: qs.op_contract.Facts(attn.lane_attn.LaneTailArg) = .init(.{
                .q = q.facts(), .k = k.facts(), .v = v.facts(), .paths = paths_t.facts(), .depths = depths_t.facts(),
                .poa = poa_ok.facts(), .pma = pma_ok.facts(), .pla = pla_ok.facts(),
                .po = pob_vsh_m.facts(), .pm = pmb_m.facts(), .pl = plb_m.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.lane_attn.LANE_TAIL_CONTRACT, .metal, &m_facts, .{
                .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = 256, .v_sh = v_sh, .v_ss = 256,
            });
            const root = attn.graphs.graph_attn_lane_tail_d256_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mt_vsh_pso, &lt_fc);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(k, comptime attn.common.bufSlot(root, "k"));
            try enc.setTensorReadOnly(v, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensorReadOnly(paths_t, comptime attn.common.bufSlot(root, "paths"));
            try enc.setTensorReadOnly(depths_t, comptime attn.common.bufSlot(root, "depths"));
            try enc.setTensorReadOnly(poa_ok, comptime attn.common.bufSlot(root, "poa"));
            try enc.setTensorReadOnly(pma_ok, comptime attn.common.bufSlot(root, "pma"));
            try enc.setTensorReadOnly(pla_ok, comptime attn.common.bufSlot(root, "pla"));
            try enc.setTensor(pob_vsh_m, comptime attn.common.bufSlot(root, "po"));
            try enc.setTensor(pmb_m, comptime attn.common.bufSlot(root, "pm"));
            try enc.setTensor(plb_m, comptime attn.common.bufSlot(root, "pl"));
            try enc.setValue(attn.AttnLaneTailParams, &pt_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 4, plan.ncb, plan.w }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        var kt_vsh: usize = 0;
        for (pob_ok.hostSlice(u32).?, pob_vsh_m.hostSlice(u32).?) |a, b| if (a != b) { kt_vsh += 1; };
        try std.testing.expect(kt_vsh > 100);

        // Positive control before Mutant 3c: unmutated lane_merge on clean intermediates MUST match out_ok_g (0 diffs)
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .poa = poa_ok, .pma = pma_ok, .pla = pla_ok, .pob = pob_ok, .pmb = pmb_ok, .plb = plb_ok, .out = out_ctrl_g.view,
            }, plan);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try verifyGuardedExact("lane_merge_clean_ctrl", out_ok_g, out_ctrl_g, 24 * 16 * 256);

        // Mutant 3c: lane_merge skips last tail chunk -> reads CLEAN poa_ok..plb_ok, must diverge from out_ok_g
        try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_lane_merge_d256_bf16_metal_msl, fusion_gen.attn_lane_merge_d256_bf16_metal_fn);
        var lm_fc: qs.FnConstants = .{};
        try lm_fc.putInt32(0, @intCast(plan.gqa));
        const mm_src = try patchSingleOccurrence(alloc, fusion_gen.attn_lane_merge_d256_bf16_metal_msl, "for (uint c = 0; c < ncb; ++c, row_b += step_b)", "for (uint c = 0; c + 1u < ncb; ++c, row_b += step_b)");
        defer alloc.free(mm_src);
        var mm_pso = try ctx.dev.compileKernelFc(.msl, mm_src, fusion_gen.attn_lane_merge_d256_bf16_metal_fn, .mlx_safe, &lm_fc);
        defer mm_pso.deinit();
        {
            const m_facts: qs.op_contract.Facts(attn.lane_attn.LaneMergeArg) = .init(.{
                .poa = poa_ok.facts(), .pma = pma_ok.facts(), .pla = pla_ok.facts(),
                .pob = pob_ok.facts(), .pmb = pmb_ok.facts(), .plb = plb_ok.facts(),
                .out = out_m_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.lane_attn.LANE_MERGE_CONTRACT, .metal, &m_facts, plan);
            const root = attn.graphs.graph_attn_lane_merge_d256_bf16.single;
            const pm: attn.AttnLaneMergeParams = .{
                .w = @intCast(plan.w), .pt = @intCast(plan.pt),
                .ca = @intCast(@max(plan.ca, 1)), .rpa = @intCast(plan.rp), .ncb = @intCast(plan.ncb),
            };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mm_pso, &lm_fc);
            try enc.setTensorReadOnly(poa_ok, comptime attn.common.bufSlot(root, "poa"));
            try enc.setTensorReadOnly(pma_ok, comptime attn.common.bufSlot(root, "pma"));
            try enc.setTensorReadOnly(pla_ok, comptime attn.common.bufSlot(root, "pla"));
            try enc.setTensorReadOnly(pob_ok, comptime attn.common.bufSlot(root, "pob"));
            try enc.setTensorReadOnly(pmb_ok, comptime attn.common.bufSlot(root, "pmb"));
            try enc.setTensorReadOnly(plb_ok, comptime attn.common.bufSlot(root, "plb"));
            try enc.setTensor(out_m_g.view, comptime attn.common.bufSlot(root, "out"));
            try enc.setValue(attn.AttnLaneMergeParams, &pm, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 4, plan.w * plan.gqa, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const km = try harness.assertGuardedEqualAndUntouched(out_ok_g, out_m_g, "lane_merge_mut");
        try std.testing.expect(km > 100);
        std.debug.print("[pkg-a] 3. lane_attn partial+tail+merge: ALL 14 W=1/chain/tree/transposed/asymKV 0-ULP cases PASS, 5 isolated mutants killed (p={d}, p_vsh={d}, t={d}, t_vsh={d}, m={d})\n", .{ kp, kp_vsh, kt_mut, kt_vsh, km });
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 4. Packed-KV Affine MPP Attention (`qkv_mpp`, all 4 v1 shapes + all MPAD/GS + bf16/f16 + mutant)
// ══════════════════════════════════════════════════════════════════════════════

fn runQkvMppCase(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    h_kv: u32,
    gqa: u32,
    t_q: u32,
    t_k: u32,
    k_cap: u32,
    v_cap: u32,
    bits: u8,
    gs: u32,
    dt: qs.DType,
    seed: u64,
) !void {
    try arena.reset();
    const mpad = attn.qkv_mpp.paddedRows(gqa, t_q);
    const nsplit = attn.qkv_mpp.splits(t_k);
    const k_cap_use = @max(k_cap, t_k);
    const v_cap_use = @max(v_cap, t_k);
    const vpw: u32 = 32 / @as(u32, bits);
    const qwords: u32 = 256 / vpw;
    const ng: u32 = 256 / gs;
    const scale: f32 = 1.0 / 16.0;

    const q = try arena.allocTensor(&.{ @intCast(h_kv), @intCast(mpad), 256 }, dt);
    const kq_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(k_cap_use), @intCast(qwords) }, .uint32);
    const ksc_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(k_cap_use), @intCast(ng) }, dt);
    const kbi_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(k_cap_use), @intCast(ng) }, dt);
    const vq_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(v_cap_use), @intCast(qwords) }, .uint32);
    const vsc_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(v_cap_use), @intCast(ng) }, dt);
    const vbi_raw = try arena.allocTensor(&.{ 1, @intCast(h_kv), @intCast(v_cap_use), @intCast(ng) }, dt);
    const scl_t = try arena.allocTensor(&.{1}, .float32);
    const tk_t = try arena.allocTensor(&.{1}, .int32);
    scl_t.hostSlice(f32).?[0] = scale;
    tk_t.hostSlice(i32).?[0] = @intCast(t_k);

    fillFloat16OrBf16(q, seed, 0.5);
    fillU32(kq_raw.hostSlice(u32).?, seed + 1);
    fillFloat16OrBf16(ksc_raw, seed + 2, 0.05);
    fillFloat16OrBf16(kbi_raw, seed + 3, 0.05);
    fillU32(vq_raw.hostSlice(u32).?, seed + 4);
    fillFloat16OrBf16(vsc_raw, seed + 5, 0.05);
    fillFloat16OrBf16(vbi_raw, seed + 6, 0.05);

    const kq = makeStridedView4(kq_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(qwords) }, .{ @intCast(@as(usize, h_kv) * k_cap_use * qwords), @intCast(@as(usize, k_cap_use) * qwords), @intCast(qwords), 1 });
    const ksc = makeStridedView4(ksc_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(ng) }, .{ @intCast(@as(usize, h_kv) * k_cap_use * ng), @intCast(@as(usize, k_cap_use) * ng), @intCast(ng), 1 });
    const kbi = makeStridedView4(kbi_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(ng) }, .{ @intCast(@as(usize, h_kv) * k_cap_use * ng), @intCast(@as(usize, k_cap_use) * ng), @intCast(ng), 1 });
    const vq = makeStridedView4(vq_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(qwords) }, .{ @intCast(@as(usize, h_kv) * v_cap_use * qwords), @intCast(@as(usize, v_cap_use) * qwords), @intCast(qwords), 1 });
    const vsc = makeStridedView4(vsc_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(ng) }, .{ @intCast(@as(usize, h_kv) * v_cap_use * ng), @intCast(@as(usize, v_cap_use) * ng), @intCast(ng), 1 });
    const vbi = makeStridedView4(vbi_raw, .{ 1, @intCast(h_kv), @intCast(t_k), @intCast(ng) }, .{ @intCast(@as(usize, h_kv) * v_cap_use * ng), @intCast(@as(usize, v_cap_use) * ng), @intCast(ng), 1 });

    const ml_elems: usize = @as(usize, h_kv) * nsplit * mpad;
    const m_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad) }, .float32, false);
    const l_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad) }, .float32, false);
    const o_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad), 256 }, .float32, false);
    const m_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad) }, .float32, true);
    const l_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad) }, .float32, true);
    const o_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(h_kv), @intCast(nsplit), @intCast(mpad), 256 }, .float32, true);

    const ins_v1 = [_]qs.Tensor{ q, kq, ksc, kbi, vq, vsc, vbi, scl_t, tk_t };
    const outs_v1 = [_]qs.Tensor{ m_v1.view, l_v1.view, o_v1.view };
    const targs = [_]qmlx.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = dt } },
        .{ .name = "BITS", .value = .{ .int = @intCast(bits) } },
        .{ .name = "GS", .value = .{ .int = @intCast(gs) } },
        .{ .name = "DK", .value = .{ .int = 256 } },
        .{ .name = "GQA", .value = .{ .int = @intCast(gqa) } },
        .{ .name = "TQ", .value = .{ .int = @intCast(t_q) } },
        .{ .name = "MPAD", .value = .{ .int = @intCast(mpad) } },
    };
    var v1c = try compileV1(alloc, ctx, "msv_qkv_mpp", &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "tk" }, &.{ "m_out", "l_out", "o_out" }, v1_qkv_mpp, v1_qsa_score_hdr, &ins_v1, &outs_v1, &targs);
    defer v1c.deinit(alloc);
    try execV1(ctx, &v1c, &ins_v1, &outs_v1, .{ 256, h_kv, nsplit }, .{ 256, 1, 1 });

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try attn.qkv_mpp.encodeQkvMpp(ctx.dev, &ctx.pipelines, &enc, .{
        .q = q, .kq = kq, .ksc = ksc, .kbi = kbi, .vq = vq, .vsc = vsc, .vbi = vbi,
        .m_out = m_v2.view, .l_out = l_v2.view, .o_out = o_v2.view,
    }, .{
        .h_kv = h_kv, .gqa = gqa, .t_q = t_q, .t_k = t_k, .bits = bits, .gs = gs, .nsplit = nsplit, .scale = scale,
        .kq_sh = kq.strides[1], .kq_ss = kq.strides[2],
        .ks_sh = ksc.strides[1], .ks_ss = ksc.strides[2],
        .vq_sh = vq.strides[1], .vq_ss = vq.strides[2],
        .vs_sh = vsc.strides[1], .vs_ss = vsc.strides[2],
    });
    enc.end();
    _ = try cb.commitAndWait();

    try verifyGuardedExact("qkv_mpp.m", m_v1, m_v2, ml_elems);
    try verifyGuardedExact("qkv_mpp.l", l_v1, l_v2, ml_elems);
    try verifyGuardedExact("qkv_mpp.o", o_v1, o_v2, ml_elems * 256);
}

test "gpu-pkg-a-attn-parity: 4. qkv_mpp packed affine KV (all 28/28 graphs + strided cache + one-page-fewer + mutant)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Cover ALL 28/28 qkv_mpp graphs: BITS in {4, 8} x MPAD in {8, 16, 24, 32, 40, 48, 56} x {bf16, f16},
    // exercising all 4 v1 shapes, all 4 GS in {32, 64, 128, 256} for both BITS=4 and BITS=8, and padded KV caches.
    const mpad_geoms = [_]struct { h_kv: u32, gqa: u32, t_q: u32, t_k: u32, kv_cap: u32, gs: u32 }{
        .{ .h_kv = 4, .gqa = 6, .t_q = 1, .t_k = 700, .kv_cap = 768, .gs = 64 }, // MPAD=8 (incl. b8_m8 & b4_m8)
        .{ .h_kv = 8, .gqa = 2, .t_q = 8, .t_k = 3000, .kv_cap = 3000, .gs = 32 }, // MPAD=16
        .{ .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700, .kv_cap = 768, .gs = 64 }, // MPAD=24
        .{ .h_kv = 2, .gqa = 4, .t_q = 8, .t_k = 128, .kv_cap = 192, .gs = 256 }, // MPAD=32, GS=256
        .{ .h_kv = 2, .gqa = 5, .t_q = 8, .t_k = 128, .kv_cap = 160, .gs = 128 }, // MPAD=40, GS=128
        .{ .h_kv = 2, .gqa = 6, .t_q = 8, .t_k = 128, .kv_cap = 128, .gs = 32 }, // MPAD=48, GS=32
        .{ .h_kv = 2, .gqa = 7, .t_q = 8, .t_k = 72, .kv_cap = 128, .gs = 128 }, // MPAD=56, GS=128
    };
    var qkv_cases: usize = 0;
    for ([_]u8{ 4, 8 }) |bits| {
        for ([_]qs.DType{ .bfloat16, .float16 }) |dt| {
            for (mpad_geoms, 0..) |g, gi| {
                // Keep exact v1 tk=3000 on (b4, bf16, m16) and shorter tk=160 on other m16 variants to stay fast.
                const tk_use: u32 = if (gi == 1 and !(bits == 4 and dt == .bfloat16)) 160 else g.t_k;
                const cap_use: u32 = if (gi == 1 and !(bits == 4 and dt == .bfloat16)) 224 else g.kv_cap;
                try runQkvMppCase(alloc, &ctx, &arena, g.h_kv, g.gqa, g.t_q, tk_use, cap_use, cap_use, bits, g.gs, dt, 4000 + qkv_cases * 17);
                qkv_cases += 1;
            }
        }
    }
    // Explicit asymmetric K/V head-stride parity case (k_cap=768 != v_cap=896 -> kq_sh != vq_sh)
    try runQkvMppCase(alloc, &ctx, &arena, 4, 6, 4, 700, 768, 896, 8, 64, .bfloat16, 4888);
    qkv_cases += 1;

    // Planted "told one page fewer keys" (t_k - 32) check matching v1 `src/attention/qkv_mpp.zig:324`
    // + Compiled GPU mutants on asymmetric K/V head strides (k_cap=768 < v_cap=896):
    //   (4a) dropping the last page, (4b) conflating `vq_sh = kq_sh` (stays strictly in-bounds of vq_raw).
    {
        try arena.reset();
        try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_msl, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_fn);
        var qkv_mut_fc: qs.FnConstants = .{};
        try qkv_mut_fc.putInt32(0, 64);
        try qkv_mut_fc.putInt32(1, 6);
        try qkv_mut_fc.putInt32(2, 4);
        const mq_src = try patchSingleOccurrence(alloc, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_msl, "for (int page = pb; page < pe; ++page)", "for (int page = pb; page + 1 < pe; ++page)");
        defer alloc.free(mq_src);
        var mq_pso = try ctx.dev.compileKernelFc(.msl, mq_src, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_fn, .mlx_safe, &qkv_mut_fc);
        defer mq_pso.deinit();
        const mq_vsh_src = try patchSingleOccurrence(alloc, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_msl, "const int64_t vq_sh = TileOps::unpack_i64(p.qs__op_vq_sh_lo, p.qs__op_vq_sh_hi);", "const int64_t vq_sh = kq_sh;");
        defer alloc.free(mq_vsh_src);
        var mq_vsh_pso = try ctx.dev.compileKernelFc(.msl, mq_vsh_src, fusion_gen.attn_qkv_mpp_b8_m24_bf16_metal_fn, .mlx_safe, &qkv_mut_fc);
        defer mq_vsh_pso.deinit();
        const q = try arena.allocTensor(&.{ 4, 24, 256 }, .bfloat16);
        const kq_raw = try arena.allocTensor(&.{ 1, 4, 768, 64 }, .uint32);
        const ksc_raw = try arena.allocTensor(&.{ 1, 4, 768, 4 }, .bfloat16);
        const kbi_raw = try arena.allocTensor(&.{ 1, 4, 768, 4 }, .bfloat16);
        const vq_raw = try arena.allocTensor(&.{ 1, 4, 896, 64 }, .uint32);
        const vsc_raw = try arena.allocTensor(&.{ 1, 4, 896, 4 }, .bfloat16);
        const vbi_raw = try arena.allocTensor(&.{ 1, 4, 896, 4 }, .bfloat16);
        fillBf16(q.hostSlice(u16).?, 4901, 0.5);
        fillU32(kq_raw.hostSlice(u32).?, 4902);
        fillBf16(ksc_raw.hostSlice(u16).?, 4903, 0.05);
        fillBf16(kbi_raw.hostSlice(u16).?, 4904, 0.05);
        fillU32(vq_raw.hostSlice(u32).?, 4905);
        fillBf16(vsc_raw.hostSlice(u16).?, 4906, 0.05);
        fillBf16(vbi_raw.hostSlice(u16).?, 4907, 0.05);

        const kq = makeStridedView4(kq_raw, .{ 1, 4, 700, 64 }, .{ 4 * 768 * 64, 768 * 64, 64, 1 });
        const ksc = makeStridedView4(ksc_raw, .{ 1, 4, 700, 4 }, .{ 4 * 768 * 4, 768 * 4, 4, 1 });
        const kbi = makeStridedView4(kbi_raw, .{ 1, 4, 700, 4 }, .{ 4 * 768 * 4, 768 * 4, 4, 1 });
        const vq = makeStridedView4(vq_raw, .{ 1, 4, 700, 64 }, .{ 4 * 896 * 64, 896 * 64, 64, 1 });
        const vsc = makeStridedView4(vsc_raw, .{ 1, 4, 700, 4 }, .{ 4 * 896 * 4, 896 * 4, 4, 1 });
        const vbi = makeStridedView4(vbi_raw, .{ 1, 4, 700, 4 }, .{ 4 * 896 * 4, 896 * 4, 4, 1 });

        const m_ok = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const l_ok = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const o_ok_g = try harness.allocGuardedTensor(&arena, &.{ 4, 2, 24, 256 }, .float32, false);
        const m_sh = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const l_sh = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const o_sh_g = try harness.allocGuardedTensor(&arena, &.{ 4, 2, 24, 256 }, .float32, true);
        const m_m = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const l_m = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const o_m_g = try harness.allocGuardedTensor(&arena, &.{ 4, 2, 24, 256 }, .float32, true);
        const m_vsh = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const l_vsh = try arena.allocTensor(&.{ 4, 2, 24 }, .float32);
        const o_vsh_g = try harness.allocGuardedTensor(&arena, &.{ 4, 2, 24, 256 }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.qkv_mpp.encodeQkvMpp(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .kq = kq, .ksc = ksc, .kbi = kbi, .vq = vq, .vsc = vsc, .vbi = vbi, .m_out = m_ok, .l_out = l_ok, .o_out = o_ok_g.view }, .{
                .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700, .bits = 8, .gs = 64, .nsplit = 2, .scale = 1.0 / 16.0,
                .kq_sh = 768 * 64, .kq_ss = 64, .ks_sh = 768 * 4, .ks_ss = 4, .vq_sh = 896 * 64, .vq_ss = 64, .vs_sh = 896 * 4, .vs_ss = 4,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.qkv_mpp.encodeQkvMpp(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .kq = kq, .ksc = ksc, .kbi = kbi, .vq = vq, .vsc = vsc, .vbi = vbi, .m_out = m_sh, .l_out = l_sh, .o_out = o_sh_g.view }, .{
                .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700 - attn.qkv_mpp.PAGE, .bits = 8, .gs = 64, .nsplit = 2, .scale = 1.0 / 16.0,
                .kq_sh = 768 * 64, .kq_ss = 64, .ks_sh = 768 * 4, .ks_ss = 4, .vq_sh = 896 * 64, .vq_ss = 64, .vs_sh = 896 * 4, .vs_ss = 4,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const short_diffs = try harness.assertGuardedEqualAndUntouched(o_ok_g, o_sh_g, "qkv_mpp_one_page_fewer");
        try std.testing.expect(short_diffs > 100);
        const pq_base: attn.AttnQkvMppParams = .{
            .tk = 700, .nsplit = 2, .scale = 1.0 / 16.0,
            .kq_sh_lo = 768 * 64, .kq_sh_hi = 0, .kq_ss_lo = 64, .kq_ss_hi = 0,
            .ks_sh_lo = 768 * 4, .ks_sh_hi = 0, .ks_ss_lo = 4, .ks_ss_hi = 0,
            .vq_sh_lo = 896 * 64, .vq_sh_hi = 0, .vq_ss_lo = 64, .vq_ss_hi = 0,
            .vs_sh_lo = 896 * 4, .vs_sh_hi = 0, .vs_ss_lo = 4, .vs_ss_hi = 0,
        };
        const qkv_mut_meta: attn.qkv_mpp.QkvMppMeta = .{
            .h_kv = 4, .gqa = 6, .t_q = 4, .t_k = 700, .bits = 8, .gs = 64, .nsplit = 2, .scale = 1.0 / 16.0,
            .kq_sh = 768 * 64, .kq_ss = 64, .ks_sh = 768 * 4, .ks_ss = 4, .vq_sh = 896 * 64, .vq_ss = 64, .vs_sh = 896 * 4, .vs_ss = 4,
        };
        {
            const m_facts: qs.op_contract.Facts(attn.qkv_mpp.QkvMppArg) = .init(.{
                .q = q.facts(), .kq = kq.facts(), .ksc = ksc.facts(), .kbi = kbi.facts(),
                .vq = vq.facts(), .vsc = vsc.facts(), .vbi = vbi.facts(),
                .m_out = m_m.facts(), .l_out = l_m.facts(), .o_out = o_m_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.qkv_mpp.QKV_MPP_CONTRACT, .metal, &m_facts, qkv_mut_meta);
            const root = attn.graphs.graph_attn_qkv_mpp_b8_m24_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mq_pso, &qkv_mut_fc);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(kq, comptime attn.common.bufSlot(root, "kq"));
            try enc.setTensorReadOnly(ksc, comptime attn.common.bufSlot(root, "ksc"));
            try enc.setTensorReadOnly(kbi, comptime attn.common.bufSlot(root, "kbi"));
            try enc.setTensorReadOnly(vq, comptime attn.common.bufSlot(root, "vq"));
            try enc.setTensorReadOnly(vsc, comptime attn.common.bufSlot(root, "vsc"));
            try enc.setTensorReadOnly(vbi, comptime attn.common.bufSlot(root, "vbi"));
            try enc.setTensor(m_m, comptime attn.common.bufSlot(root, "m_out"));
            try enc.setTensor(l_m, comptime attn.common.bufSlot(root, "l_out"));
            try enc.setTensor(o_m_g.view, comptime attn.common.bufSlot(root, "o_out"));
            try enc.setValue(attn.AttnQkvMppParams, &pq_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 1, 4, 2 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const kq_mut = try harness.assertGuardedEqualAndUntouched(o_ok_g, o_m_g, "qkv_mpp_mut");
        try std.testing.expect(kq_mut > 100);
        {
            const m_facts: qs.op_contract.Facts(attn.qkv_mpp.QkvMppArg) = .init(.{
                .q = q.facts(), .kq = kq.facts(), .ksc = ksc.facts(), .kbi = kbi.facts(),
                .vq = vq.facts(), .vsc = vsc.facts(), .vbi = vbi.facts(),
                .m_out = m_vsh.facts(), .l_out = l_vsh.facts(), .o_out = o_vsh_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.qkv_mpp.QKV_MPP_CONTRACT, .metal, &m_facts, qkv_mut_meta);
            const root = attn.graphs.graph_attn_qkv_mpp_b8_m24_bf16.single;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), mq_vsh_pso, &qkv_mut_fc);
            try enc.setTensorReadOnly(q, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensorReadOnly(kq, comptime attn.common.bufSlot(root, "kq"));
            try enc.setTensorReadOnly(ksc, comptime attn.common.bufSlot(root, "ksc"));
            try enc.setTensorReadOnly(kbi, comptime attn.common.bufSlot(root, "kbi"));
            try enc.setTensorReadOnly(vq, comptime attn.common.bufSlot(root, "vq"));
            try enc.setTensorReadOnly(vsc, comptime attn.common.bufSlot(root, "vsc"));
            try enc.setTensorReadOnly(vbi, comptime attn.common.bufSlot(root, "vbi"));
            try enc.setTensor(m_vsh, comptime attn.common.bufSlot(root, "m_out"));
            try enc.setTensor(l_vsh, comptime attn.common.bufSlot(root, "l_out"));
            try enc.setTensor(o_vsh_g.view, comptime attn.common.bufSlot(root, "o_out"));
            try enc.setValue(attn.AttnQkvMppParams, &pq_base, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 1, 4, 2 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const kq_vsh_mut = try harness.assertGuardedEqualAndUntouched(o_ok_g, o_vsh_g, "qkv_mpp_vq_sh_mut");
        try std.testing.expect(kq_vsh_mut > 100);
        std.debug.print("[pkg-a] 4. qkv_mpp: ALL {d} (28/28 graphs + asymKV) 0-ULP cases PASS (one-page-fewer={d}), 2 mutants killed (page={d}, vq_sh={d})\n", .{ qkv_cases, short_diffs, kq_mut, kq_vsh_mut });
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 5. DiT / Shared INT8 Quant + Vprep + Flash-INT8 + Rule-7 QSA parity + Mutants
// ══════════════════════════════════════════════════════════════════════════════

test "gpu-pkg-a-attn-parity: 5. dit/int8_attn quant (12/12 + pinned + strided + B=2) + vprep + flash_int8 + Rule-7 + mutants" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 5a-1. ALL 12/12 int8_quant graphs (6 QuantKinds x {bf16, f16}) with genuine transposed [B, L, H, D]
    // views on all strided arms, B=2 batch coverage, non-unit inner stride (cs=2), and Rule-7 QSA parity.
    const quant_cases = [_]struct {
        kind: attn.int8_attn.QuantKind,
        b: u32,
        h: u32,
        l: u32,
        contig: bool,
        transposed: bool,
        col_stride: u32,
        eps: f32,
        dt: qs.DType,
    }{
        .{ .kind = .q1_d128, .b = 1, .h = 4, .l = 96, .contig = true, .transposed = false, .col_stride = 1, .eps = 1e-20, .dt = .bfloat16 },
        .{ .kind = .k32_d128_mean, .b = 2, .h = 3, .l = 600, .contig = true, .transposed = false, .col_stride = 1, .eps = 1e-20, .dt = .bfloat16 },
        .{ .kind = .q16_d128_mul, .b = 2, .h = 4, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .bfloat16 },
        .{ .kind = .q16_d128_mul, .b = 2, .h = 2, .l = 64, .contig = false, .transposed = false, .col_stride = 2, .eps = 1e-6, .dt = .bfloat16 },
        .{ .kind = .k32_d128_mul, .b = 1, .h = 4, .l = 300, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .bfloat16 },
        .{ .kind = .q64_d256, .b = 2, .h = 4, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .bfloat16 },
        .{ .kind = .k32_d256_mean, .b = 1, .h = 3, .l = 600, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .bfloat16 },
        // All 6 FP16 graphs
        .{ .kind = .q1_d128, .b = 2, .h = 4, .l = 96, .contig = true, .transposed = false, .col_stride = 1, .eps = 1e-20, .dt = .float16 },
        .{ .kind = .k32_d128_mean, .b = 1, .h = 3, .l = 200, .contig = true, .transposed = false, .col_stride = 1, .eps = 1e-20, .dt = .float16 },
        .{ .kind = .q16_d128_mul, .b = 1, .h = 4, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .float16 },
        .{ .kind = .k32_d128_mul, .b = 1, .h = 4, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .float16 },
        .{ .kind = .q64_d256, .b = 1, .h = 4, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .float16 },
        .{ .kind = .k32_d256_mean, .b = 1, .h = 3, .l = 200, .contig = false, .transposed = true, .col_stride = 1, .eps = 1e-6, .dt = .float16 },
    };

    for (quant_cases, 0..) |qc, qi| {
        try arena.reset();
        const d = qc.kind.headDim();
        const rows = qc.kind.rowsPerBlock();
        const nb = (qc.l + rows - 1) / rows;
        const blocks = qc.b * qc.h * nb;
        const sg: u32 = if (qc.contig) 8 else 1;
        const divide = (qc.kind == .q1_d128 or qc.kind == .k32_d128_mean);

        const x = if (qc.transposed) blk: {
            const raw = try arena.allocTensor(&.{ @intCast(qc.b), @intCast(qc.l), @intCast(qc.h), @intCast(d) }, qc.dt);
            fillFloat16OrBf16(raw, 5000 + qi * 19, 1.0);
            break :blk makeStridedView4(
                raw,
                .{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(d) },
                .{ @intCast(@as(usize, qc.l) * qc.h * d), @intCast(d), @intCast(@as(usize, qc.h) * d), 1 },
            );
        } else if (qc.col_stride > 1) blk: {
            const ds = d * qc.col_stride;
            const raw = try arena.allocTensor(&.{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(ds) }, qc.dt);
            fillFloat16OrBf16(raw, 5000 + qi * 19, 1.0);
            break :blk makeStridedView4(
                raw,
                .{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(d) },
                .{ @intCast(@as(usize, qc.h) * qc.l * ds), @intCast(@as(usize, qc.l) * ds), @intCast(ds), @intCast(qc.col_stride) },
            );
        } else blk: {
            const raw = try arena.allocTensor(&.{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(d) }, qc.dt);
            fillFloat16OrBf16(raw, 5000 + qi * 19, 1.0);
            break :blk raw;
        };
        const mean = try arena.allocTensor(&.{ @intCast(qc.b), @intCast(qc.h), 1, @intCast(d) }, qc.dt);
        const eps_t = try allocScalarF32(&arena, qc.eps);
        fillFloat16OrBf16(mean, 5001 + qi * 19, 0.5);

        const q_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(d) }, .int8, false);
        const s_v1 = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, false);
        const q_v2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(qc.b), @intCast(qc.h), @intCast(qc.l), @intCast(d) }, .int8, true);
        const s_v2 = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, true);

        const ins_v1 = [_]qs.Tensor{ x, if (qc.kind.hasMean()) mean else x, eps_t };
        const outs_v1 = [_]qs.Tensor{ q_v1.view, s_v1.view };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "SG", .value = .{ .int = @intCast(sg) } },
            .{ .name = "T", .value = .{ .dtype = qc.dt } },
            .{ .name = "D", .value = .{ .int = @intCast(d) } },
            .{ .name = "ROWS", .value = .{ .int = @intCast(rows) } },
            .{ .name = "HAS_MEAN", .value = .{ .bool_ = qc.kind.hasMean() } },
            .{ .name = "DIVIDE", .value = .{ .bool_ = divide } },
            .{ .name = "CONTIG", .value = .{ .bool_ = qc.contig } },
        };
        const name = if (qc.contig) "msv_int8_quant_rows_contig" else "msv_int8_quant_rows";
        var v1c = try compileV1(alloc, &ctx, name, &.{ "x", "mean", "eps" }, &.{ "q", "scales" }, v1_i8_quant, "", &ins_v1, &outs_v1, &targs);
        defer v1c.deinit(alloc);
        try execV1(&ctx, &v1c, &ins_v1, &outs_v1, .{ ((blocks + sg - 1) / sg) * 32 * sg, 1, 1 }, .{ 32 * sg, 1, 1 });

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x, .mean = if (qc.kind.hasMean()) mean else x, .q = q_v2.view, .scales = s_v2.view,
            }, .{
                .kind = qc.kind, .B = qc.b, .H = qc.h, .L = qc.l, .contig = qc.contig, .eps = qc.eps,
                .strides = .{ x.strides[0], x.strides[1], x.strides[2], x.strides[3] },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try verifyGuardedExact("int8_quant.q", q_v1, q_v2, @as(usize, qc.b) * @as(usize, qc.h) * qc.l * d);
        try verifyGuardedExact("int8_quant.s", s_v1, s_v2, blocks);

        // Rule 7 check: compare against existing groups/qsa Int8RowQuantCore on (D=128, ROWS=1, bf16, contig)
        if (qc.kind == .q1_d128 and qc.dt == .bfloat16 and qc.b == 1) {
            const q_qsa = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(qc.h), @intCast(qc.l), @intCast(d) }, .int8, true);
            const s_qsa = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, true);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.int8.encodeInt8RowQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .src = x, .q_out = q_qsa.view, .s_out = s_qsa.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try verifyGuardedExact("rule7_qsa_vs_v1.q", q_v1, q_qsa, @as(usize, qc.h) * qc.l * d);
            try verifyGuardedExact("rule7_qsa_vs_v1.s", s_v1, s_qsa, blocks);
        }
    }

    // 5a-2. Exact v1 `caseQuantizersPinned` (`quantPinInput` + `tieBlocks` + `1e-8` scale floor + transposed [1,L,H,D] views),
    // including exact FNV-1a 64-bit hashes on mean-free arms AND targeted DIVIDE-flip + scale-floor mutants.
    {
        var prng = std.Random.DefaultPrng.init(8128256);
        const rnd = prng.random();
        const pin_arms = [_]struct {
            kind: attn.int8_attn.QuantKind,
            d: u32,
            h: u32,
            l: u32,
            rows: u32,
            key: bool,
            strided: bool,
            eps: f32,
            expected_hash: ?u64,
        }{
            .{ .kind = .q1_d128, .d = 128, .h = 4, .l = 96, .rows = 1, .key = false, .strided = false, .eps = 1e-20, .expected_hash = 4227379021708612929 },
            .{ .kind = .k32_d128_mean, .d = 128, .h = 3, .l = 600, .rows = 32, .key = true, .strided = false, .eps = 1e-20, .expected_hash = null },
            .{ .kind = .q64_d256, .d = 256, .h = 4, .l = 200, .rows = 64, .key = false, .strided = true, .eps = 1e-6, .expected_hash = 17875194357197419973 },
            .{ .kind = .k32_d256_mean, .d = 256, .h = 3, .l = 600, .rows = 32, .key = true, .strided = true, .eps = 1e-6, .expected_hash = null },
        };
        var arm0_div_diffs_saved: usize = 0;
        var div_diffs_saved: usize = 0;
        var fl_diffs_saved: usize = 0;
        for (pin_arms, 0..) |pa, ai| {
            try arena.reset();
            const pin_data = try quantPinInput(alloc, rnd, pa.h, pa.l, pa.d, pa.rows, pa.key);
            const vals = pin_data.vals;
            defer alloc.free(vals);
            const contig = !pa.strided;
            const sg: u32 = if (contig) 8 else 1;
            const divide = (pa.kind == .q1_d128 or pa.kind == .k32_d128_mean);
            const nb = (pa.l + pa.rows - 1) / pa.rows;
            const blocks = pa.h * nb;

            const x = if (pa.strided) blk: {
                const raw = try arena.allocTensor(&.{ 1, @intCast(pa.l), @intCast(pa.h), @intCast(pa.d) }, .bfloat16);
                const dst = raw.hostSlice(u16).?;
                for (0..pa.h) |hh| {
                    for (0..pa.l) |tt| {
                        for (0..pa.d) |dd| {
                            dst[(tt * pa.h + hh) * pa.d + dd] = harness.f32ToBf16Bits(vals[(hh * pa.l + tt) * pa.d + dd]);
                        }
                    }
                }
                break :blk makeStridedView4(
                    raw,
                    .{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) },
                    .{ @intCast(@as(usize, pa.l) * pa.h * pa.d), @intCast(pa.d), @intCast(@as(usize, pa.h) * pa.d), 1 },
                );
            } else blk: {
                const raw = try arena.allocTensor(&.{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) }, .bfloat16);
                const dst = raw.hostSlice(u16).?;
                for (vals, dst) |v_f, *slot| slot.* = harness.f32ToBf16Bits(v_f);
                break :blk raw;
            };
            const mean = try arena.allocTensor(&.{ 1, @intCast(pa.h), 1, @intCast(pa.d) }, .bfloat16);
            if (pa.key) {
                const mdst = mean.hostSlice(u16).?;
                for (0..pa.h) |hh| {
                    for (0..pa.d) |dd| {
                        var sum: f32 = 0.0;
                        for (0..pa.l) |tt| {
                            sum += bf16ToF32(harness.f32ToBf16Bits(vals[(hh * pa.l + tt) * pa.d + dd]));
                        }
                        mdst[hh * pa.d + dd] = harness.f32ToBf16Bits(sum / @as(f32, @floatFromInt(pa.l)));
                    }
                }
            }
            const eps_t = try allocScalarF32(&arena, pa.eps);
            const q_v1 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) }, .int8, false);
            const s_v1 = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, false);
            const q_v2 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) }, .int8, true);
            const s_v2 = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, true);

            const ins_v1 = [_]qs.Tensor{ x, if (pa.key) mean else x, eps_t };
            const outs_v1 = [_]qs.Tensor{ q_v1.view, s_v1.view };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "SG", .value = .{ .int = @intCast(sg) } },
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "D", .value = .{ .int = @intCast(pa.d) } },
                .{ .name = "ROWS", .value = .{ .int = @intCast(pa.rows) } },
                .{ .name = "HAS_MEAN", .value = .{ .bool_ = pa.key } },
                .{ .name = "DIVIDE", .value = .{ .bool_ = divide } },
                .{ .name = "CONTIG", .value = .{ .bool_ = contig } },
            };
            const name = if (contig) "msv_int8_quant_rows_contig" else "msv_int8_quant_rows";
            var v1c = try compileV1(alloc, &ctx, name, &.{ "x", "mean", "eps" }, &.{ "q", "scales" }, v1_i8_quant, "", &ins_v1, &outs_v1, &targs);
            defer v1c.deinit(alloc);
            try execV1(&ctx, &v1c, &ins_v1, &outs_v1, .{ ((blocks + sg - 1) / sg) * 32 * sg, 1, 1 }, .{ 32 * sg, 1, 1 });

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try attn.int8_attn.encodeInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                    .x = x, .mean = if (pa.key) mean else x, .q = q_v2.view, .scales = s_v2.view,
                }, .{
                    .kind = pa.kind, .B = 1, .H = pa.h, .L = pa.l, .contig = contig, .eps = pa.eps,
                    .strides = .{ x.strides[0], x.strides[1], x.strides[2], x.strides[3] },
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try verifyGuardedExact("quant_pin.q", q_v1, q_v2, @as(usize, pa.h) * pa.l * pa.d);
            try verifyGuardedExact("quant_pin.s", s_v1, s_v2, blocks);
            if (pa.expected_hash) |want_h| {
                const got_h = try quantHash(alloc, q_v2.view.hostSlice(i8).?[0 .. @as(usize, pa.h) * pa.l * pa.d], s_v2.view.hostSlice(f32).?[0..blocks]);
                try std.testing.expectEqual(want_h, got_h);
            }

            // Targeted DIVIDE-flip mutant (`DIVIDE ? (y0/sc) : (y0*inv)` -> `(!DIVIDE) ? ...`):
            // 1. On arm 0's exact pinned input (H=4, L=96), must flip EXACTLY the host-recounted RNE ties (`countHostDivideFlips`).
            // 2. On an H=8, L=256 `tieBlocks` input, must flip EXACTLY the host-recounted RNE ties (`> 100`).
            if (ai == 0) {
                try expectMissingFcCompileError(ctx.dev, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_msl, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_fn);
                const m_div_src = try patchSingleOccurrence(alloc, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_msl, "const float4 s0 = DIVIDE ? (y0 / sc) : (y0 * inv);", "const float4 s0 = (!DIVIDE) ? (y0 / sc) : (y0 * inv);");
                defer alloc.free(m_div_src);
                var q1_mut_fc: qs.FnConstants = .{};
                try q1_mut_fc.putBool(0, true);
                try q1_mut_fc.putUint32(1, 8);
                try q1_mut_fc.putBool(2, true);
                var m_div_pso = try ctx.dev.compileKernelFc(.msl, m_div_src, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_fn, .mlx_safe, &q1_mut_fc);
                defer m_div_pso.deinit();
                const root = attn.graphs.graph_attn_int8_quant_q1_d128_bf16.single;

                // (1) Arm 0 exact planted tie count
                {
                    const q_arm0_m = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) }, .int8, true);
                    const s_arm0_m = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, true);
                    const pq0: attn.AttnInt8QuantParams = .{
                        .B = 1, .H = pa.h, .L = pa.l, .eps = pa.eps,
                        .s0_lo = attn.common.packI64Lo(x.strides[0]), .s0_hi = attn.common.packI64Hi(x.strides[0]),
                        .s1_lo = attn.common.packI64Lo(x.strides[1]), .s1_hi = attn.common.packI64Hi(x.strides[1]),
                        .s2_lo = attn.common.packI64Lo(x.strides[2]), .s2_hi = attn.common.packI64Hi(x.strides[2]),
                        .s3_lo = 1, .s3_hi = 0,
                    };
                    const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8QuantArg) = .init(.{
                        .x = x.facts(), .mean = x.facts(), .q = q_arm0_m.view.facts(), .scales = s_arm0_m.view.facts(),
                    });
                    const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_QUANT_CONTRACT, .metal, &m_facts, .{
                        .kind = .q1_d128, .B = 1, .H = pa.h, .L = pa.l, .contig = true, .eps = pa.eps,
                        .strides = .{ x.strides[0], x.strides[1], x.strides[2], x.strides[3] },
                    });
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try enc.bindSpecializedPipeline(m_v.ticket(), m_div_pso, &q1_mut_fc);
                    try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "x"));
                    try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "mean"));
                    try enc.setTensor(q_arm0_m.view, comptime attn.common.bufSlot(root, "q"));
                    try enc.setTensor(s_arm0_m.view, comptime attn.common.bufSlot(root, "scales"));
                    try enc.setValue(attn.AttnInt8QuantParams, &pq0, comptime attn.common.paramsSlot(root));
                    try enc.launchThreadgroups(m_v.ticket(), .{ attn.common.ceilDivPos(blocks, 8), 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const arm0_diffs = try harness.assertGuardedEqualAndUntouched(q_v1, q_arm0_m, "quant_pin_arm0_divide_mut");
                    const arm0_want = countHostDivideFlips(x.hostSlice(u16).?, pa.d, pa.eps);
                    try std.testing.expect(pin_data.planted_ties > 0);
                    try std.testing.expectEqual(arm0_want, arm0_diffs);
                    arm0_div_diffs_saved = arm0_diffs;
                }

                // (2) Larger H=8, L=256 `tieBlocks` input: exact host-recounted tie flips AND > 100
                const mh: u32 = 8;
                const ml: u32 = 256;
                const mblocks: u32 = mh * ml;
                var mprng = std.Random.DefaultPrng.init(8128256);
                const mrnd = mprng.random();
                const mdata = try quantPinInput(alloc, mrnd, mh, ml, 128, 1, false);
                defer alloc.free(mdata.vals);
                const mx = try arena.allocTensor(&.{ 1, @intCast(mh), @intCast(ml), 128 }, .bfloat16);
                for (mdata.vals, mx.hostSlice(u16).?) |vf, *slot| slot.* = harness.f32ToBf16Bits(vf);
                const q_div_ok = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(mh), @intCast(ml), 128 }, .int8, false);
                const s_div_ok = try harness.allocGuardedTensor(&arena, &.{@intCast(mblocks)}, .float32, false);
                const q_div_m = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(mh), @intCast(ml), 128 }, .int8, true);
                const s_div_m = try harness.allocGuardedTensor(&arena, &.{@intCast(mblocks)}, .float32, true);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try attn.int8_attn.encodeInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = mx, .mean = mx, .q = q_div_ok.view, .scales = s_div_ok.view,
                    }, .{
                        .kind = .q1_d128, .B = 1, .H = mh, .L = ml, .contig = true, .eps = pa.eps,
                        .strides = .{ mx.strides[0], mx.strides[1], mx.strides[2], mx.strides[3] },
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const pq: attn.AttnInt8QuantParams = .{
                    .B = 1, .H = mh, .L = ml, .eps = pa.eps,
                    .s0_lo = attn.common.packI64Lo(mx.strides[0]), .s0_hi = attn.common.packI64Hi(mx.strides[0]),
                    .s1_lo = attn.common.packI64Lo(mx.strides[1]), .s1_hi = attn.common.packI64Hi(mx.strides[1]),
                    .s2_lo = attn.common.packI64Lo(mx.strides[2]), .s2_hi = attn.common.packI64Hi(mx.strides[2]),
                    .s3_lo = 1, .s3_hi = 0,
                };
                const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8QuantArg) = .init(.{
                    .x = mx.facts(), .mean = mx.facts(), .q = q_div_m.view.facts(), .scales = s_div_m.view.facts(),
                });
                const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_QUANT_CONTRACT, .metal, &m_facts, .{
                    .kind = .q1_d128, .B = 1, .H = mh, .L = ml, .contig = true, .eps = pa.eps,
                    .strides = .{ mx.strides[0], mx.strides[1], mx.strides[2], mx.strides[3] },
                });
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(m_v.ticket(), m_div_pso, &q1_mut_fc);
                try enc.setTensorReadOnly(mx, comptime attn.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(mx, comptime attn.common.bufSlot(root, "mean"));
                try enc.setTensor(q_div_m.view, comptime attn.common.bufSlot(root, "q"));
                try enc.setTensor(s_div_m.view, comptime attn.common.bufSlot(root, "scales"));
                try enc.setValue(attn.AttnInt8QuantParams, &pq, comptime attn.common.paramsSlot(root));
                try enc.launchThreadgroups(m_v.ticket(), .{ attn.common.ceilDivPos(mblocks, 8), 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                const div_diffs = try harness.assertGuardedEqualAndUntouched(q_div_ok, q_div_m, "quant_pin_divide_mut");
                const m_want = countHostDivideFlips(mx.hostSlice(u16).?, 128, pa.eps);
                try std.testing.expect(mdata.planted_ties > 100);
                try std.testing.expectEqual(m_want, div_diffs);
                try std.testing.expect(div_diffs > 100);
                div_diffs_saved = div_diffs;
            }
            // Targeted mutant on arm 2 (1e-8 tail block below 1e-6 scale floor): dropping max(..., eps) must alter every head's floor block scale.
            if (ai == 2) {
                const q_fl_m = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(pa.h), @intCast(pa.l), @intCast(pa.d) }, .int8, true);
                const s_fl_m = try harness.allocGuardedTensor(&arena, &.{@intCast(blocks)}, .float32, true);
                const m_fl_src = try patchSingleOccurrence(alloc, fusion_gen.attn_int8_quant_q64_d256_bf16_metal_msl, "const float sc = max(amax, p.qs__op_eps) / 127.0f;", "const float sc = amax / 127.0f;");
                defer alloc.free(m_fl_src);
                var q64_mut_fc: qs.FnConstants = .{};
                try q64_mut_fc.putBool(0, false);
                try q64_mut_fc.putUint32(1, 1);
                try q64_mut_fc.putBool(2, true);
                var m_fl_pso = try ctx.dev.compileKernelFc(.msl, m_fl_src, fusion_gen.attn_int8_quant_q64_d256_bf16_metal_fn, .mlx_safe, &q64_mut_fc);
                defer m_fl_pso.deinit();
                const root = attn.graphs.graph_attn_int8_quant_q64_d256_bf16.single;
                const pq: attn.AttnInt8QuantParams = .{
                    .B = 1, .H = pa.h, .L = pa.l, .eps = pa.eps,
                    .s0_lo = attn.common.packI64Lo(x.strides[0]), .s0_hi = attn.common.packI64Hi(x.strides[0]),
                    .s1_lo = attn.common.packI64Lo(x.strides[1]), .s1_hi = attn.common.packI64Hi(x.strides[1]),
                    .s2_lo = attn.common.packI64Lo(x.strides[2]), .s2_hi = attn.common.packI64Hi(x.strides[2]),
                    .s3_lo = 1, .s3_hi = 0,
                };
                const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8QuantArg) = .init(.{
                    .x = x.facts(), .mean = x.facts(), .q = q_fl_m.view.facts(), .scales = s_fl_m.view.facts(),
                });
                const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_QUANT_CONTRACT, .metal, &m_facts, .{
                    .kind = pa.kind, .B = 1, .H = pa.h, .L = pa.l, .contig = contig, .eps = pa.eps,
                    .strides = .{ x.strides[0], x.strides[1], x.strides[2], x.strides[3] },
                });
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(m_v.ticket(), m_fl_pso, &q64_mut_fc);
                try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "mean"));
                try enc.setTensor(q_fl_m.view, comptime attn.common.bufSlot(root, "q"));
                try enc.setTensor(s_fl_m.view, comptime attn.common.bufSlot(root, "scales"));
                try enc.setValue(attn.AttnInt8QuantParams, &pq, comptime attn.common.paramsSlot(root));
                try enc.launchThreadgroups(m_v.ticket(), .{ blocks, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                const fl_diffs = try harness.assertGuardedEqualAndUntouched(s_v1, s_fl_m, "quant_pin_floor_mut");
                try std.testing.expectEqual(@as(usize, pa.h), fl_diffs);
                fl_diffs_saved = fl_diffs;
            }
        }
        std.debug.print("[pkg-a] 5a-2. quantPinInput 4/4 0-ULP + pinned FNV-1a PASS (arm0_div_mut={d}, h8_div_mut={d} diffs, floor_mut={d} scale diffs)\n", .{ arm0_div_diffs_saved, div_diffs_saved, fl_diffs_saved });
    }

    // 5b. V-prep (bf16 + f16) with actual per-channel `vm = max_t |v|`, a planted zero channel
    // (`v[0, 0, :, 0] = 0`, `vm[0, 0] = 0`), and (on bf16) a planted sub-floor positive channel
    // (`v[0, :, :, 1] = +/-1e-24`, so `0 < vm[:, 1] < 1e-20`) exercising the `max(vm, 1e-20f)` floor.
    for ([_]qs.DType{ .bfloat16, .float16 }, 0..) |dt, di| {
        try arena.reset();
        const kvh: u32 = 4;
        const l: u32 = 333;
        const v = try arena.allocTensor(&.{ 1, @intCast(kvh), @intCast(l), 128 }, dt);
        const vm = try arena.allocTensor(&.{ @intCast(kvh), 128 }, .float32);
        fillFloat16OrBf16(v, 5500 + di, 1.0);
        const v_raw = v.hostSlice(u16).?;
        // Plant all-zero channel (head 0, dim 0)
        for (0..l) |t| v_raw[t * 128 + 0] = 0;
        // On bf16 (min normal 1.175e-38 < 1e-20), plant sub-floor non-zero channel (all heads, dim 1)
        if (dt == .bfloat16) {
            const pos_sub = harness.f32ToBf16Bits(1.0e-24);
            const neg_sub = harness.f32ToBf16Bits(-1.0e-24);
            for (0..kvh) |kh| {
                for (0..l) |t| {
                    v_raw[(kh * l + t) * 128 + 1] = if ((t & 1) == 0) pos_sub else neg_sub;
                }
            }
        }
        const vm_slice = vm.hostSlice(f32).?;
        for (0..kvh) |kh| {
            for (0..128) |dd| {
                var mx: f32 = 0.0;
                for (0..l) |t| {
                    const a = @abs(elemToF32(dt, v_raw[(kh * l + t) * 128 + dd]));
                    if (a > mx) mx = a;
                }
                vm_slice[kh * 128 + dd] = mx;
            }
        }
        try std.testing.expectEqual(@as(f32, 0.0), vm_slice[0]);
        if (dt == .bfloat16) {
            for (0..kvh) |kh| {
                const sub_vm = vm_slice[kh * 128 + 1];
                try std.testing.expect(sub_vm > 0.0 and sub_vm < 1.0e-20);
            }
        }

        const vi_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(kvh), @intCast(l), 128 }, .int8, false);
        const vi_v2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(kvh), @intCast(l), 128 }, .int8, true);

        const ins_v1 = [_]qs.Tensor{ v, vm };
        const outs_v1 = [_]qs.Tensor{vi_v1.view};
        var v1c = try compileV1(alloc, &ctx, "msv_i8attn_vprep", &.{ "v", "vm" }, &.{"vi"}, v1_i8_vprep, "", &ins_v1, &outs_v1, &.{.{ .name = "T", .value = .{ .dtype = dt } }});
        defer v1c.deinit(alloc);
        try execV1(&ctx, &v1c, &ins_v1, &outs_v1, .{ 256 * ((kvh * l + 7) / 8), 1, 1 }, .{ 256, 1, 1 });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.int8_attn.encodeInt8Vprep(ctx.dev, &ctx.pipelines, &enc, .{ .v = v, .vm = vm, .vi = vi_v2.view }, .{ .kvh = kvh, .L = l });
        enc.end();
        _ = try cb.commitAndWait();

        try verifyGuardedExact("int8_vprep", vi_v1, vi_v2, @as(usize, kvh) * l * 128);
        // Zero channel and bf16 sub-floor channel (with 1e-20 floor -> +-0.0127 -> 0) must quantize cleanly to 0
        const vi2_slice = vi_v2.view.hostSlice(i8).?;
        for (0..l) |t| try std.testing.expectEqual(@as(i8, 0), vi2_slice[t * 128 + 0]);
        if (dt == .bfloat16) {
            for (0..kvh) |kh| {
                for (0..l) |t| try std.testing.expectEqual(@as(i8, 0), vi2_slice[(kh * l + t) * 128 + 1]);
            }
        }
    }

    // 5c. Flash-INT8 D=128 (all v1 int8_attn.zig shapes, bf16 + f16; case 0 plants `vi[:,:,:,0]=100`
    // and `vm[:,0]=0.0` so bf16 output channel 0 directly exercises `max(vm, 1e-20f)`)
    const flash_cases = [_]struct { h: u32, kv: u32, lq: u32, l: u32, dt: qs.DType }{
        .{ .h = 8, .kv = 2, .lq = 333, .l = 333, .dt = .bfloat16 },
        .{ .h = 4, .kv = 4, .lq = 512, .l = 512, .dt = .bfloat16 },
        .{ .h = 4, .kv = 4, .lq = 200, .l = 517, .dt = .bfloat16 },
        .{ .h = 4, .kv = 4, .lq = 256, .l = 256, .dt = .bfloat16 },
        .{ .h = 4, .kv = 4, .lq = 300, .l = 257, .dt = .float16 },
    };
    for (flash_cases, 0..) |fc, fi| {
        try arena.reset();
        const nb = (fc.l + 31) / 32;
        const qi = try arena.allocTensor(&.{ 1, @intCast(fc.h), @intCast(fc.lq), 128 }, .int8);
        const ki = try arena.allocTensor(&.{ 1, @intCast(fc.kv), @intCast(fc.l), 128 }, .int8);
        const vi = try arena.allocTensor(&.{ 1, @intCast(fc.kv), @intCast(fc.l), 128 }, .int8);
        const qs_t = try arena.allocTensor(&.{@intCast(fc.h * fc.lq)}, .float32);
        const ks_t = try arena.allocTensor(&.{@intCast(fc.kv * nb)}, .float32);
        const vm = try arena.allocTensor(&.{ @intCast(fc.kv), 128 }, .float32);
        const scale: f32 = 1.0 / @sqrt(128.0);
        const sc_t = try allocScalarF32(&arena, scale * std.math.log2e);
        fillI8(qi.hostSlice(i8).?, 6000 + fi * 13);
        fillI8(ki.hostSlice(i8).?, 6001 + fi * 13);
        fillI8(vi.hostSlice(i8).?, 6002 + fi * 13);
        fillF32Pos(qs_t.hostSlice(f32).?, 6003 + fi * 13, 0.005, 0.02);
        fillF32Pos(ks_t.hostSlice(f32).?, 6004 + fi * 13, 0.005, 0.02);
        fillF32Pos(vm.hostSlice(f32).?, 6005 + fi * 13, 0.5, 2.0);
        if (fi == 0) {
            const vi_s = vi.hostSlice(i8).?;
            for (0..fc.kv) |kh| {
                for (0..fc.l) |t| vi_s[(kh * fc.l + t) * 128 + 0] = 100;
                vm.hostSlice(f32).?[kh * 128 + 0] = 0.0;
            }
        }

        const o_v1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(fc.lq), @intCast(fc.h * 128) }, fc.dt, false);
        const o_v2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(fc.lq), @intCast(fc.h * 128) }, fc.dt, true);

        const ins_v1 = [_]qs.Tensor{ qi, qs_t, ki, ks_t, vi, vm, sc_t };
        const outs_v1 = [_]qs.Tensor{o_v1.view};
        var v1c = try compileV1(alloc, &ctx, "msv_i8attn", &.{ "qi", "qs", "ki", "ks", "vi", "vm", "scale" }, &.{"o"}, v1_i8_attn, v1_mpp, &ins_v1, &outs_v1, &.{.{ .name = "T", .value = .{ .dtype = fc.dt } }});
        defer v1c.deinit(alloc);
        try execV1(&ctx, &v1c, &ins_v1, &outs_v1, .{ ((fc.lq + 63) / 64) * 128, fc.h, 1 }, .{ 128, 1, 1 });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.int8_attn.encodeFlashInt8D128(ctx.dev, &ctx.pipelines, &enc, .{
            .qi = qi, .ki = ki, .vi = vi, .qs_buf = qs_t, .ks = ks_t, .vm = vm, .out = o_v2.view,
        }, .{ .H = fc.h, .KVH = fc.kv, .LQ = fc.lq, .L = fc.l, .scale = scale });
        enc.end();
        _ = try cb.commitAndWait();

        try verifyGuardedExact("flash_int8", o_v1, o_v2, @as(usize, fc.lq) * fc.h * 128);
        if (fi == 0) {
            // With `max(vm, 1e-20f)` active, `ofv * inv_l * 1e-20f ~= 7.87e-21` must be non-zero in bf16
            const o2_bits = o_v2.view.hostSlice(u16).?;
            for (0..fc.lq) |row| {
                for (0..fc.h) |head| {
                    try std.testing.expect(o2_bits[(row * fc.h + head) * 128 + 0] != 0);
                }
            }
        }
    }

    // 5d. Compiled GPU mutants for int8_quant (rint->trunc), int8_vprep (rint->trunc + 1e-20 floor removal),
    // and flash_int8 (drop last key block + 1e-20 floor removal).
    {
        try arena.reset();
        // Mutant 5a: int8_quant rint -> trunc
        const x = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
        fillBf16(x.hostSlice(u16).?, 6901, 1.0);
        const q_ok_g = try harness.allocGuardedTensor(&arena, &.{ 1, 4, 64, 128 }, .int8, false);
        const s_ok = try arena.allocTensor(&.{256}, .float32);
        const q_mut_g = try harness.allocGuardedTensor(&arena, &.{ 1, 4, 64, 128 }, .int8, true);
        const s_mut = try arena.allocTensor(&.{256}, .float32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeInt8Quant(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .mean = x, .q = q_ok_g.view, .scales = s_ok }, .{
                .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = true, .eps = 1e-20, .strides = .{ 4 * 64 * 128, 64 * 128, 128, 1 },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const m_q_src = try patchSingleOccurrence(alloc, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_msl, "*(device char4*)(ob + 0) = char4(clamp(int4(rint(s0)), int4(-127), int4(127)));", "*(device char4*)(ob + 0) = char4(clamp(int4(trunc(s0)), int4(-127), int4(127)));");
        defer alloc.free(m_q_src);
        var q1_rint_fc: qs.FnConstants = .{};
        try q1_rint_fc.putBool(0, true);
        try q1_rint_fc.putUint32(1, 8);
        try q1_rint_fc.putBool(2, true);
        var m_q_pso = try ctx.dev.compileKernelFc(.msl, m_q_src, fusion_gen.attn_int8_quant_q1_d128_bf16_metal_fn, .mlx_safe, &q1_rint_fc);
        defer m_q_pso.deinit();
        {
            const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8QuantArg) = .init(.{
                .x = x.facts(), .mean = x.facts(), .q = q_mut_g.view.facts(), .scales = s_mut.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_QUANT_CONTRACT, .metal, &m_facts, .{
                .kind = .q1_d128, .B = 1, .H = 4, .L = 64, .contig = true, .eps = 1e-20, .strides = .{ 4 * 64 * 128, 64 * 128, 128, 1 },
            });
            const root = attn.graphs.graph_attn_int8_quant_q1_d128_bf16.single;
            const pq: attn.AttnInt8QuantParams = .{
                .B = 1, .H = 4, .L = 64, .eps = 1e-20,
                .s0_lo = 4 * 64 * 128, .s0_hi = 0, .s1_lo = 64 * 128, .s1_hi = 0, .s2_lo = 128, .s2_hi = 0, .s3_lo = 1, .s3_hi = 0,
            };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(m_v.ticket(), m_q_pso, &q1_rint_fc);
            try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "x"));
            try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "mean"));
            try enc.setTensor(q_mut_g.view, comptime attn.common.bufSlot(root, "q"));
            try enc.setTensor(s_mut, comptime attn.common.bufSlot(root, "scales"));
            try enc.setValue(attn.AttnInt8QuantParams, &pq, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 32, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const k_q = try harness.assertGuardedEqualAndUntouched(q_ok_g, q_mut_g, "int8_quant_mut");
        try std.testing.expect(k_q > 100);

        // Mutant 5b: int8_vprep rint -> trunc
        const vm = try arena.allocTensor(&.{ 4, 128 }, .float32);
        fillF32Pos(vm.hostSlice(f32).?, 6902, 0.5, 2.0);
        const vp_ok_g = try harness.allocGuardedTensor(&arena, &.{ 4, 64, 128 }, .int8, false);
        const vp_mut_g = try harness.allocGuardedTensor(&arena, &.{ 4, 64, 128 }, .int8, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeInt8Vprep(ctx.dev, &ctx.pipelines, &enc, .{ .v = x, .vm = vm, .vi = vp_ok_g.view }, .{ .kvh = 4, .L = 64 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const m_v_src = try patchSingleOccurrence(alloc, fusion_gen.attn_int8_vprep_d128_bf16_metal_msl, "*(device char4*)(vi + (size_t)r * (size_t)D + (size_t)lane * 4ul) = char4(rint(x / sc));", "*(device char4*)(vi + (size_t)r * (size_t)D + (size_t)lane * 4ul) = char4(trunc(x / sc));");
        defer alloc.free(m_v_src);
        const m_v_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_int8_vprep_d128_bf16_metal_fn, .msl_source = m_v_src, .math_mode = .mlx_safe });
        {
            const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8VprepArg) = .init(.{
                .v = x.facts(), .vm = vm.facts(), .vi = vp_mut_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_VPREP_CONTRACT, .metal, &m_facts, .{ .kvh = 4, .L = 64 });
            const root = attn.graphs.graph_attn_int8_vprep_d128_bf16.single;
            const pv: attn.AttnInt8VprepParams = .{ .kvh = 4, .L = 64 };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), m_v_pso);
            try enc.setTensorReadOnly(x, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensorReadOnly(vm, comptime attn.common.bufSlot(root, "vm"));
            try enc.setTensor(vp_mut_g.view, comptime attn.common.bufSlot(root, "vi"));
            try enc.setValue(attn.AttnInt8VprepParams, &pv, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 32, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const k_v = try harness.assertGuardedEqualAndUntouched(vp_ok_g, vp_mut_g, "int8_vprep_mut");
        try std.testing.expect(k_v > 100);

        // Mutant 5b2: int8_vprep removes `max(vm, float4(1e-20f))` floor on a planted bf16 sub-floor
        // channel (`v[:, :, :, 1] = +-1e-24`, `0 < vm[:, 1] < 1e-20`): with floor every row quantizes to 0,
        // without floor every row quantizes to +-127 -> exact `kvh * L` (256) diffs.
        const v_fl = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
        const vm_fl = try arena.allocTensor(&.{ 4, 128 }, .float32);
        @memcpy(v_fl.hostSlice(u16).?, x.hostSlice(u16).?);
        @memcpy(vm_fl.hostSlice(f32).?, vm.hostSlice(f32).?);
        {
            const pos_sub = harness.f32ToBf16Bits(1.0e-24);
            const neg_sub = harness.f32ToBf16Bits(-1.0e-24);
            const sub_abs = @abs(bf16ToF32(pos_sub));
            const v_fl_s = v_fl.hostSlice(u16).?;
            const vm_fl_s = vm_fl.hostSlice(f32).?;
            for (0..4) |kh| {
                for (0..64) |t| v_fl_s[(kh * 64 + t) * 128 + 1] = if ((t & 1) == 0) pos_sub else neg_sub;
                vm_fl_s[kh * 128 + 1] = sub_abs;
            }
        }
        const vp_fl_ok_g = try harness.allocGuardedTensor(&arena, &.{ 4, 64, 128 }, .int8, false);
        const vp_fl_mut_g = try harness.allocGuardedTensor(&arena, &.{ 4, 64, 128 }, .int8, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeInt8Vprep(ctx.dev, &ctx.pipelines, &enc, .{ .v = v_fl, .vm = vm_fl, .vi = vp_fl_ok_g.view }, .{ .kvh = 4, .L = 64 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const m_v_fl_src = try patchSingleOccurrence(
            alloc,
            fusion_gen.attn_int8_vprep_d128_bf16_metal_msl,
            "const float4 sc = max(*(const device float4*)(vm + (size_t)(r / L) * (size_t)D + (size_t)lane * 4ul), float4(1e-20f)) / 127.0f;",
            "const float4 sc = (*(const device float4*)(vm + (size_t)(r / L) * (size_t)D + (size_t)lane * 4ul)) / 127.0f;",
        );
        defer alloc.free(m_v_fl_src);
        const m_v_fl_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_int8_vprep_d128_bf16_metal_fn, .msl_source = m_v_fl_src, .math_mode = .mlx_safe });
        {
            const m_facts: qs.op_contract.Facts(attn.int8_attn.Int8VprepArg) = .init(.{
                .v = v_fl.facts(), .vm = vm_fl.facts(), .vi = vp_fl_mut_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.int8_attn.INT8_VPREP_CONTRACT, .metal, &m_facts, .{ .kvh = 4, .L = 64 });
            const root = attn.graphs.graph_attn_int8_vprep_d128_bf16.single;
            const pv: attn.AttnInt8VprepParams = .{ .kvh = 4, .L = 64 };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), m_v_fl_pso);
            try enc.setTensorReadOnly(v_fl, comptime attn.common.bufSlot(root, "v"));
            try enc.setTensorReadOnly(vm_fl, comptime attn.common.bufSlot(root, "vm"));
            try enc.setTensor(vp_fl_mut_g.view, comptime attn.common.bufSlot(root, "vi"));
            try enc.setValue(attn.AttnInt8VprepParams, &pv, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 32, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const k_v_fl = try harness.assertGuardedEqualAndUntouched(vp_fl_ok_g, vp_fl_mut_g, "int8_vprep_floor_mut");
        try std.testing.expectEqual(@as(usize, 4 * 64), k_v_fl);

        // Mutant 5c: flash_int8 drop last key block
        const qi = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .int8);
        const ki = try arena.allocTensor(&.{ 1, 4, 128, 128 }, .int8);
        const vi = try arena.allocTensor(&.{ 1, 4, 128, 128 }, .int8);
        const qs_b = try arena.allocTensor(&.{256}, .float32);
        const ks_b = try arena.allocTensor(&.{16}, .float32);
        const fo_ok_g = try harness.allocGuardedTensor(&arena, &.{ 64, 512 }, .bfloat16, false);
        const fo_mut_g = try harness.allocGuardedTensor(&arena, &.{ 64, 512 }, .bfloat16, true);
        fillI8(qi.hostSlice(i8).?, 6910);
        fillI8(ki.hostSlice(i8).?, 6911);
        fillI8(vi.hostSlice(i8).?, 6912);
        fillF32Pos(qs_b.hostSlice(f32).?, 6913, 0.005, 0.02);
        fillF32Pos(ks_b.hostSlice(f32).?, 6914, 0.005, 0.02);
        const sc: f32 = 1.0 / @sqrt(128.0);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeFlashInt8D128(ctx.dev, &ctx.pipelines, &enc, .{ .qi = qi, .ki = ki, .vi = vi, .qs_buf = qs_b, .ks = ks_b, .vm = vm, .out = fo_ok_g.view }, .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale = sc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const m_f_src = try patchSingleOccurrence(alloc, fusion_gen.attn_flash_int8_d128_bf16_metal_msl, "for (int kb = 0; kb < NB; ++kb)", "for (int kb = 0; kb + 1 < NB; ++kb)");
        defer alloc.free(m_f_src);
        const m_f_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_flash_int8_d128_bf16_metal_fn, .msl_source = m_f_src, .math_mode = .mlx_safe });
        {
            const m_facts: qs.op_contract.Facts(attn.int8_attn.FlashInt8Arg) = .init(.{
                .qi = qi.facts(), .ki = ki.facts(), .vi = vi.facts(), .qs_buf = qs_b.facts(),
                .ks = ks_b.facts(), .vm = vm.facts(), .out = fo_mut_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.int8_attn.FLASH_INT8_CONTRACT, .metal, &m_facts, .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale = sc });
            const root = attn.graphs.graph_attn_flash_int8_d128_bf16.single;
            const pf: attn.AttnFlashInt8D128Params = .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale_log2e = sc * std.math.log2e };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), m_f_pso);
            try enc.setTensorReadOnly(qi, comptime attn.common.bufSlot(root, "qi"));
            try enc.setTensorReadOnly(ki, comptime attn.common.bufSlot(root, "ki"));
            try enc.setTensorReadOnly(vi, comptime attn.common.bufSlot(root, "vi"));
            try enc.setTensorReadOnly(qs_b, comptime attn.common.bufSlot(root, "qs"));
            try enc.setTensorReadOnly(ks_b, comptime attn.common.bufSlot(root, "ks"));
            try enc.setTensorReadOnly(vm, comptime attn.common.bufSlot(root, "vm"));
            try enc.setTensor(fo_mut_g.view, comptime attn.common.bufSlot(root, "out"));
            try enc.setValue(attn.AttnFlashInt8D128Params, &pf, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 1, 4, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const k_f = try harness.assertGuardedEqualAndUntouched(fo_ok_g, fo_mut_g, "flash_int8_mut");
        try std.testing.expect(k_f > 100);

        // Mutant 5c2: flash_int8 removes `max(vm, float4(1e-20f))` floor on a planted bf16 channel
        // (`vi[:, :, :, 0] = 100`, `vm[:, 0] = 0.0`): with floor output channel 0 is ~7.87e-21 (non-zero bf16),
        // without floor it collapses to 0.0 -> exact `LQ * H` (256) diffs.
        const vi_fl = try arena.allocTensor(&.{ 1, 4, 128, 128 }, .int8);
        const vm_f_fl = try arena.allocTensor(&.{ 4, 128 }, .float32);
        @memcpy(vi_fl.hostSlice(i8).?, vi.hostSlice(i8).?);
        @memcpy(vm_f_fl.hostSlice(f32).?, vm.hostSlice(f32).?);
        {
            const vi_fl_s = vi_fl.hostSlice(i8).?;
            const vm_f_fl_s = vm_f_fl.hostSlice(f32).?;
            for (0..4) |kh| {
                for (0..128) |t| vi_fl_s[(kh * 128 + t) * 128 + 0] = 100;
                vm_f_fl_s[kh * 128 + 0] = 0.0;
            }
        }
        const fo_fl_ok_g = try harness.allocGuardedTensor(&arena, &.{ 64, 512 }, .bfloat16, false);
        const fo_fl_mut_g = try harness.allocGuardedTensor(&arena, &.{ 64, 512 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.int8_attn.encodeFlashInt8D128(ctx.dev, &ctx.pipelines, &enc, .{ .qi = qi, .ki = ki, .vi = vi_fl, .qs_buf = qs_b, .ks = ks_b, .vm = vm_f_fl, .out = fo_fl_ok_g.view }, .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale = sc });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const m_f_fl_src = try patchSingleOccurrence(
            alloc,
            fusion_gen.attn_flash_int8_d128_bf16_metal_msl,
            "const float4 vc = max(*(const device float4*)(vm + (size_t)kvh * (size_t)D + (size_t)col), float4(1e-20f)) * inv_l;",
            "const float4 vc = (*(const device float4*)(vm + (size_t)kvh * (size_t)D + (size_t)col)) * inv_l;",
        );
        defer alloc.free(m_f_fl_src);
        const m_f_fl_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.attn_flash_int8_d128_bf16_metal_fn, .msl_source = m_f_fl_src, .math_mode = .mlx_safe });
        {
            const m_facts: qs.op_contract.Facts(attn.int8_attn.FlashInt8Arg) = .init(.{
                .qi = qi.facts(), .ki = ki.facts(), .vi = vi_fl.facts(), .qs_buf = qs_b.facts(),
                .ks = ks_b.facts(), .vm = vm_f_fl.facts(), .out = fo_fl_mut_g.view.facts(),
            });
            const m_v = try qs.op_contract.validate(&attn.int8_attn.FLASH_INT8_CONTRACT, .metal, &m_facts, .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale = sc });
            const root = attn.graphs.graph_attn_flash_int8_d128_bf16.single;
            const pf: attn.AttnFlashInt8D128Params = .{ .H = 4, .KVH = 4, .LQ = 64, .L = 128, .scale_log2e = sc * std.math.log2e };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(m_v.ticket(), m_f_fl_pso);
            try enc.setTensorReadOnly(qi, comptime attn.common.bufSlot(root, "qi"));
            try enc.setTensorReadOnly(ki, comptime attn.common.bufSlot(root, "ki"));
            try enc.setTensorReadOnly(vi_fl, comptime attn.common.bufSlot(root, "vi"));
            try enc.setTensorReadOnly(qs_b, comptime attn.common.bufSlot(root, "qs"));
            try enc.setTensorReadOnly(ks_b, comptime attn.common.bufSlot(root, "ks"));
            try enc.setTensorReadOnly(vm_f_fl, comptime attn.common.bufSlot(root, "vm"));
            try enc.setTensor(fo_fl_mut_g.view, comptime attn.common.bufSlot(root, "out"));
            try enc.setValue(attn.AttnFlashInt8D128Params, &pf, comptime attn.common.paramsSlot(root));
            try enc.launchThreadgroups(m_v.ticket(), .{ 1, 4, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const k_f_fl = try harness.assertGuardedEqualAndUntouched(fo_fl_ok_g, fo_fl_mut_g, "flash_int8_floor_mut");
        try std.testing.expectEqual(@as(usize, 64 * 4), k_f_fl);
        std.debug.print("[pkg-a] 5. dit/int8_attn: ALL 12/12 quant + 4 pinned (tieBlocks+floor) + Rule-7 QSA + 2 vprep (max|v|+zero+subfloor) + 5 flash_int8 (incl vm=0 floor) 0-ULP PASS, 7 mutants killed (q={d}, v={d}, v_fl={d}, f={d}, f_fl={d}, div+floor)\n", .{ k_q, k_v, k_v_fl, k_f, k_f_fl });
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// 6. Canonical Microbench Per-Row Speed Gate (ALL 10 Package A Entry Points)
//    Delegates 100% of GPU timing, auto-batching, A-A noise checks, and same-
//    buffer 0-ULP parity to `-Dmicrobench=<dir>` via `gpu_gate_harness.zig`.
// ══════════════════════════════════════════════════════════════════════════════

test "gpu-pkg-a-attn-abba: standard per-row speed gate (all 10 entry points)" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const v1_hdr = try std.fmt.allocPrint(alloc, "{s}\n{s}\n", .{ v1_nax_tiles, v1_nax_attn });
    defer alloc.free(v1_hdr);

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    var gate: harness.SpeedGate = .{};
    const cfg: harness.GateConfig = .{};

    // 1. msv_nax_attn_dk_128: dk128/192 x wn1/2 at 512x1024 BF16 (H=32, HKV=4)
    const dense_shapes = [_]struct { label: []const u8, dk: u32, wn: u32, ql: u32, kl: u32 }{
        .{ .label = "nax_dense_dk128_wn1_512x1024", .dk = 128, .wn = 1, .ql = 512, .kl = 1024 },
        .{ .label = "nax_dense_dk128_wn2_512x1024", .dk = 128, .wn = 2, .ql = 512, .kl = 1024 },
        .{ .label = "nax_dense_dk192_wn1_512x1024", .dk = 192, .wn = 1, .ql = 512, .kl = 1024 },
        .{ .label = "nax_dense_dk192_wn2_512x1024", .dk = 192, .wn = 2, .ql = 512, .kl = 1024 },
    };
    for (dense_shapes) |ds| {
        try arena.reset();
        const h: u32 = 32;
        const hk: u32 = 4;
        const wm: u32 = 4 / ds.wn;
        const bq: u32 = 16 * wm;
        const nq = ds.ql / bq;
        const nk = ds.kl / 32;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ds.dk)));
        const q = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ds.ql), @intCast(ds.dk) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(ds.kl), @intCast(ds.dk) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(ds.kl), 128 }, .bfloat16);
        const sk = try arena.allocTensor(&.{1}, .bfloat16);
        const sti = try arena.allocTensor(&.{1}, .float32);
        const sto = try arena.allocTensor(&.{1}, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(ds.ql), @intCast(h), 128 }, .bfloat16);
        const pt = try arena.allocTensor(&.{16}, .int32);
        fillBf16(q.hostSlice(u16).?, 7001 + ds.dk + ds.wn, 0.5);
        fillBf16(k.hostSlice(u16).?, 7002 + ds.dk + ds.wn, 0.5);
        fillBf16(v.hostSlice(u16).?, 7003 + ds.dk + ds.wn, 0.5);
        @memcpy(pt.hostSlice(i32).?, &[_]i32{ 1, @intCast(h), @intCast(ds.dk), @intCast(ds.ql), @intCast(ds.kl), @intCast(h / hk), @bitCast(scale), @intCast(nq), @intCast(nk), @intCast(nq), @intCast(nk), 0, 0, @as(i32, @intCast(ds.kl)) - @as(i32, @intCast(ds.ql)), 0, @intCast(nk) });
        const ins_v1 = [_]qs.Tensor{ q, k, v, sk, sti, pt };
        const outs_v1 = [_]qs.Tensor{ out, sto };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } }, .{ .name = "WM", .value = .{ .int = @intCast(wm) } },
            .{ .name = "WN", .value = .{ .int = @intCast(ds.wn) } }, .{ .name = "WINDOW", .value = .{ .int = 0 } },
            .{ .name = "DK", .value = .{ .int = @intCast(ds.dk) } }, .{ .name = "ALIGN_Q", .value = .{ .bool_ = true } },
            .{ .name = "ALIGN_K", .value = .{ .bool_ = true } }, .{ .name = "HAS_SINKS", .value = .{ .bool_ = false } },
            .{ .name = "FIRST", .value = .{ .bool_ = true } }, .{ .name = "LAST", .value = .{ .bool_ = true } },
        };
        var v1c = try compileV1(alloc, &ctx, "msv_nax_attn_dk_128", &.{ "q", "k", "v", "sinks", "state", "params" }, &.{ "out", "state_out" }, v1_nax_entry, v1_hdr, &ins_v1, &outs_v1, &targs);
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
            bufs: attn.nax_attention.DenseNaxBuffers, meta: attn.nax_attention.DenseNaxMeta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void {
                try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 128, 1, 1 }, null);
            }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void {
                _ = try attn.nax_attention.encodeDenseNax(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta);
            }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ nq * 128, h, 1 },
            .bufs = .{ .q = q, .k = k, .v = v, .sinks = sk, .state_in = sti, .out = out, .state_out = sto },
            .meta = .{
                .B = 1, .H = h, .HKV = hk, .DK = ds.dk, .qL = ds.ql, .kL = ds.kl, .wn = ds.wn, .scale = scale, .window = 0,
                .kb_begin = 0, .kb_end = nk,
                .q_strides = .{ @intCast(h * ds.ql * ds.dk), @intCast(ds.ql * ds.dk), @intCast(ds.dk) },
                .k_strides = .{ @intCast(hk * ds.kl * ds.dk), @intCast(ds.kl * ds.dk), @intCast(ds.dk) },
                .v_strides = .{ @intCast(hk * ds.kl * 128), @intCast(ds.kl * 128), 128 },
                .o_strides = .{ @intCast(ds.ql * h * 128), 128, @intCast(h * 128) },
            },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, ds.label, u, U.runV1, U.runV2, &.{harness.parityBuffer("out", out)}, cfg);
    }

    // 2. msv_nax_attn_256_q8: 512x1024 BF16 (H=24, HKV=4)
    {
        try arena.reset();
        const h: u32 = 24;
        const hk: u32 = 4;
        const ql: u32 = 512;
        const kl: u32 = 1024;
        const nq = ql / 64;
        const nk = kl / 32;
        const scale: f32 = 1.0 / 16.0;
        const qd = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ql), 256 }, .bfloat16);
        const kd = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(kl), 256 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(kl), 256 }, .bfloat16);
        const qi = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ql), 256 }, .int8);
        const ki = try arena.allocTensor(&.{ 1, @intCast(hk), @intCast(kl), 256 }, .int8);
        const qs_b = try arena.allocTensor(&.{@intCast(h * nq)}, .float32);
        const ks_b = try arena.allocTensor(&.{@intCast(hk * nk)}, .float32);
        const sk = try arena.allocTensor(&.{1}, .bfloat16);
        const sti = try arena.allocTensor(&.{1}, .float32);
        const sto = try arena.allocTensor(&.{1}, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(h), 256 }, .bfloat16);
        const pt = try arena.allocTensor(&.{16}, .int32);
        fillBf16(v.hostSlice(u16).?, 7101, 0.5);
        fillI8(qi.hostSlice(i8).?, 7102);
        fillI8(ki.hostSlice(i8).?, 7103);
        fillF32Pos(qs_b.hostSlice(f32).?, 7104, 0.005, 0.02);
        fillF32Pos(ks_b.hostSlice(f32).?, 7105, 0.005, 0.02);
        @memcpy(pt.hostSlice(i32).?, &[_]i32{ 1, @intCast(h), 256, @intCast(ql), @intCast(kl), @intCast(h / hk), @bitCast(scale), @intCast(nq), @intCast(nk), @intCast(nq), @intCast(nk), 0, 0, @as(i32, @intCast(kl)) - @as(i32, @intCast(ql)), 0, @intCast(nk) });
        const ins_v1 = [_]qs.Tensor{ qd, kd, v, sk, sti, pt, qi, ki, qs_b, ks_b };
        const outs_v1 = [_]qs.Tensor{ out, sto };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } }, .{ .name = "WM", .value = .{ .int = 4 } },
            .{ .name = "ALIGN_Q", .value = .{ .bool_ = true } }, .{ .name = "ALIGN_K", .value = .{ .bool_ = true } },
        };
        var v1c = try compileV1(alloc, &ctx, "msv_nax_attn_256_q8", &.{ "q", "k", "v", "sinks", "state", "params", "qi", "ki", "qs", "ks" }, &.{ "out", "state_out" }, v1_nax_256q8_entry, v1_hdr, &ins_v1, &outs_v1, &targs);
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
            bufs: attn.nax_attention.DenseNax256Q8Buffers, meta: attn.nax_attention.DenseNax256Q8Meta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void {
                try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 256, 1, 1 }, null);
            }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void {
                _ = try attn.nax_attention.encodeDenseNax256Q8(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta);
            }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ nq * 256, h, 1 },
            .bufs = .{ .qi = qi, .ki = ki, .qs_buf = qs_b, .ks = ks_b, .v = v, .sinks = sk, .state_in = sti, .out = out, .state_out = sto },
            .meta = .{ .B = 1, .H = h, .HKV = hk, .qL = ql, .kL = kl, .scale = scale, .v_strides = .{ hk * kl * 256, kl * 256, 256 }, .o_strides = .{ ql * h * 256, 256, h * 256 } },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "nax_256q8_wm4_512x1024", u, U.runV1, U.runV2, &.{harness.parityBuffer("out", out)}, cfg);
    }

    // 3, 4, 5. msv_lane_attn_{partial,tail,merge} at H=24, HKV=4, W=16, L=4096
    {
        try arena.reset();
        const plan = try attn.lane_attn.LanePlan.init(24, 4, 16, 4096, 15);
        const q = try arena.allocTensor(&.{ 1, 24, 16, 256 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 4, 4096, 256 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 4, 4096, 256 }, .bfloat16);
        const paths_t = try arena.allocTensor(&.{@intCast(16 * plan.maxd)}, .int32);
        const depths_t = try arena.allocTensor(&.{16}, .int32);
        for (0..16) |r| {
            depths_t.hostSlice(i32).?[r] = @intCast(r);
            for (0..16) |i| paths_t.hostSlice(i32).?[r * 16 + i] = @intCast(i);
        }
        fillBf16(q.hostSlice(u16).?, 7201, 0.8);
        fillBf16(k.hostSlice(u16).?, 7202, 0.8);
        fillBf16(v.hostSlice(u16).?, 7203, 0.8);
        const sc_t = try arena.allocTensor(&.{1}, .float32);
        sc_t.hostSlice(f32).?[0] = 1.0 / 16.0;
        const da = try arena.allocTensor(&.{4}, .int32);
        @memcpy(da.hostSlice(i32).?, &[_]i32{ @intCast(plan.pt), @intCast(plan.ca), 16, @intCast(plan.sga) });
        const db = try arena.allocTensor(&.{6}, .int32);
        @memcpy(db.hostSlice(i32).?, &[_]i32{ @intCast(plan.p), @intCast(plan.pt), 16, @intCast(plan.ncb), @intCast(plan.ca), @intCast(plan.rp) });
        const pa_rows: usize = 4 * @as(usize, plan.ca) * plan.rp;
        const pb_rows: usize = 4 * @as(usize, plan.ncb) * 16 * 16;
        const poa = try arena.allocTensor(&.{@intCast(pa_rows * 256)}, .float32);
        const pma = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pla = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pob = try arena.allocTensor(&.{@intCast(pb_rows * 256)}, .float32);
        const pmb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const plb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const out = try arena.allocTensor(&.{ 1, 24, 16, 256 }, .bfloat16);
        const sh: i64 = 4096 * 256;

        // 3. lane_partial
        {
            const ins_v1 = [_]qs.Tensor{ q, k, v, sc_t, da };
            const outs_v1 = [_]qs.Tensor{ poa, pma, pla };
            var v1c = try compileV1(alloc, &ctx, "msv_lane_attn_partial", &.{ "Qp", "K", "V", "scale", "dims" }, &.{ "PO", "PM", "PL" }, v1_lane_partial, v1_mpp, &ins_v1, &outs_v1, &.{
                .{ .name = "G", .value = .{ .int = 6 } }, .{ .name = "D", .value = .{ .int = 256 } },
                .{ .name = "CK", .value = .{ .int = 512 } }, .{ .name = "TK", .value = .{ .int = 64 } }, .{ .name = "SG", .value = .{ .int = @intCast(plan.sg) } },
            });
            defer v1c.deinit(alloc);
            const U = struct {
                c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, tg: [3]u32,
                bufs: attn.lane_attn.LanePartialBuffers, meta: attn.lane_attn.LanePartialMeta,
                fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, u.tg, null); }
                fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.lane_attn.encodeLanePartial(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
            };
            const u: U = .{
                .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1,
                .grid = .{ 4 * 32 * plan.sg, plan.ca, (plan.sga + plan.sg - 1) / plan.sg }, .tg = .{ 32 * plan.sg, 1, 1 },
                .bufs = .{ .q = q, .k = k, .v = v, .po = poa, .pm = pma, .pl = pla },
                .meta = .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = sh, .k_ss = 256, .v_sh = sh, .v_ss = 256 },
            };
            _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "lane_partial_d256_w16_l4096", u, U.runV1, U.runV2, &.{
                harness.parityBuffer("poa", poa), harness.parityBuffer("pma", pma), harness.parityBuffer("pla", pla),
            }, cfg);
        }
        // 4. lane_tail
        {
            const ins_v1 = [_]qs.Tensor{ q, k, v, sc_t, db, paths_t, depths_t, poa, pma, pla };
            const outs_v1 = [_]qs.Tensor{ pob, pmb, plb };
            var v1c = try compileV1(alloc, &ctx, "msv_lane_attn_tail", &.{ "QB", "K", "V", "scale", "dims", "paths", "depths", "POA", "PMA", "PLA" }, &.{ "PO", "PM", "PL" }, v1_lane_tail, v1_mpp, &ins_v1, &outs_v1, &.{
                .{ .name = "G", .value = .{ .int = 6 } }, .{ .name = "D", .value = .{ .int = 256 } },
                .{ .name = "CK", .value = .{ .int = 512 } }, .{ .name = "TK", .value = .{ .int = 64 } },
                .{ .name = "MAXD", .value = .{ .int = @intCast(plan.maxd) } }, .{ .name = "TSG", .value = .{ .int = 4 } },
            });
            defer v1c.deinit(alloc);
            const U = struct {
                c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
                bufs: attn.lane_attn.LaneTailBuffers, meta: attn.lane_attn.LaneTailMeta,
                fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 128, 1, 1 }, null); }
                fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.lane_attn.encodeLaneTail(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
            };
            const u: U = .{
                .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ 4 * 128, plan.ncb, 16 },
                .bufs = .{ .q = q, .k = k, .v = v, .paths = paths_t, .depths = depths_t, .poa = poa, .pma = pma, .pla = pla, .po = pob, .pm = pmb, .pl = plb },
                .meta = .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = sh, .k_ss = 256, .v_sh = sh, .v_ss = 256 },
            };
            _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "lane_tail_d256_w16_l4096", u, U.runV1, U.runV2, &.{
                harness.parityBuffer("pob", pob), harness.parityBuffer("pmb", pmb), harness.parityBuffer("plb", plb),
            }, cfg);
        }
        // 5. lane_merge
        {
            const ins_v1 = [_]qs.Tensor{ poa, pma, pla, pob, pmb, plb, db };
            const outs_v1 = [_]qs.Tensor{out};
            var v1c = try compileV1(alloc, &ctx, "msv_lane_attn_merge", &.{ "POA", "PMA", "PLA", "POB", "PMB", "PLB", "dims" }, &.{"OUT"}, v1_lane_merge, v1_mpp, &ins_v1, &outs_v1, &.{
                .{ .name = "G", .value = .{ .int = 6 } }, .{ .name = "D", .value = .{ .int = 256 } },
                .{ .name = "CK", .value = .{ .int = 512 } }, .{ .name = "TK", .value = .{ .int = 64 } },
            });
            defer v1c.deinit(alloc);
            const U = struct {
                c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
                bufs: attn.lane_attn.LaneMergeBuffers, plan_v: attn.lane_attn.LanePlan,
                fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 32, 1, 1 }, null); }
                fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.lane_attn.encodeLaneMerge(u.c.dev, &u.c.pipelines, e, u.bufs, u.plan_v); }
            };
            const u: U = .{
                .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ 4 * 32, 16 * 6, 1 },
                .bufs = .{ .poa = poa, .pma = pma, .pla = pla, .pob = pob, .pmb = pmb, .plb = plb, .out = out }, .plan_v = plan,
            };
            _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "lane_merge_d256_w16_l4096", u, U.runV1, U.runV2, &.{harness.parityBuffer("out", out)}, cfg);
        }
    }

    // 6. msv_qkv_mpp: b8_m24 (Tk=2048, GS=64) & b4_m16 (Tk=3000, GS=32)
    const qkv_shapes = [_]struct { label: []const u8, hkv: u32, gqa: u32, tq: u32, tk: u32, bits: u8, gs: u32 }{
        .{ .label = "qkv_mpp_b8_m24_tk2048_gs64", .hkv = 4, .gqa = 6, .tq = 4, .tk = 2048, .bits = 8, .gs = 64 },
        .{ .label = "qkv_mpp_b4_m16_tk3000_gs32", .hkv = 8, .gqa = 2, .tq = 8, .tk = 3000, .bits = 4, .gs = 32 },
    };
    for (qkv_shapes) |qs_sh| {
        try arena.reset();
        const mpad = attn.qkv_mpp.paddedRows(qs_sh.gqa, qs_sh.tq);
        const nsplit = attn.qkv_mpp.splits(qs_sh.tk);
        const vpw: u32 = 32 / @as(u32, qs_sh.bits);
        const qw: u32 = 256 / vpw;
        const ng: u32 = 256 / qs_sh.gs;
        const q = try arena.allocTensor(&.{ @intCast(qs_sh.hkv), @intCast(mpad), 256 }, .bfloat16);
        const kq = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(qw) }, .uint32);
        const ksc = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(ng) }, .bfloat16);
        const kbi = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(ng) }, .bfloat16);
        const vq = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(qw) }, .uint32);
        const vsc = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(ng) }, .bfloat16);
        const vbi = try arena.allocTensor(&.{ 1, @intCast(qs_sh.hkv), @intCast(qs_sh.tk), @intCast(ng) }, .bfloat16);
        const scl = try arena.allocTensor(&.{1}, .float32);
        const tkt = try arena.allocTensor(&.{1}, .int32);
        scl.hostSlice(f32).?[0] = 1.0 / 16.0;
        tkt.hostSlice(i32).?[0] = @intCast(qs_sh.tk);
        const mo = try arena.allocTensor(&.{ @intCast(qs_sh.hkv), @intCast(nsplit), @intCast(mpad) }, .float32);
        const lo = try arena.allocTensor(&.{ @intCast(qs_sh.hkv), @intCast(nsplit), @intCast(mpad) }, .float32);
        const oo = try arena.allocTensor(&.{ @intCast(qs_sh.hkv), @intCast(nsplit), @intCast(mpad), 256 }, .float32);
        fillBf16(q.hostSlice(u16).?, 7301, 0.5);
        fillU32(kq.hostSlice(u32).?, 7302);
        fillBf16(ksc.hostSlice(u16).?, 7303, 0.05);
        fillBf16(kbi.hostSlice(u16).?, 7304, 0.05);
        fillU32(vq.hostSlice(u32).?, 7305);
        fillBf16(vsc.hostSlice(u16).?, 7306, 0.05);
        fillBf16(vbi.hostSlice(u16).?, 7307, 0.05);
        const ins_v1 = [_]qs.Tensor{ q, kq, ksc, kbi, vq, vsc, vbi, scl, tkt };
        const outs_v1 = [_]qs.Tensor{ mo, lo, oo };
        var v1c = try compileV1(alloc, &ctx, "msv_qkv_mpp", &.{ "q", "kq", "ksc", "kbi", "vq", "vsc", "vbi", "scl", "tk" }, &.{ "m_out", "l_out", "o_out" }, v1_qkv_mpp, v1_qsa_score_hdr, &ins_v1, &outs_v1, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } }, .{ .name = "BITS", .value = .{ .int = @intCast(qs_sh.bits) } },
            .{ .name = "GS", .value = .{ .int = @intCast(qs_sh.gs) } }, .{ .name = "DK", .value = .{ .int = 256 } },
            .{ .name = "GQA", .value = .{ .int = @intCast(qs_sh.gqa) } }, .{ .name = "TQ", .value = .{ .int = @intCast(qs_sh.tq) } },
            .{ .name = "MPAD", .value = .{ .int = @intCast(mpad) } },
        });
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
            bufs: attn.qkv_mpp.QkvMppBuffers, meta: attn.qkv_mpp.QkvMppMeta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 256, 1, 1 }, null); }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.qkv_mpp.encodeQkvMpp(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ 256, qs_sh.hkv, nsplit },
            .bufs = .{ .q = q, .kq = kq, .ksc = ksc, .kbi = kbi, .vq = vq, .vsc = vsc, .vbi = vbi, .m_out = mo, .l_out = lo, .o_out = oo },
            .meta = .{
                .h_kv = qs_sh.hkv, .gqa = qs_sh.gqa, .t_q = qs_sh.tq, .t_k = qs_sh.tk, .bits = qs_sh.bits, .gs = qs_sh.gs, .nsplit = nsplit, .scale = 1.0 / 16.0,
                .kq_sh = @intCast(@as(usize, qs_sh.tk) * qw), .kq_ss = @intCast(qw),
                .ks_sh = @intCast(@as(usize, qs_sh.tk) * ng), .ks_ss = @intCast(ng),
                .vq_sh = @intCast(@as(usize, qs_sh.tk) * qw), .vq_ss = @intCast(qw),
                .vs_sh = @intCast(@as(usize, qs_sh.tk) * ng), .vs_ss = @intCast(ng),
            },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, qs_sh.label, u, U.runV1, U.runV2, &.{
            harness.parityBuffer("m_out", mo), harness.parityBuffer("l_out", lo), harness.parityBuffer("o_out", oo),
        }, cfg);
    }

    // 7, 8. msv_int8_quant_rows_contig & msv_int8_quant_rows (strided uses genuine transposed [1,L,H,D] view)
    const q_bench = [_]struct { label: []const u8, kind: attn.int8_attn.QuantKind, h: u32, l: u32, contig: bool, eps: f32 }{
        .{ .label = "int8_quant_q1_d128_contig", .kind = .q1_d128, .h = 24, .l = 2048, .contig = true, .eps = 1e-20 },
        .{ .label = "int8_quant_k32_d128_mean_contig", .kind = .k32_d128_mean, .h = 24, .l = 2048, .contig = true, .eps = 1e-20 },
        .{ .label = "int8_quant_q64_d256_strided", .kind = .q64_d256, .h = 24, .l = 2048, .contig = false, .eps = 1e-6 },
    };
    for (q_bench) |qb| {
        try arena.reset();
        const d = qb.kind.headDim();
        const rows = qb.kind.rowsPerBlock();
        const nb = (qb.l + rows - 1) / rows;
        const blocks = qb.h * nb;
        const sg: u32 = if (qb.contig) 8 else 1;
        const divide = (qb.kind == .q1_d128 or qb.kind == .k32_d128_mean);
        const x = if (!qb.contig) blk: {
            const raw = try arena.allocTensor(&.{ 1, @intCast(qb.l), @intCast(qb.h), @intCast(d) }, .bfloat16);
            fillBf16(raw.hostSlice(u16).?, 7401, 1.0);
            break :blk makeStridedView4(
                raw,
                .{ 1, @intCast(qb.h), @intCast(qb.l), @intCast(d) },
                .{ @intCast(@as(usize, qb.l) * qb.h * d), @intCast(d), @intCast(@as(usize, qb.h) * d), 1 },
            );
        } else blk: {
            const raw = try arena.allocTensor(&.{ 1, @intCast(qb.h), @intCast(qb.l), @intCast(d) }, .bfloat16);
            fillBf16(raw.hostSlice(u16).?, 7401, 1.0);
            break :blk raw;
        };
        const mean = try arena.allocTensor(&.{ 1, @intCast(qb.h), 1, @intCast(d) }, .bfloat16);
        const eps_t = try allocScalarF32(&arena, qb.eps);
        const qo = try arena.allocTensor(&.{ 1, @intCast(qb.h), @intCast(qb.l), @intCast(d) }, .int8);
        const so = try arena.allocTensor(&.{@intCast(blocks)}, .float32);
        fillBf16(mean.hostSlice(u16).?, 7402, 0.5);
        const ins_v1 = [_]qs.Tensor{ x, if (qb.kind.hasMean()) mean else x, eps_t };
        const outs_v1 = [_]qs.Tensor{ qo, so };
        const name = if (qb.contig) "msv_int8_quant_rows_contig" else "msv_int8_quant_rows";
        var v1c = try compileV1(alloc, &ctx, name, &.{ "x", "mean", "eps" }, &.{ "q", "scales" }, v1_i8_quant, "", &ins_v1, &outs_v1, &.{
            .{ .name = "SG", .value = .{ .int = @intCast(sg) } }, .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "D", .value = .{ .int = @intCast(d) } }, .{ .name = "ROWS", .value = .{ .int = @intCast(rows) } },
            .{ .name = "HAS_MEAN", .value = .{ .bool_ = qb.kind.hasMean() } }, .{ .name = "DIVIDE", .value = .{ .bool_ = divide } },
            .{ .name = "CONTIG", .value = .{ .bool_ = qb.contig } },
        });
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32, tg: [3]u32,
            bufs: attn.int8_attn.Int8QuantBuffers, meta: attn.int8_attn.Int8QuantMeta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, u.tg, null); }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.int8_attn.encodeInt8Quant(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1,
            .grid = .{ ((blocks + sg - 1) / sg) * 32 * sg, 1, 1 }, .tg = .{ 32 * sg, 1, 1 },
            .bufs = .{ .x = x, .mean = if (qb.kind.hasMean()) mean else x, .q = qo, .scales = so },
            .meta = .{ .kind = qb.kind, .B = 1, .H = qb.h, .L = qb.l, .contig = qb.contig, .eps = qb.eps, .strides = .{ x.strides[0], x.strides[1], x.strides[2], x.strides[3] } },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, qb.label, u, U.runV1, U.runV2, &.{
            harness.parityBuffer("q", qo), harness.parityBuffer("scales", so),
        }, cfg);
    }

    // 9. msv_i8attn_vprep: KVH=24, L=2048 BF16
    {
        try arena.reset();
        const kvh: u32 = 24;
        const l: u32 = 2048;
        const v = try arena.allocTensor(&.{ 1, @intCast(kvh), @intCast(l), 128 }, .bfloat16);
        const vm = try arena.allocTensor(&.{ @intCast(kvh), 128 }, .float32);
        const vi = try arena.allocTensor(&.{ @intCast(kvh), @intCast(l), 128 }, .int8);
        fillBf16(v.hostSlice(u16).?, 7501, 1.0);
        fillF32Pos(vm.hostSlice(f32).?, 7502, 0.5, 2.0);
        const ins_v1 = [_]qs.Tensor{ v, vm };
        const outs_v1 = [_]qs.Tensor{vi};
        var v1c = try compileV1(alloc, &ctx, "msv_i8attn_vprep", &.{ "v", "vm" }, &.{"vi"}, v1_i8_vprep, "", &ins_v1, &outs_v1, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }});
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
            bufs: attn.int8_attn.Int8VprepBuffers, meta: attn.int8_attn.Int8VprepMeta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 256, 1, 1 }, null); }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.int8_attn.encodeInt8Vprep(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ 256 * ((kvh * l + 7) / 8), 1, 1 },
            .bufs = .{ .v = v, .vm = vm, .vi = vi }, .meta = .{ .kvh = kvh, .L = l },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "int8_vprep_d128_kvh24_l2048", u, U.runV1, U.runV2, &.{harness.parityBuffer("vi", vi)}, cfg);
    }

    // 10. msv_i8attn: H=24, KVH=24, LQ=2048, L=2048 BF16
    {
        try arena.reset();
        const h: u32 = 24;
        const l: u32 = 2048;
        const nb = l / 32;
        const qi = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(l), 128 }, .int8);
        const ki = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(l), 128 }, .int8);
        const vi = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(l), 128 }, .int8);
        const qs_b = try arena.allocTensor(&.{@intCast(h * l)}, .float32);
        const ks_b = try arena.allocTensor(&.{@intCast(h * nb)}, .float32);
        const vm = try arena.allocTensor(&.{ @intCast(h), 128 }, .float32);
        const scale: f32 = 1.0 / @sqrt(128.0);
        const sc_t = try allocScalarF32(&arena, scale * std.math.log2e);
        const out = try arena.allocTensor(&.{ @intCast(l), @intCast(h * 128) }, .bfloat16);
        fillI8(qi.hostSlice(i8).?, 7601);
        fillI8(ki.hostSlice(i8).?, 7602);
        fillI8(vi.hostSlice(i8).?, 7603);
        fillF32Pos(qs_b.hostSlice(f32).?, 7604, 0.005, 0.02);
        fillF32Pos(ks_b.hostSlice(f32).?, 7605, 0.005, 0.02);
        fillF32Pos(vm.hostSlice(f32).?, 7606, 0.5, 2.0);
        const ins_v1 = [_]qs.Tensor{ qi, qs_b, ki, ks_b, vi, vm, sc_t };
        const outs_v1 = [_]qs.Tensor{out};
        var v1c = try compileV1(alloc, &ctx, "msv_i8attn", &.{ "qi", "qs", "ki", "ks", "vi", "vm", "scale" }, &.{"o"}, v1_i8_attn, v1_mpp, &ins_v1, &outs_v1, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }});
        defer v1c.deinit(alloc);
        const U = struct {
            c: *qs.Context, v1: *const V1Compiled, ins: []const qs.Tensor, outs: []const qs.Tensor, grid: [3]u32,
            bufs: attn.int8_attn.FlashInt8Buffers, meta: attn.int8_attn.FlashInt8Meta,
            fn runV1(u: @This(), e: *qs.Encoder) anyerror!void { try qmlx.custom_kernel.dispatchPsoRw(u.c.dev, &u.c.pipelines, e, u.v1.pso, u.v1.gen.shape_infos, u.ins, u.outs, u.grid, .{ 128, 1, 1 }, null); }
            fn runV2(u: @This(), e: *qs.Encoder) anyerror!void { _ = try attn.int8_attn.encodeFlashInt8D128(u.c.dev, &u.c.pipelines, e, u.bufs, u.meta); }
        };
        const u: U = .{
            .c = &ctx, .v1 = &v1c, .ins = &ins_v1, .outs = &outs_v1, .grid = .{ (l / 64) * 128, h, 1 },
            .bufs = .{ .qi = qi, .ki = ki, .vi = vi, .qs_buf = qs_b, .ks = ks_b, .vm = vm, .out = out },
            .meta = .{ .H = h, .KVH = h, .LQ = l, .L = l, .scale = scale },
        };
        _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, "flash_int8_d128_h24_l2048", u, U.runV1, U.runV2, &.{harness.parityBuffer("out", out)}, cfg);
    }

    try gate.finish(15, "PKG-A-ATTN-15ROW");
    try harness.doneSpeedGate();
    speed_done = true;
}
