// SPDX-License-Identifier: Apache-2.0
//! Package D GPU 0-ULP Parity, Compiled Mutant, and Paired A/B/B/A Speed Gate
//! for all 29 legacy plugin rows (17 HC + 6 QSA + 6 MoE) against verbatim v1 Metal sources.
//!
//! Coverage:
//!   - HC (17 rows):
//!       L280/L281/L282 (+ no-write/no-inj): `encodeHcSmallMNormQuant` vs `HC_MODE 21`
//!       L268/L269/L307:                     `encodeHcSmallMDownSplitKF16` vs `HC_MODE 22 PART_F16=1`
//!       L283/L245:                          `encodeHcSmallMSiluQuantRfF16` vs `HC_MODE 23 PART_F16=1`
//!       L749/L346/L196/L144:                `encodeHcNormRotDown` vs `HC_MODE 8`
//!       L225/L205/L61/L44:                  `encodeHcSiluRotUpMix2` vs `HC_MODE 3 HC_SUM_PARTIALS=1`
//!       L270 (Rule-7 0-ULP proof):          `encodeHcUpMixPrefillFromH` vs `HC_MODE 6 FROM_H=1 HC6_DB_MT1=1`
//!   - QSA (6 rows):
//!       L222: `encodeAttnPrefillQkvPrepBf16` (contiguous + strided) vs `QSA_KERNEL 26 K26_QUANT_Q=0`
//!       L353: `encodeSmallSParts` vs `QSA_KERNEL 9` (`NSG=1, BK=16, NSPLIT=16`)
//!       L275: `encodeTreeDecodeParts` (tree `nb_blk_limit=0/>0` + linear) vs `QSA_KERNEL 16`
//!       L351: `encodeSelectSplitLocal` (ties, `-inf`, `NaN`, `nvalid<=512`) vs `QSA_KERNEL 3`
//!       L352: `encodeSelectSplitMerge` (chained from L351) vs `QSA_KERNEL 4`
//!       L760: `encodeDenseCausalNaxI8Paired` (even & odd `qL`, `offset>0`) vs `QSA_KERNEL 27`
//!   - MoE (6 rows):
//!       L366: `encodeMoeAddSharedGate` vs `FUSED_MOE_MODE 14`
//!       L368: `encodeMoeGatherX` vs `FUSED_MOE_MODE 19`
//!       L370: `encodeMoeSwigluQuant` vs `FUSED_MOE_MODE 3`
//!       L367: `encodeMoeCoopStage1PreB256` vs `FUSED_MOE_MODE 20` (`HALF_REG=1`)
//!       L277: `encodeHint4lMoeRegdirectS1` vs `HINT4_MOE_MODE 36`
//!       L278: `encodeHint4lMoeRegdirectS2` vs `HINT4_MOE_MODE 37`
//!   - Compiled GPU mutants across HC, QSA, and MoE (swapped slot, dropped last row, core math)
//!     verified via `harness.runGpuMutantSuite` with dual-sentinel positive controls.
//!   - Paired A/B/B/A speed gate across all 29 rows via `harness.SpeedGateTracker`.
//!   - Zero `SkipZigTest`, zero `catch {}`, zero early returns.

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const qsa = @import("turbonax_qsa");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const sign_lut = @import("sign_lut");

const v1_hc_src = @embedFile("v1_hc_metal");
const v1_qsa_src = @embedFile("v1_qsa_metal");
const v1_hint8_moe_fused_src = @embedFile("v1_hint8_moe_fused_metal");
const v1_hint4l_moe_src = @embedFile("v1_hint4l_moe_metal");
const v1_mpp_src = @embedFile("v1_mpp_metal");

const HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

fn buildH4lPairLutHeader(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "constant ushort HINT4_LUT_G16_PAIR[4096] __attribute__((aligned(16))) = {\n");
    var buf: [32]u8 = undefined;
    for (0..16) |lvl| {
        for (0..16) |hi| {
            for (0..16) |lo| {
                const b_lo: u8 = @bitCast(HINT4_LUT_G16[lvl][lo]);
                const b_hi: u8 = @bitCast(HINT4_LUT_G16[lvl][hi]);
                const val: u16 = (@as(u16, b_hi) << 8) | @as(u16, b_lo);
                const s = std.fmt.bufPrint(&buf, "0x{x:0>4}u,", .{val}) catch unreachable;
                try out.appendSlice(allocator, s);
            }
            try out.append(allocator, '\n');
        }
    }
    try out.appendSlice(allocator,
        \\};
        \\inline uint h4_decode4_pair(uint m4_off, uint w16) {
        \\  return uint(HINT4_LUT_G16_PAIR[m4_off | (w16 & 0xFFu)])
        \\       | (uint(HINT4_LUT_G16_PAIR[m4_off | ((w16 >> 8) & 0xFFu)]) << 16);
        \\}
        \\
    );
    return out.toOwnedSlice(allocator);
}

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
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
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    targs: []const qs.custom_kernel.TemplateBinding,
) !V1Compiled {
    const desc: qs.custom_kernel.KernelDesc = .{
        .name = name,
        .input_names = in_names,
        .output_names = out_names,
        .source = source,
        .header = header,
        .atomic_outputs = false,
        .math_mode = .mlx_safe,
    };
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = .mlx_safe,
    });
    return .{ .gen = gen, .pso = pso };
}

fn dispatchV1Once(
    ctx: *qs.Context,
    v1: *const V1Compiled,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, &enc, v1.pso, v1.gen.shape_infos, ins, outs, grid_threads, tg_threads, null);
    enc.end();
    _ = try cb.commitAndWait();
}

const AbbaTiming = struct { v1_us: f64, v2_us: f64 };

fn timePairedAbba(
    ctx: *qs.Context,
    v1_ctx: anytype,
    comptime runV1: fn (*qs.Context, *qs.Encoder, @TypeOf(v1_ctx)) anyerror!void,
    v2_ctx: anytype,
    comptime runV2: fn (*qs.Context, *qs.Encoder, @TypeOf(v2_ctx)) anyerror!void,
) !AbbaTiming {
    const reps: usize = 8;
    for (0..harness.ABBA_WARMUP) |_| {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try runV1(ctx, &enc, v1_ctx);
        try runV2(ctx, &enc, v2_ctx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    var v1_samples: [harness.ABBA_ROUNDS * 2]f64 = undefined;
    var v2_samples: [harness.ABBA_ROUNDS * 2]f64 = undefined;
    var n1: usize = 0;
    var n2: usize = 0;

    for (0..harness.ABBA_ROUNDS) |_| {
        inline for (.{ 0, 1, 1, 0 }) |arm| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..reps) |_| {
                if (arm == 0) try runV1(ctx, &enc, v1_ctx) else try runV2(ctx, &enc, v2_ctx);
            }
            enc.end();
            const t = try cb.commitAndWait();
            const per_us = (t.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(reps));
            if (arm == 0) {
                v1_samples[n1] = per_us;
                n1 += 1;
            } else {
                v2_samples[n2] = per_us;
                n2 += 1;
            }
        }
    }
    return .{
        .v1_us = harness.medianUs(v1_samples[0..n1]),
        .v2_us = harness.medianUs(v2_samples[0..n2]),
    };
}

fn fillBf16(t: qs.Tensor, rnd: std.Random, scale: f32) void {
    for (t.hostSlice(u16).?) |*x| {
        const v = (rnd.float(f32) * 2.0 - 1.0) * scale;
        x.* = harness.f32ToBf16Bits(v);
    }
}

fn fillF16(t: qs.Tensor, rnd: std.Random, scale: f32) void {
    for (t.hostSlice(u16).?) |*x| {
        const v: f16 = @floatCast((rnd.float(f32) * 2.0 - 1.0) * scale);
        x.* = @bitCast(v);
    }
}

fn fillF32(t: qs.Tensor, rnd: std.Random, lo: f32, hi: f32) void {
    for (t.hostSlice(f32).?) |*x| {
        x.* = lo + rnd.float(f32) * (hi - lo);
    }
}

fn fillI8(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(i8).?) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, 255));
        x.* = @intCast(v - 127);
    }
}

fn fillU8(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(u8).?) |*x| x.* = rnd.int(u8);
}

fn fillU64(t: qs.Tensor, rnd: std.Random) void {
    for (t.hostSlice(u64).?) |*x| x.* = rnd.int(u64);
}

fn makeI32Params(arena: *qs.Arena, vals: []const i32) !qs.Tensor {
    const t = try arena.allocTensor(&.{@intCast(vals.len)}, .int32);
    @memcpy(t.hostSlice(i32).?, vals);
    return t;
}

const V1DispatchCtx = struct {
    v1: *const V1Compiled,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid: [3]u32,
    tg: [3]u32,
};

fn v1DispatchCb(ctx: *qs.Context, enc: *qs.Encoder, d: V1DispatchCtx) !void {
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, d.v1.pso, d.v1.gen.shape_infos, d.ins, d.outs, d.grid, d.tg, null);
}

// ============================================================================
// SECTION 1: HC 17 LEGACY PLUGIN ROWS
// ============================================================================

fn runHcSmallMNormQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    with_write: bool,
    with_inj: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hc_c: u32 = 4;
    const hid: u32 = 2048;
    const k_tot: u32 = hc_c * hid;
    const h_in = try arena.allocTensor(&.{ @intCast(m_rows), hc_c, hid }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ hc_c, hid }, .bfloat16);
    const inj_w: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ k_tot, hc_c }, .bfloat16) else null;
    const prev_out: ?qs.Tensor = if (with_write) try arena.allocTensor(&.{ @intCast(m_rows), hid }, .bfloat16) else null;
    const prev_inj: ?qs.Tensor = if (with_write) try arena.allocTensor(&.{ @intCast(m_rows), hc_c }, .bfloat16) else null;
    fillBf16(h_in, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    if (inj_w) |t| fillBf16(t, rnd, 0.4);
    if (prev_out) |t| fillBf16(t, rnd, 1.0);
    if (prev_inj) |t| fillBf16(t, rnd, 0.5);

    const h_next_v1 = if (with_write) try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), hc_c, hid }, .bfloat16, false) else null;
    const h_next_v2 = if (with_write) try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), hc_c, hid }, .bfloat16, true) else null;
    const inv_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), hc_c }, .float32, false);
    const inv_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), hc_c }, .float32, true);
    const xq_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), k_tot }, .int8, false);
    const xq_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), k_tot }, .int8, true);
    const xs_v1 = try harness.allocGuardedTensor(arena, &.{ k_tot / 256, @intCast(m_rows) }, .float32, false);
    const xs_v2 = try harness.allocGuardedTensor(arena, &.{ k_tot / 256, @intCast(m_rows) }, .float32, true);
    const injp_v1 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ hc_c, @intCast(m_rows), hc_c }, .float32, false) else null;
    const injp_v2 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ hc_c, @intCast(m_rows), hc_c }, .float32, true) else null;

    const spec: hc.legacy_hc.HcSmallMNormQuantSpec = .{
        .h_in = h_in,
        .norm_w = norm_w,
        .inj_w = inj_w,
        .prev_out = prev_out,
        .prev_inj = prev_inj,
        .h_next = if (h_next_v2) |g| g.view else null,
        .inv_rms = inv_v2.view,
        .xq = xq_v2.view,
        .xs = xs_v2.view,
        .inj_part = if (injp_v2) |g| g.view else null,
    };

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMNormQuant(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const mode_idx: usize = (@as(usize, @intFromBool(with_write)) << 1) | @as(usize, @intFromBool(with_inj));
    const v1_names = [4][]const u8{
        "tnx_hc_smallm_norm_quant",
        "tnx_hc_smallm_norm_quant_inj",
        "tnx_hc_smallm_norm_quant_write",
        "tnx_hc_smallm_norm_quant_write_inj",
    };
    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 21\n#define HC_WITH_WRITE {d}\n#define HC_WITH_INJ_OUT {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_write), @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    var in_names_buf: [5][]const u8 = undefined;
    var ins_buf: [5]qs.Tensor = undefined;
    var n_in: usize = 0;
    in_names_buf[n_in] = "h_in";
    ins_buf[n_in] = h_in;
    n_in += 1;
    in_names_buf[n_in] = "norm_w";
    ins_buf[n_in] = norm_w;
    n_in += 1;
    if (with_inj) {
        in_names_buf[n_in] = "inj_w";
        ins_buf[n_in] = inj_w.?;
        n_in += 1;
    }
    if (with_write) {
        in_names_buf[n_in] = "prev_out";
        ins_buf[n_in] = prev_out.?;
        n_in += 1;
        in_names_buf[n_in] = "prev_inj";
        ins_buf[n_in] = prev_inj.?;
        n_in += 1;
    }

    var out_names_buf: [5][]const u8 = undefined;
    var outs_buf: [5]qs.Tensor = undefined;
    var n_out: usize = 0;
    if (with_write) {
        out_names_buf[n_out] = "h_next";
        outs_buf[n_out] = h_next_v1.?.view;
        n_out += 1;
    }
    out_names_buf[n_out] = "inv_rms";
    outs_buf[n_out] = inv_v1.view;
    n_out += 1;
    out_names_buf[n_out] = "xq";
    outs_buf[n_out] = xq_v1.view;
    n_out += 1;
    out_names_buf[n_out] = "xs";
    outs_buf[n_out] = xs_v1.view;
    n_out += 1;
    if (with_inj) {
        out_names_buf[n_out] = "inj_part";
        outs_buf[n_out] = injp_v1.?.view;
        n_out += 1;
    }

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "EPS_BITS", .value = .{ .int = 897988541 } },
    };
    var v1 = try compileV1(allocator, ctx, v1_names[mode_idx], in_names_buf[0..n_in], out_names_buf[0..n_out], v1_hc_src, hdr, ins_buf[0..n_in], outs_buf[0..n_out], &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ hc_c * 256, m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins_buf[0..n_in], outs_buf[0..n_out], grid, tg);

    if (with_write) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(h_next_v1.?, h_next_v2.?, "hc21.h_next"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inv_v1, inv_v2, "hc21.inv_rms"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xq_v1, xq_v2, "hc21.xq"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xs_v1, xs_v2, "hc21.xs"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(injp_v1.?, injp_v2.?, "hc21.inj_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins_buf[0..n_in], .outs = outs_buf[0..n_out], .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMNormQuantSpec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSmallMDownSplitK(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    split_k: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_tot: u32 = 8192;
    const n_down: u32 = 256;
    const xq = try arena.allocTensor(&.{ @intCast(m_rows), k_tot }, .int8);
    const xs = try arena.allocTensor(&.{ k_tot / 256, @intCast(m_rows) }, .float32);
    const down_q = try arena.allocTensor(&.{ n_down, k_tot }, .int8);
    const down_s = try arena.allocTensor(&.{ k_tot / 256, n_down }, .float32);
    fillI8(xq, rnd);
    fillF32(xs, rnd, 0.01, 0.25);
    fillI8(down_q, rnd);
    fillF32(down_s, rnd, 0.01, 0.25);

    const dp_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(split_k), @intCast(m_rows), n_down }, .float16, false);
    const dp_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(split_k), @intCast(m_rows), n_down }, .float16, true);
    const spec: hc.legacy_hc.HcSmallMDownSplitKF16Spec = .{
        .xq = xq,
        .xs = xs,
        .down_q = down_q,
        .down_s = down_s,
        .down_part = dp_v2.view,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMDownSplitKF16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HC_MODE 22\n#define PART_F16 1\n", .{v1_mpp_src});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, xs, down_q, down_s };
    const outs = [_]qs.Tensor{dp_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 8192 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
        .{ .name = "BN", .value = .{ .int = 32 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "SPLIT_K", .value = .{ .int = @intCast(split_k) } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_hc_smallm_down_splitk_f16", &.{ "xq", "xs", "down_q", "down_s" }, &.{"down_part"}, v1_hc_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ (n_down / 32) * 128, (m_rows + bm - 1) / bm, split_k };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(dp_v1, dp_v2, "hc22.down_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMDownSplitKF16Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMDownSplitKF16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSmallMSiluQuantRf(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    split_k: u32,
    with_inj: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const down_part = try arena.allocTensor(&.{ @intCast(split_k), @intCast(m_rows), 256 }, .float16);
    const inj_part: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ 4, @intCast(m_rows), 4 }, .float32) else null;
    fillF16(down_part, rnd, 0.5);
    if (inj_part) |t| fillF32(t, rnd, -1.5, 1.5);

    const aq_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 256 }, .int8, false);
    const aq_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 256 }, .int8, true);
    const as_v1 = try harness.allocGuardedTensor(arena, &.{@intCast(m_rows)}, .float32, false);
    const as_v2 = try harness.allocGuardedTensor(arena, &.{@intCast(m_rows)}, .float32, true);
    const inj_v1 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, false) else null;
    const inj_v2 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, true) else null;

    const spec: hc.legacy_hc.HcSmallMSiluQuantRfF16Spec = .{
        .down_part = down_part,
        .inj_part = inj_part,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
        .inj = if (inj_v2) |g| g.view else null,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 23\n#define HC_WITH_INJ_PART {d}\n#define PART_F16 1\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{down_part};
    const ins_1 = [_]qs.Tensor{ down_part, inj_part orelse down_part };
    const outs_0 = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const outs_1 = [_]qs.Tensor{ aq_v1.view, as_v1.view, if (inj_v1) |g| g.view else as_v1.view };
    const ins: []const qs.Tensor = if (with_inj) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_inj) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_inj) &.{ "down_part", "inj_part" } else &.{"down_part"};
    const out_names: []const []const u8 = if (with_inj) &.{ "act_q", "act_s", "inj" } else &.{ "act_q", "act_s" };
    const kname = if (with_inj) "tnx_hc_smallm_silu_quant_rf_inj_f16" else "tnx_hc_smallm_silu_quant_rf_f16";

    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &.{});
    defer v1.deinit(allocator);

    const grid = [3]u32{ m_rows * 32, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "hc23.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "hc23.act_s"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inj_v1.?, inj_v2.?, "hc23.inj"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSmallMSiluQuantRfF16Spec) !void {
            _ = try hc.legacy_hc.encodeHcSmallMSiluQuantRfF16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcNormRotDown(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    with_write: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const h_in = try arena.allocTensor(&.{ @intCast(m_rows), 4, 2048 }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const down_q = try arena.allocTensor(&.{ 256, 8192 }, .int8);
    const down_s = try arena.allocTensor(&.{ 32, 256 }, .float32);
    const inj_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
    const prev_out: ?qs.Tensor = if (with_write) try arena.allocTensor(&.{ @intCast(m_rows), 2048 }, .bfloat16) else null;
    const prev_inj: ?qs.Tensor = if (with_write) try arena.allocTensor(&.{ @intCast(m_rows), 4 }, .bfloat16) else null;
    fillBf16(h_in, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    fillI8(down_q, rnd);
    fillF32(down_s, rnd, 0.01, 0.25);
    fillBf16(inj_w, rnd, 0.4);
    if (prev_out) |t| fillBf16(t, rnd, 1.0);
    if (prev_inj) |t| fillBf16(t, rnd, 0.5);

    const h_next_v1 = if (with_write) try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, false) else null;
    const h_next_v2 = if (with_write) try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, true) else null;
    const n4_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, false);
    const n4_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 2048 }, .bfloat16, true);
    const dp_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 256 }, .float32, false);
    const dp_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 256 }, .float32, true);
    const ip_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 4 }, .float32, false);
    const ip_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), 4, 4 }, .float32, true);

    const spec: hc.legacy_hc.HcNormRotDownSpec = .{
        .h_in = h_in,
        .norm_w = norm_w,
        .down_q = down_q,
        .down_s = down_s,
        .inj_w = inj_w,
        .prev_out = prev_out,
        .prev_inj = prev_inj,
        .h_next = if (h_next_v2) |g| g.view else null,
        .n4 = n4_v2.view,
        .down_part = dp_v2.view,
        .inj_part = ip_v2.view,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcNormRotDown(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 8\n#define HC_WITH_WRITE {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_write) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{ h_in, norm_w, down_q, down_s, inj_w };
    const ins_1 = [_]qs.Tensor{ h_in, norm_w, down_q, down_s, inj_w, prev_out orelse h_in, prev_inj orelse h_in };
    const outs_0 = [_]qs.Tensor{ n4_v1.view, dp_v1.view, ip_v1.view };
    const outs_1 = [_]qs.Tensor{ if (h_next_v1) |g| g.view else n4_v1.view, n4_v1.view, dp_v1.view, ip_v1.view };
    const ins: []const qs.Tensor = if (with_write) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_write) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_write) &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w", "prev_out", "prev_inj" } else &.{ "h_in", "norm_w", "down_q", "down_s", "inj_w" };
    const out_names: []const []const u8 = if (with_write) &.{ "h_next", "n4", "down_part", "inj_part" } else &.{ "n4", "down_part", "inj_part" };
    const kname = if (with_write) "tnx_hc_norm_rot_down_write" else "tnx_hc_norm_rot_down";

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "N_DOWN", .value = .{ .int = 256 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
        .{ .name = "ROWS_SG", .value = .{ .int = 2 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "KSPLIT", .value = .{ .int = 1 } },
        .{ .name = "EPS_BITS", .value = .{ .int = 897988541 } },
        .{ .name = "WITH_INJ", .value = .{ .int = 1 } },
        .{ .name = "DEC_V2", .value = .{ .int = 1 } },
        .{ .name = "L1_V3", .value = .{ .int = 0 } },
        .{ .name = "L1_NTG", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &targs);
    defer v1.deinit(allocator);

    // total_tgs = HC * (N_DOWN / (NSG * ROWS_SG) + 1) = 4 * 33 = 132; nt = NSG * 32 = 128
    const grid = [3]u32{ 132 * 128, (m_rows + bm - 1) / bm, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);

    if (with_write) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(h_next_v1.?, h_next_v2.?, "hc8.h_next"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(n4_v1, n4_v2, "hc8.n4"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(dp_v1, dp_v2, "hc8.down_part"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ip_v1, ip_v2, "hc8.inj_part"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcNormRotDownSpec) !void {
            _ = try hc.legacy_hc.encodeHcNormRotDown(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcSiluRotUpMix2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    bm: u32,
    with_inj: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const down_part = try arena.allocTensor(&.{ @intCast(m_rows), 4, 256 }, .float32);
    const up_q = try arena.allocTensor(&.{ 8192, 256 }, .int8);
    const up_s = try arena.allocTensor(&.{8192}, .float32);
    const n4 = try arena.allocTensor(&.{ @intCast(m_rows), 4, 2048 }, .bfloat16);
    const inj_part: ?qs.Tensor = if (with_inj) try arena.allocTensor(&.{ @intCast(m_rows), 4, 4 }, .float32) else null;
    fillF32(down_part, rnd, -1.0, 1.0);
    fillI8(up_q, rnd);
    fillF32(up_s, rnd, 0.01, 0.25);
    fillBf16(n4, rnd, 1.5);
    if (inj_part) |t| fillF32(t, rnd, -1.0, 1.0);

    const mix_v1 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, false);
    const mix_v2 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, true);
    const inj_v1 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, false) else null;
    const inj_v2 = if (with_inj) try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 4, 1 }, .bfloat16, true) else null;

    const spec: hc.legacy_hc.HcSiluRotUpMix2Spec = .{
        .down_part = down_part,
        .up_q = up_q,
        .up_s = up_s,
        .n4 = n4,
        .inj_part = inj_part,
        .mixed = mix_v2.view,
        .inj = if (inj_v2) |g| g.view else null,
        .bm = bm,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.legacy_hc.encodeHcSiluRotUpMix2(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(
        allocator,
        "{s}\n#define HC_MODE 3\n#define HC_SUM_PARTIALS 1\n#define HC_WITH_INJ_REDUCE {d}\n",
        .{ sign_lut.SIGN_LUT_HEADER, @intFromBool(with_inj) },
    );
    defer allocator.free(hdr);

    const ins_0 = [_]qs.Tensor{ down_part, up_q, up_s, n4 };
    const ins_1 = [_]qs.Tensor{ down_part, up_q, up_s, n4, inj_part orelse down_part };
    const outs_0 = [_]qs.Tensor{mix_v1.view};
    const outs_1 = [_]qs.Tensor{ mix_v1.view, if (inj_v1) |g| g.view else mix_v1.view };
    const ins: []const qs.Tensor = if (with_inj) &ins_1 else &ins_0;
    const outs: []const qs.Tensor = if (with_inj) &outs_1 else &outs_0;
    const in_names: []const []const u8 = if (with_inj) &.{ "down_part", "up_q", "up_s", "n4", "inj_part" } else &.{ "down_part", "up_q", "up_s", "n4" };
    const out_names: []const []const u8 = if (with_inj) &.{ "mixed", "inj" } else &.{"mixed"};
    const kname = if (with_inj) "tnx_hc_silu_rot_up_mix2_inj" else "tnx_hc_silu_rot_up_mix2";

    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "UP_VEC", .value = .{ .int = 1 } },
        .{ .name = "UP_JHS", .value = .{ .int = 1 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "COL_SG", .value = .{ .int = 1 } },
        .{ .name = "DEC_V2", .value = .{ .int = 1 } },
        .{ .name = "L2_NTG", .value = .{ .int = 0 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
    };
    var v1 = try compileV1(allocator, ctx, kname, in_names, out_names, v1_hc_src, hdr, ins, outs, &targs);
    defer v1.deinit(allocator);

    // n_groups = 2048 / (8 * 1) = 256, nt = 8 * 32 = 256
    const grid = [3]u32{ 256 * 256, (m_rows + bm - 1) / bm, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, ins, outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mix_v1, mix_v2, "hc3.mixed"));
    if (with_inj) try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(inj_v1.?, inj_v2.?, "hc3.inj"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = ins, .outs = outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.legacy_hc.HcSiluRotUpMix2Spec) !void {
            _ = try hc.legacy_hc.encodeHcSiluRotUpMix2(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHcUpMixPrefillFromHDbRule7(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const act_q = try arena.allocTensor(&.{ @intCast(m_rows), 256 }, .int8);
    const act_s = try arena.allocTensor(&.{@intCast(m_rows)}, .float32);
    const up_q = try arena.allocTensor(&.{ 8192, 256 }, .int8);
    const up_s = try arena.allocTensor(&.{8192}, .float32);
    const h_cur = try arena.allocTensor(&.{ @intCast(m_rows), 4, 2048 }, .bfloat16);
    const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
    const inv_rms = try arena.allocTensor(&.{ @intCast(m_rows), 4 }, .float32);
    fillI8(act_q, rnd);
    fillF32(act_s, rnd, 0.01, 0.25);
    fillI8(up_q, rnd);
    fillF32(up_s, rnd, 0.01, 0.25);
    fillBf16(h_cur, rnd, 1.5);
    fillBf16(norm_w, rnd, 1.2);
    fillF32(inv_rms, rnd, 0.2, 2.0);

    const mix_v1 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, false);
    const mix_v2 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(m_rows), 2048 }, .bfloat16, true);

    const spec: hc.up_mix_prefill.HcUpMixPrefillFromHSpec = .{
        .act_q = act_q,
        .act_s = act_s,
        .up_q = up_q,
        .up_s = up_s,
        .h_cur = h_cur,
        .norm_w = norm_w,
        .inv_rms = inv_rms,
        .mixed = mix_v2.view,
        .variant = .bn32_swz0,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try hc.up_mix_prefill.encodeHcUpMixPrefillFromH(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}\n#define HC_MODE 6\n#define FROM_H 1\n#define HC6_DB_MT1 1\n", .{v1_mpp_src});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms };
    const outs = [_]qs.Tensor{mix_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "HC", .value = .{ .int = 4 } },
        .{ .name = "HIDDEN", .value = .{ .int = 2048 } },
        .{ .name = "BM", .value = .{ .int = 64 } },
        .{ .name = "BN", .value = .{ .int = 32 } },
        .{ .name = "NSG", .value = .{ .int = 4 } },
        .{ .name = "UP_V2", .value = .{ .int = 1 } },
        .{ .name = "Q_USE_HTILE", .value = .{ .int = 0 } },
        .{ .name = "Q_OT_ROWS", .value = .{ .int = 16 } },
        .{ .name = "HC6_SWZ", .value = .{ .int = 1 } },
        .{ .name = "HC6_SWZ_W_OVR", .value = .{ .int = 0 } },
        .{ .name = "UP_FAST", .value = .{ .int = 0 } },
        .{ .name = "MT_UP", .value = .{ .int = 1 } },
        .{ .name = "UP_EXP2", .value = .{ .int = 0 } },
        .{ .name = "UP_VEC4", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_hc_up_mix_prefill_from_h_db", &.{ "act_q", "act_s", "up_q", "up_s", "h_cur", "norm_w", "inv_rms" }, &.{"mixed"}, v1_hc_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const tn: u32 = 2048 / 32;
    const tm: u32 = (m_rows + 63) / 64;
    const grid = [3]u32{ tn * tm * 128, 1, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mix_v1, mix_v2, "hc6_db_L270.mixed"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: hc.up_mix_prefill.HcUpMixPrefillFromHSpec) !void {
            _ = try hc.up_mix_prefill.encodeHcUpMixPrefillFromH(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 2: QSA 6 LEGACY PLUGIN ROWS
// ============================================================================

fn runQsaPrefillQkvPrep(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    strided: bool,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hq: u32 = 16;
    const hk: u32 = 2;
    const hd: u32 = 256;
    const q_cols: u32 = hq * 2 * hd; // 8192
    const kv_cols: u32 = hk * hd; // 512

    var q_proj: qs.Tensor = undefined;
    var k_proj: qs.Tensor = undefined;
    var v_proj: qs.Tensor = undefined;
    if (!strided) {
        q_proj = try arena.allocTensor(&.{ 1, @intCast(seq_len), q_cols }, .bfloat16);
        k_proj = try arena.allocTensor(&.{ 1, @intCast(seq_len), kv_cols }, .bfloat16);
        v_proj = try arena.allocTensor(&.{ 1, @intCast(seq_len), kv_cols }, .bfloat16);
        fillBf16(q_proj, rnd, 1.5);
        fillBf16(k_proj, rnd, 1.5);
        fillBf16(v_proj, rnd, 1.5);
    } else {
        const joined_cols: u32 = q_cols + 2 * kv_cols;
        const joined = try arena.allocTensor(&.{ 1, @intCast(seq_len), joined_cols }, .bfloat16);
        fillBf16(joined, rnd, 1.5);
        q_proj = joined;
        q_proj.shape[2] = q_cols;
        q_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        q_proj.strides[1] = @intCast(joined_cols);
        q_proj.strides[2] = 1;

        k_proj = try joined.advanceBytes(@as(usize, q_cols) * 2);
        k_proj.shape[2] = kv_cols;
        k_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        k_proj.strides[1] = @intCast(joined_cols);
        k_proj.strides[2] = 1;

        v_proj = try joined.advanceBytes(@as(usize, q_cols + kv_cols) * 2);
        v_proj.shape[2] = kv_cols;
        v_proj.strides[0] = @as(i64, seq_len) * @as(i64, joined_cols);
        v_proj.strides[1] = @intCast(joined_cols);
        v_proj.strides[2] = 1;
    }

    const qw = try arena.allocTensor(&.{hd}, .bfloat16);
    const kw = try arena.allocTensor(&.{hd}, .bfloat16);
    fillBf16(qw, rnd, 1.2);
    fillBf16(kw, rnd, 1.2);

    const oq_v1 = try harness.allocGuardedTensor(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, false);
    const oq_v2 = try harness.allocGuardedTensor(arena, &.{ 1, hq, @intCast(seq_len), hd }, .bfloat16, true);
    const ok_v1 = try harness.allocGuardedTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, false);
    const ok_v2 = try harness.allocGuardedTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true);
    const ov_v1 = try harness.allocGuardedTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, false);
    const ov_v2 = try harness.allocGuardedTensor(arena, &.{ 1, hk, @intCast(seq_len), hd }, .bfloat16, true);

    const offset: i32 = 123;
    const rope_dim: u32 = 64;
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1e-6;

    const spec: qsa.legacy_qsa.AttnPrefillQkvPrepBf16Spec = .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .qw = qw,
        .kw = kw,
        .oq = oq_v2.view,
        .ok = ok_v2.view,
        .ov = ov_v2.view,
        .offset = offset,
        .rope_dim = rope_dim,
        .rope_theta = rope_theta,
        .eps = eps,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{
        @intCast(seq_len),
        offset,
        @intCast(rope_dim),
        @bitCast(rope_theta),
        @bitCast(eps),
        @intCast(hq),
        @intCast(hk),
        0,
    });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 26\n#define K26_QUANT_Q 0\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);

    const ins = [_]qs.Tensor{ q_proj, k_proj, v_proj, qw, kw, params_arr };
    const outs = [_]qs.Tensor{ oq_v1.view, ok_v1.view, ov_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "QT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_attn_prefill_qkv_prep", &.{ "q_proj", "k_proj", "v_proj", "qw", "kw", "params" }, &.{ "oq", "ok", "ov" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ (hq + 2 * hk) * seq_len * 32, 1, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(oq_v1, oq_v2, "qsa26.oq"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ok_v1, ok_v2, "qsa26.ok"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(ov_v1, ov_v2, "qsa26.ov"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.AttnPrefillQkvPrepBf16Spec) !void {
            _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaSmallSParts(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    kv_len: u32,
    kb: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hq: u32 = 16;
    const hk: u32 = 2;
    const hd: u32 = 256;
    const nsplit: u32 = 16;
    const ratio: u32 = 4;
    const offset: i32 = @intCast(kv_len - seq_len);
    const scale: f32 = 1.0 / 16.0;

    const q = try arena.allocTensor(&.{ 1, hq, @intCast(seq_len), hd }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, hk, @intCast(kv_len), hd }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, hk, @intCast(kv_len), hd }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(kb) }, .int32);
    fillBf16(q, rnd, 0.8);
    fillBf16(k, rnd, 0.8);
    fillBf16(v, rnd, 0.8);

    const n_blks: u32 = kv_len / ratio;
    const blk_sl = blocks.hostSlice(i32).?;
    for (0..seq_len) |qi| {
        const vis = @min(n_blks, (@as(u32, @intCast(offset)) + @as(u32, @intCast(qi))) / ratio + 1);
        for (0..kb) |bi| {
            blk_sl[qi * kb + bi] = if (bi < vis) @intCast(bi) else std.math.maxInt(i32);
        }
    }

    const pacc_v1 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), nsplit, hd }, .float32, false);
    const pacc_v2 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), nsplit, hd }, .float32, true);
    const pml_v1 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), nsplit, 2 }, .float32, false);
    const pml_v2 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), nsplit, 2 }, .float32, true);

    const spec: qsa.legacy_qsa.SmallSPartsSpec = .{
        .q = q,
        .k = k,
        .v = v,
        .blocks = blocks,
        .pacc = pacc_v2.view,
        .pml = pml_v2.view,
        .offset = offset,
        .ratio = ratio,
        .scale = scale,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(ratio), @intCast(kv_len), @intCast(kb), @bitCast(scale), 0 });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 9\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q, k, v, blocks, params_arr };
    const outs = [_]qs.Tensor{ pacc_v1.view, pml_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 1 } },
        .{ .name = "BK", .value = .{ .int = 16 } },
        .{ .name = "NSPLIT", .value = .{ .int = 16 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_small_s_parts", &.{ "q", "k", "v", "blocks", "params" }, &.{ "pacc", "pml" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ seq_len * 32, hk, nsplit };
    const tg = [3]u32{ 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pacc_v1, pacc_v2, "qsa9.pacc"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pml_v1, pml_v2, "qsa9.pml"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SmallSPartsSpec) !void {
            _ = try qsa.legacy_qsa.encodeSmallSParts(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaTreeDecodeParts(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    p0: u32,
    kb: u32,
    ns: u32,
    tree_mode: bool,
    nb_blk_limit: i32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hk: u32 = 2;
    const hq: u32 = 16;
    const hd: u32 = 256;
    const ratio: u32 = 4;
    const ch: u32 = 32;
    const scale: f32 = 1.0 / 16.0;

    const q = try arena.allocTensor(&.{ 1, hq, @intCast(seq_len), hd }, .bfloat16);
    const hk_t = try arena.allocTensor(&.{ 1, hk, @intCast(p0 + 16), hd }, .bfloat16);
    const hv_t = try arena.allocTensor(&.{ 1, hk, @intCast(p0 + 16), hd }, .bfloat16);
    const nk_t = try arena.allocTensor(&.{ 1, hk, @intCast(seq_len), hd }, .bfloat16);
    const nv_t = try arena.allocTensor(&.{ 1, hk, @intCast(seq_len), hd }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(kb) }, .int32);
    const anc_mask = try arena.allocTensor(&.{@intCast(seq_len)}, .uint32);

    fillBf16(q, rnd, 0.8);
    fillBf16(hk_t, rnd, 0.8);
    fillBf16(hv_t, rnd, 0.8);
    fillBf16(nk_t, rnd, 0.8);
    fillBf16(nv_t, rnd, 0.8);

    const n_hist_blks = p0 / ratio;
    const bsl = blocks.hostSlice(i32).?;
    for (0..seq_len) |qi| {
        for (0..kb) |bi| {
            bsl[qi * kb + bi] = if (bi < n_hist_blks) @intCast(bi) else std.math.maxInt(i32);
        }
    }
    const am = anc_mask.hostSlice(u32).?;
    for (0..seq_len) |qi| {
        // Non-trivial tree ancestor masks including root, branches, and self.
        am[qi] = (@as(u32, 1) << @intCast(qi)) | 1 | (if (qi >= 2) (@as(u32, 1) << @intCast(qi / 2)) else 0);
    }

    const pacc_v1 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), @intCast(ns), hd }, .float32, false);
    const pacc_v2 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), @intCast(ns), hd }, .float32, true);
    const pml_v1 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), @intCast(ns), 2 }, .float32, false);
    const pml_v2 = try harness.allocGuardedTensor(arena, &.{ hq, @intCast(seq_len), @intCast(ns), 2 }, .float32, true);

    const spec: qsa.legacy_qsa.TreeDecodePartsSpec = .{
        .q = q,
        .hk = hk_t,
        .hv = hv_t,
        .nk = nk_t,
        .nv = nv_t,
        .blocks = blocks,
        .anc_mask = anc_mask,
        .pacc = pacc_v2.view,
        .pml = pml_v2.view,
        .p0 = @intCast(p0),
        .ratio = ratio,
        .scale = scale,
        .nb_blk_limit = nb_blk_limit,
        .ns = ns,
        .ch = ch,
        .tree_mode = tree_mode,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ @intCast(p0), @intCast(ratio), @intCast(seq_len), @intCast(kb), @bitCast(scale), nb_blk_limit });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 16\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q, hk_t, hv_t, nk_t, nv_t, blocks, anc_mask, params_arr };
    const outs = [_]qs.Tensor{ pacc_v1.view, pml_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GQA", .value = .{ .int = 8 } },
        .{ .name = "CH", .value = .{ .int = @intCast(ch) } },
        .{ .name = "NS", .value = .{ .int = @intCast(ns) } },
        .{ .name = "TREE_MODE", .value = .{ .int = @intFromBool(tree_mode) } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_tree_decode_parts", &.{ "q", "hk", "hv", "nk", "nv", "blocks", "anc_mask", "params" }, &.{ "pacc", "pml" }, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ ns * 8 * 32, hk, seq_len };
    const tg = [3]u32{ 8 * 32, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pacc_v1, pacc_v2, "qsa16.pacc"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(pml_v1, pml_v2, "qsa16.pml"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.TreeDecodePartsSpec) !void {
            _ = try qsa.legacy_qsa.encodeTreeDecodeParts(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runQsaSelectSplitPair(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    seq_len: u32,
    nb: u32,
    n_groups: u32,
    offset: i32,
    do_abba: bool,
) !?struct { local: AbbaTiming, merge: AbbaTiming } {
    try arena.reset();
    const ratio: u32 = 4;
    const kb: u32 = 512;
    const scores = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(nb) }, .float32);
    const sc_sl = scores.hostSlice(f32).?;
    for (sc_sl, 0..) |*x, i| {
        const r = i % nb;
        if (r == 7 or r == 19 or r == 513) {
            x.* = 3.5; // Exact ties across slices
        } else if (r == 13) {
            x.* = -std.math.inf(f32);
        } else if (r == 29) {
            x.* = std.math.nan(f32);
        } else {
            x.* = (rnd.float(f32) * 2.0 - 1.0) * 10.0;
        }
    }

    const loc_v1 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(seq_len), @intCast(n_groups * kb) }, .int32, false);
    const loc_v2 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(seq_len), @intCast(n_groups * kb) }, .int32, true);
    const mrg_v1 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(seq_len), kb }, .int32, false);
    const mrg_v2 = try harness.allocGuardedTensor(arena, &.{ 1, @intCast(seq_len), kb }, .int32, true);

    const loc_spec: qsa.legacy_qsa.SelectSplitLocalSpec = .{
        .scores = scores,
        .local_ids = loc_v2.view,
        .offset = offset,
        .ratio = ratio,
        .n_groups = n_groups,
    };
    const mrg_spec: qsa.legacy_qsa.SelectSplitMergeSpec = .{
        .scores = scores,
        .local_ids = loc_v2.view,
        .ids = mrg_v2.view,
    };

    // v2 local + merge
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeSelectSplitLocal(ctx.dev, &ctx.pipelines, &enc, loc_spec);
        enc.memoryBarrierBuffers();
        _ = try qsa.legacy_qsa.encodeSelectSplitMerge(ctx.dev, &ctx.pipelines, &enc, mrg_spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(ratio), @intCast(nb), @intCast(n_groups), 0, 0 });
    const src_loc = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 3\n{s}", .{v1_qsa_src});
    defer allocator.free(src_loc);
    const src_mrg = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 4\n{s}", .{v1_qsa_src});
    defer allocator.free(src_mrg);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_STD\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);

    const loc_ins = [_]qs.Tensor{ scores, params_arr };
    const loc_outs = [_]qs.Tensor{loc_v1.view};
    const loc_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "TGS", .value = .{ .int = 512 } },
        .{ .name = "K", .value = .{ .int = 512 } },
        .{ .name = "DIGITS", .value = .{ .int = 8 } },
    };
    var v1_loc = try compileV1(allocator, ctx, "tnx_qsa_select_split_local", &.{ "scores", "params" }, &.{"ids"}, src_loc, hdr_v1, &loc_ins, &loc_outs, &loc_targs);
    defer v1_loc.deinit(allocator);

    const mrg_ins = [_]qs.Tensor{ scores, loc_v1.view };
    const mrg_outs = [_]qs.Tensor{mrg_v1.view};
    const mrg_targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .float32 } },
        .{ .name = "TGS", .value = .{ .int = 1024 } },
        .{ .name = "K", .value = .{ .int = 512 } },
        .{ .name = "DIGITS", .value = .{ .int = 8 } },
    };
    var v1_mrg = try compileV1(allocator, ctx, "tnx_qsa_select_split_merge", &.{ "scores", "local_ids" }, &.{"ids"}, src_mrg, hdr_v1, &mrg_ins, &mrg_outs, &mrg_targs);
    defer v1_mrg.deinit(allocator);

    const loc_grid = [3]u32{ 512 * n_groups, seq_len, 1 };
    const loc_tg = [3]u32{ 512, 1, 1 };
    const mrg_grid = [3]u32{ 1024, seq_len, 1 };
    const mrg_tg = [3]u32{ 1024, 1, 1 };
    try dispatchV1Once(ctx, &v1_loc, &loc_ins, &loc_outs, loc_grid, loc_tg);
    try dispatchV1Once(ctx, &v1_mrg, &mrg_ins, &mrg_outs, mrg_grid, mrg_tg);

    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(loc_v1, loc_v2, "qsa3.local_ids"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(mrg_v1, mrg_v2, "qsa4.ids"));

    if (!do_abba) return null;
    const loc_v1d: V1DispatchCtx = .{ .v1 = &v1_loc, .ins = &loc_ins, .outs = &loc_outs, .grid = loc_grid, .tg = loc_tg };
    const mrg_v1d: V1DispatchCtx = .{ .v1 = &v1_mrg, .ins = &mrg_ins, .outs = &mrg_outs, .grid = mrg_grid, .tg = mrg_tg };
    const t_loc = try timePairedAbba(ctx, loc_v1d, v1DispatchCb, loc_spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SelectSplitLocalSpec) !void {
            _ = try qsa.legacy_qsa.encodeSelectSplitLocal(c.dev, &c.pipelines, e, s);
        }
    }.f);
    const t_mrg = try timePairedAbba(ctx, mrg_v1d, v1DispatchCb, mrg_spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.SelectSplitMergeSpec) !void {
            _ = try qsa.legacy_qsa.encodeSelectSplitMerge(c.dev, &c.pipelines, e, s);
        }
    }.f);
    return .{ .local = t_loc, .merge = t_mrg };
}

fn runQsaDenseCausalNaxI8Paired(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    q_len: u32,
    k_len: u32,
    offset: i32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const hk: u32 = 2;
    const hq: u32 = 16;
    const hd: u32 = 256;
    const scale: f32 = 1.0 / 16.0;

    const q_q = try arena.allocTensor(&.{ 1, hq, @intCast(q_len), hd }, .int8);
    const q_s = try arena.allocTensor(&.{@intCast(hq * q_len)}, .float32);
    const k_q = try arena.allocTensor(&.{ 1, hk, @intCast(k_len), hd }, .int8);
    const k_s = try arena.allocTensor(&.{@intCast(hk * k_len)}, .float32);
    const v_q = try arena.allocTensor(&.{ 1, hk, @intCast(k_len), hd }, .int8);
    const vm = try arena.allocTensor(&.{ 1, hk, hd }, .float32);
    fillI8(q_q, rnd);
    fillF32(q_s, rnd, 0.01, 0.15);
    fillI8(k_q, rnd);
    fillF32(k_s, rnd, 0.01, 0.15);
    fillI8(v_q, rnd);
    fillF32(vm, rnd, 0.01, 0.25);

    const out_v1 = try harness.allocGuardedTensor(arena, &.{ 1, hq, @intCast(q_len), hd }, .bfloat16, false);
    const out_v2 = try harness.allocGuardedTensor(arena, &.{ 1, hq, @intCast(q_len), hd }, .bfloat16, true);

    const spec: qsa.legacy_qsa.DenseCausalNaxI8PairedSpec = .{
        .q_q = q_q,
        .q_s = q_s,
        .k_q = k_q,
        .k_s = k_s,
        .v_q = v_q,
        .vm = vm,
        .out = out_v2.view,
        .offset = offset,
        .scale = scale,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const params_arr = try makeI32Params(arena, &.{ offset, @intCast(k_len), @bitCast(scale), 0, 0, 0, 0, 0 });
    const src_v1 = try std.fmt.allocPrint(allocator, "#define QSA_KERNEL 27\n{s}", .{v1_qsa_src});
    defer allocator.free(src_v1);
    const hdr_v1 = try std.fmt.allocPrint(allocator, "#define QSA_HEADER_NAX\n{s}", .{v1_qsa_src});
    defer allocator.free(hdr_v1);
    const ins = [_]qs.Tensor{ q_q, q_s, k_q, k_s, v_q, vm, params_arr };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GQA", .value = .{ .int = 8 } },
        .{ .name = "K27_MODE", .value = .{ .int = 0 } },
        .{ .name = "XCHG_I16", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "tnx_qsa_dense_causal_nax_i8_paired", &.{ "q_q", "q_s", "k_q", "k_s", "v_q", "vm", "params" }, &.{"out"}, src_v1, hdr_v1, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const n_pairs = (q_len + 1) / 2;
    const grid = [3]u32{ n_pairs * 64, hk, 1 };
    const tg = [3]u32{ 64, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "qsa27.out"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: qsa.legacy_qsa.DenseCausalNaxI8PairedSpec) !void {
            _ = try qsa.legacy_qsa.encodeDenseCausalNaxI8Paired(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 3: MOE 6 LEGACY PLUGIN ROWS
// ============================================================================

fn runMoeAddSharedGate(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_dim: u32 = 2048;
    const routed = try arena.allocTensor(&.{ @intCast(m_rows), k_dim }, .float32);
    const shared = try arena.allocTensor(&.{ @intCast(m_rows), k_dim }, .bfloat16);
    const gate = try arena.allocTensor(&.{@intCast(m_rows)}, .bfloat16);
    fillF32(routed, rnd, -2.0, 2.0);
    fillBf16(shared, rnd, 2.0);
    fillBf16(gate, rnd, 3.0);

    const out_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), k_dim }, .bfloat16, false);
    const out_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(m_rows), k_dim }, .bfloat16, true);

    const spec: nax_int8.legacy_moe.MoeAddSharedGateSpec = .{
        .routed = routed,
        .shared = shared,
        .gate = gate,
        .out = out_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ins = [_]qs.Tensor{ routed, shared, gate };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RT_T", .value = .{ .dtype = .float32 } },
        .{ .name = "SH_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K_DIM", .value = .{ .int = 2048 } },
        .{ .name = "VEC_W", .value = .{ .int = 8 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_add_shared_gate", &.{ "ROUTED", "SHARED", "GATE" }, &.{"OUT"}, v1_hint8_moe_fused_src, "#define FUSED_MOE_MODE 14\n", &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ 256, m_rows, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "moe14.out"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeAddSharedGateSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeGatherX(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    m_rows: u32,
    total_pairs: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const k_dim: u32 = 2048;
    const kg: u32 = 8;
    const xq = try arena.allocTensor(&.{ @intCast(m_rows), k_dim }, .int8);
    const xs = try arena.allocTensor(&.{ kg, @intCast(m_rows) }, .float32);
    const rmap = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    fillI8(xq, rnd);
    fillF32(xs, rnd, 0.01, 0.25);
    for (rmap.hostSlice(u32).?) |*r| r.* = rnd.uintLessThan(u32, m_rows);

    const xqs_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), k_dim }, .int8, false);
    const xqs_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), k_dim }, .int8, true);
    const xss_v1 = try harness.allocGuardedTensor(arena, &.{ kg, @intCast(total_pairs) }, .float32, false);
    const xss_v2 = try harness.allocGuardedTensor(arena, &.{ kg, @intCast(total_pairs) }, .float32, true);

    const spec: nax_int8.legacy_moe.MoeGatherXSpec = .{
        .xq = xq,
        .xs = xs,
        .rmap = rmap,
        .xq_s = xqs_v2.view,
        .xs_s = xss_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeGatherX(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ins = [_]qs.Tensor{ xq, xs, rmap };
    const outs = [_]qs.Tensor{ xqs_v1.view, xss_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "KG", .value = .{ .int = 8 } },
        .{ .name = "M_ROWS", .value = .{ .int = @intCast(m_rows) } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_gather_x", &.{ "XQ", "XS", "RMAP" }, &.{ "XQ_S", "XS_S" }, v1_hint8_moe_fused_src, "#define FUSED_MOE_MODE 19\n", &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ ((total_pairs + 7) / 8) * 256, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xqs_v1, xqs_v2, "moe19.xq_s"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(xss_v1, xss_v2, "moe19.xs_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeGatherXSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeGatherX(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeSwigluQuant(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    total_rows: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const inter: u32 = 512;
    const y1 = try arena.allocTensor(&.{ @intCast(total_rows), 2 * inter }, .bfloat16);
    fillBf16(y1, rnd, 2.5);
    // Zero last row to exercise FLOOR_S = 1e-20f.
    @memset(y1.hostSlice(u16).?[(total_rows - 1) * 2 * inter ..][0 .. 2 * inter], 0);

    const aq_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_rows), inter }, .int8, false);
    const aq_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_rows), inter }, .int8, true);
    const as_v1 = try harness.allocGuardedTensor(arena, &.{ 2, @intCast(total_rows) }, .float32, false);
    const as_v2 = try harness.allocGuardedTensor(arena, &.{ 2, @intCast(total_rows) }, .float32, true);

    const spec: nax_int8.legacy_moe.MoeSwigluQuantSpec = .{
        .y1 = y1,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define FUSED_MOE_MODE 3\n{s}", .{sign_lut.SIGN_LUT_HEADER});
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{y1};
    const outs = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "IN_T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "H", .value = .{ .int = 256 } },
        .{ .name = "B", .value = .{ .int = 256 } },
        .{ .name = "INVB", .value = .{ .int = 1031798784 } },
        .{ .name = "SWQ_4ROW", .value = .{ .int = 0 } },
        .{ .name = "SWQ_FAST", .value = .{ .int = 0 } },
        .{ .name = "SWQ_RPS", .value = .{ .int = 1 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_swiglu_quant", &.{"Y1"}, &.{ "ACT_Q", "ACT_S" }, v1_hint8_moe_fused_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    const grid = [3]u32{ total_rows * 256, 1, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "moe3.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "moe3.act_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeSwigluQuantSpec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeSwigluQuant(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runMoeCoopStage1PreB256(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    n_tiles: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const k_dim: u32 = 2048;
    const inter: u32 = 512;
    const max_tiles = n_tiles + 2;

    // Build deterministic tiles with varying counts (<=32 and 33..64).
    var total_pairs: u32 = 0;
    var tile_starts: [128]u32 = undefined;
    var tile_cnts: [128]u32 = undefined;
    var tile_exps: [128]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 3 == 0) 19 else if (ti % 3 == 1) 45 else 64;
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const xq = try arena.allocTensor(&.{ @intCast(total_pairs), k_dim }, .int8);
    const w_gu = try arena.allocTensor(&.{ n_exp, 2 * inter, k_dim }, .int8);
    const xs = try arena.allocTensor(&.{ 8, @intCast(total_pairs) }, .float32);
    const ws_gu = try arena.allocTensor(&.{ n_exp, 2 * inter, 8 }, .float32);
    const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const tcount = try arena.allocTensor(&.{1}, .uint32);
    fillI8(xq, rnd);
    fillI8(w_gu, rnd);
    fillF32(xs, rnd, 0.01, 0.2);
    fillF32(ws_gu, rnd, 0.01, 0.2);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_starts[ti];
        tsl[ti * 4 + 1] = tile_exps[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    tcount.hostSlice(u32).?[0] = n_tiles;

    const aq_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), inter }, .int8, false);
    const aq_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), inter }, .int8, true);
    const as_v1 = try harness.allocGuardedTensor(arena, &.{ 2, @intCast(total_pairs) }, .float32, false);
    const as_v2 = try harness.allocGuardedTensor(arena, &.{ 2, @intCast(total_pairs) }, .float32, true);

    const spec: nax_int8.legacy_moe.MoeCoopStage1PreB256Spec = .{
        .xq = xq,
        .w_gu = w_gu,
        .xs = xs,
        .ws_gu = ws_gu,
        .tiles = tiles,
        .tcount = tcount,
        .act_q = aq_v2.view,
        .act_s = as_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "{s}#define FUSED_MOE_MODE 20\n{s}", .{ sign_lut.SIGN_LUT_HEADER, v1_mpp_src });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, w_gu, xs, ws_gu, tiles, tcount };
    const outs = [_]qs.Tensor{ aq_v1.view, as_v1.view };
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "TILE_X", .value = .{ .int = 0 } },
        .{ .name = "BM_SUB", .value = .{ .int = 32 } },
        .{ .name = "BM_IN", .value = .{ .int = 64 } },
        .{ .name = "BN_T", .value = .{ .int = 256 } },
        .{ .name = "NSG_T", .value = .{ .int = 8 } },
        .{ .name = "OT_ROWS_T", .value = .{ .int = 16 } },
        .{ .name = "SG_B_MAX", .value = .{ .int = 8 } },
        .{ .name = "EXPERT_PERSIST", .value = .{ .int = 0 } },
        .{ .name = "TILE_PAIR_T", .value = .{ .int = 1 } },
        .{ .name = "HALF_REG", .value = .{ .int = 1 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint8_moe_coop_stage1_pre_b256", &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" }, &.{ "ACT_Q", "ACT_S" }, v1_hint8_moe_fused_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // nb_inter = 2, nt = 256, sub_n = 64/32 = 2
    const grid = [3]u32{ 2 * 256, max_tiles * 2, 1 };
    const tg = [3]u32{ 256, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(aq_v1, aq_v2, "moe20.act_q"));
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(as_v1, as_v2, "moe20.act_s"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.MoeCoopStage1PreB256Spec) !void {
            _ = try nax_int8.legacy_moe.encodeMoeCoopStage1PreB256(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHint4lRegdirectS1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    pair_lut_hdr: []const u8,
    n_tiles: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const m_rows: u32 = 64;
    const max_tiles = n_tiles + 2;

    var total_pairs: u32 = 0;
    var tile_starts: [128]u32 = undefined;
    var tile_cnts: [128]u32 = undefined;
    var tile_exps: [128]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 2 == 0) 11 else 27; // covers both <=16 and 17..32 M-steps
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const xq = try arena.allocTensor(&.{ m_rows, 2048 }, .int8);
    const w_q = try arena.allocTensor(&.{ n_exp, 1024, 1024 }, .uint8);
    const w_m = try arena.allocTensor(&.{ n_exp, 1024, 8 }, .uint64);
    const xs = try arena.allocTensor(&.{ 8, m_rows }, .float32);
    const ws = try arena.allocTensor(&.{ n_exp, 1024, 8 }, .float32);
    const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const tile_meta = try arena.allocTensor(&.{4}, .uint32);
    const rmap = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    fillI8(xq, rnd);
    fillU8(w_q, rnd);
    fillU64(w_m, rnd);
    fillF32(xs, rnd, 0.01, 0.15);
    fillF32(ws, rnd, 0.01, 0.15);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_exps[ti];
        tsl[ti * 4 + 1] = tile_starts[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    const tm = tile_meta.hostSlice(u32).?;
    tm[0] = total_pairs;
    tm[1] = n_tiles;
    tm[2] = 0;
    tm[3] = n_tiles;
    for (rmap.hostSlice(u32).?) |*r| r.* = rnd.uintLessThan(u32, m_rows);

    const out_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), 512 }, .bfloat16, false);
    const out_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), 512 }, .bfloat16, true);

    const spec: nax_int8.legacy_moe.Hint4lMoeRegdirectS1Spec = .{
        .xq = xq,
        .w_q = w_q,
        .w_m = w_m,
        .xs = xs,
        .ws = ws,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .rmap = rmap,
        .act_sw = out_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS1(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 36\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}", .{ v1_mpp_src, pair_lut_hdr });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ xq, w_q, w_m, xs, ws, tiles, tile_meta, rmap };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K", .value = .{ .int = 2048 } },
        .{ .name = "INTER", .value = .{ .int = 512 } },
        .{ .name = "TILE_BM_T", .value = .{ .int = 32 } },
        .{ .name = "BN_SG_T", .value = .{ .int = 16 } },
        .{ .name = "W_PREF_T", .value = .{ .int = 0 } },
        .{ .name = "NSG_T", .value = .{ .int = 4 } },
        .{ .name = "GRID_SWAP_T", .value = .{ .int = 1 } },
        .{ .name = "BUCKET_MODE_T", .value = .{ .int = 0 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint4l_moe_regdirect_s1_swiglu", &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TILE_META", "RMAP" }, &.{"ACT_SW"}, v1_hint4l_moe_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // GRID_SWAP_T=1: grid_x = max_tiles * 128, grid_y = inter / (NSG * (BN_SG/2)) = 512 / 32 = 16
    const grid = [3]u32{ max_tiles * 128, 16, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "h4_36.act_sw"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.Hint4lMoeRegdirectS1Spec) !void {
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS1(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

fn runHint4lRegdirectS2(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    rnd: std.Random,
    pair_lut_hdr: []const u8,
    n_tiles: u32,
    do_abba: bool,
) !?AbbaTiming {
    try arena.reset();
    const n_exp: u32 = 8;
    const max_tiles = n_tiles + 2;

    var total_pairs: u32 = 0;
    var tile_starts: [128]u32 = undefined;
    var tile_cnts: [128]u32 = undefined;
    var tile_exps: [128]u32 = undefined;
    for (0..n_tiles) |ti| {
        const cnt: u32 = if (ti % 2 == 0) 11 else 27;
        tile_starts[ti] = total_pairs;
        tile_cnts[ti] = cnt;
        tile_exps[ti] = @intCast(ti % n_exp);
        total_pairs += cnt;
    }

    const act_q = try arena.allocTensor(&.{ @intCast(total_pairs), 512 }, .int8);
    const w_dn_q = try arena.allocTensor(&.{ n_exp, 2048, 256 }, .uint8);
    const w_dn_m = try arena.allocTensor(&.{ n_exp, 2048, 2 }, .uint64);
    const act_s = try arena.allocTensor(&.{ 2, @intCast(total_pairs) }, .float32);
    const ws_dn = try arena.allocTensor(&.{ n_exp, 2048, 2 }, .float32);
    const tiles = try arena.allocTensor(&.{ @intCast(max_tiles), 4 }, .uint32);
    const tile_meta = try arena.allocTensor(&.{4}, .uint32);
    const sorted_pair = try arena.allocTensor(&.{@intCast(total_pairs)}, .uint32);
    const scores = try arena.allocTensor(&.{@intCast(total_pairs)}, .bfloat16);
    fillI8(act_q, rnd);
    fillU8(w_dn_q, rnd);
    fillU64(w_dn_m, rnd);
    fillF32(act_s, rnd, 0.01, 0.15);
    fillF32(ws_dn, rnd, 0.01, 0.15);
    @memset(tiles.hostSlice(u32).?, 0);
    const tsl = tiles.hostSlice(u32).?;
    for (0..n_tiles) |ti| {
        tsl[ti * 4 + 0] = tile_exps[ti];
        tsl[ti * 4 + 1] = tile_starts[ti];
        tsl[ti * 4 + 2] = tile_cnts[ti];
        tsl[ti * 4 + 3] = 0;
    }
    const tm = tile_meta.hostSlice(u32).?;
    tm[0] = total_pairs;
    tm[1] = n_tiles;
    tm[2] = 0;
    tm[3] = n_tiles;
    for (sorted_pair.hostSlice(u32).?, 0..) |*sp, i| sp.* = @intCast((i * 7 + 3) % total_pairs);
    fillBf16(scores, rnd, 1.0);

    const out_v1 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), 2048 }, .bfloat16, false);
    const out_v2 = try harness.allocGuardedTensor(arena, &.{ @intCast(total_pairs), 2048 }, .bfloat16, true);

    const spec: nax_int8.legacy_moe.Hint4lMoeRegdirectS2Spec = .{
        .act_q = act_q,
        .w_dn_q = w_dn_q,
        .w_dn_m = w_dn_m,
        .act_s = act_s,
        .ws_dn = ws_dn,
        .tiles = tiles,
        .tile_meta = tile_meta,
        .sorted_pair = sorted_pair,
        .scores = scores,
        .y2_sorted = out_v2.view,
        .max_tiles = max_tiles,
    };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS2(ctx.dev, &ctx.pipelines, &enc, spec);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const hdr = try std.fmt.allocPrint(allocator, "#define HINT4_MOE_MODE 37\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n{s}\n{s}", .{ v1_mpp_src, pair_lut_hdr });
    defer allocator.free(hdr);
    const ins = [_]qs.Tensor{ act_q, w_dn_q, w_dn_m, act_s, ws_dn, tiles, tile_meta, sorted_pair, scores };
    const outs = [_]qs.Tensor{out_v1.view};
    const targs = [_]qs.custom_kernel.TemplateBinding{
        .{ .name = "K_IN", .value = .{ .int = 512 } },
        .{ .name = "N_OUT", .value = .{ .int = 2048 } },
        .{ .name = "TILE_BM_T", .value = .{ .int = 32 } },
        .{ .name = "BN_SG_T", .value = .{ .int = 16 } },
        .{ .name = "W_PREF_T", .value = .{ .int = 0 } },
        .{ .name = "NSG_T", .value = .{ .int = 4 } },
        .{ .name = "GRID_SWAP_T", .value = .{ .int = 1 } },
        .{ .name = "BUCKET_MODE_T", .value = .{ .int = 0 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
    };
    var v1 = try compileV1(allocator, ctx, "hint4l_moe_regdirect_s2_sorted", &.{ "ACT_Q", "W_DN_Q", "W_DN_M", "ACT_S", "WS_DN", "TILES", "TILE_META", "SORTED_PAIR", "SCORES" }, &.{"Y2_SORTED"}, v1_hint4l_moe_src, hdr, &ins, &outs, &targs);
    defer v1.deinit(allocator);

    // GRID_SWAP_T=1: grid_x = max_tiles * 128, grid_y = 2048 / 64 = 32
    const grid = [3]u32{ max_tiles * 128, 32, 1 };
    const tg = [3]u32{ 128, 1, 1 };
    try dispatchV1Once(ctx, &v1, &ins, &outs, grid, tg);
    try std.testing.expectEqual(@as(usize, 0), try harness.assertGuardedEqualAndUntouched(out_v1, out_v2, "h4_37.y2_sorted"));

    if (!do_abba) return null;
    const v1d: V1DispatchCtx = .{ .v1 = &v1, .ins = &ins, .outs = &outs, .grid = grid, .tg = tg };
    return try timePairedAbba(ctx, v1d, v1DispatchCb, spec, struct {
        fn f(c: *qs.Context, e: *qs.Encoder, s: nax_int8.legacy_moe.Hint4lMoeRegdirectS2Spec) !void {
            _ = try nax_int8.legacy_moe.encodeHint4lMoeRegdirectS2(c.dev, &c.pipelines, e, s);
        }
    }.f);
}

// ============================================================================
// SECTION 4: TESTS (PARITY + MUTANTS + 29-ROW ABBA SPEED GATE)
// ============================================================================

test "gpu-pkg-d-parity: HC 17 legacy plugin rows 0-ULP vs verbatim v1 hc.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD100_0001);
    const rnd = prng.random();

    // L280/L281/L282 (+ no-write/no-inj): HC_MODE 21
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 16, false, false, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 16, false, true, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 16, true, false, false);
    _ = try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 40, true, true, false);

    // L268 (BM=64, SK=16), L269 (BM=64, SK=8), L307 (BM=32, SK=16): HC_MODE 22
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 40, 64, 16, false);
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 40, 64, 8, false);
    _ = try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 17, 32, 16, false);

    // L283 (no inj), L245 (with inj): HC_MODE 23
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 17, 16, false, false);
    _ = try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 40, 16, true, false);

    // L749 (BM=1), L346 (BM=2), L196 (write BM=1), L144 (write BM=2): HC_MODE 8
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 3, 1, false, false);
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, false, false);
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 3, 1, true, false);
    _ = try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, true, false);

    // L225 (BM=1), L205 (BM=4), L61 (inj BM=1), L44 (inj BM=4): HC_MODE 3
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 3, 1, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 8, 4, false, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 3, 1, true, false);
    _ = try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 8, 4, true, false);

    // L270 (Rule-7 0-ULP proof vs existing encodeHcUpMixPrefillFromH): HC_MODE 6 HC6_DB_MT1=1
    _ = try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 64, false);
    _ = try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 100, false);

    std.debug.print("[PKG-D-PARITY] HC 17/17 legacy plugin rows 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: QSA 6 legacy plugin rows 0-ULP vs verbatim v1 qsa.metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD200_0002);
    const rnd = prng.random();

    // L222: contiguous + strided
    _ = try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 17, false, false);
    _ = try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 17, true, false);

    // L353: small_s_parts
    _ = try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 11, 192, 64, false);

    // L275: tree_decode_parts (tree nb_blk_limit=0, tree nb_blk_limit=8, linear)
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, true, 0, false);
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, true, 8, false);
    _ = try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 256, 64, 65, false, 0, false);

    // L351 + L352: select_split_local + select_split_merge (ties, -inf, NaN, nvalid<=512 + full)
    _ = try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 4, 2048, 4, 4096, false);
    _ = try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 2, 1024, 2, 200, false);

    // L760: dense_causal_nax_i8_paired (even + odd qL, offset=0 and offset>0)
    _ = try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 16, 16, 0, false);
    _ = try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 17, 48, 31, false);

    std.debug.print("[PKG-D-PARITY] QSA 6/6 legacy plugin rows 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: MoE 6 legacy plugin rows 0-ULP vs verbatim v1 moe metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD300_0003);
    const rnd = prng.random();
    const pair_lut_hdr = try buildH4lPairLutHeader(allocator);
    defer allocator.free(pair_lut_hdr);

    // L366: add_shared_gate
    _ = try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 1, false);
    _ = try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 17, false);

    // L368: gather_x
    _ = try runMoeGatherX(allocator, &ctx, &arena, rnd, 9, 72, false);

    // L370: swiglu_quant
    _ = try runMoeSwigluQuant(allocator, &ctx, &arena, rnd, 33, false);

    // L367: coop_stage1_pre_b256
    _ = try runMoeCoopStage1PreB256(allocator, &ctx, &arena, rnd, 6, false);

    // L277 + L278: hint4l regdirect S1 + S2 (exercises both cnt<=16 and 17..32 M-steps)
    _ = try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 6, false);
    _ = try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 6, false);

    std.debug.print("[PKG-D-PARITY] MoE 6/6 legacy plugin rows 0-ULP PASS\n", .{});
}

test "gpu-pkg-d-parity: compiled GPU mutants across HC, QSA, and MoE" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD400_0004);
    const rnd = prng.random();

    // 1. HC HcSmallMNormQuantCore mutants (core math, dropped last row, swapped output slots)
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const h_in = try arena.allocTensor(&.{ m_rows, 4, 2048 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        fillBf16(h_in, rnd, 1.5);
        fillBf16(norm_w, rnd, 1.2);

        const inv_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, false);
        const xq_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, false);
        const xs_ref = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, false);
        const inv_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 4 }, .float32, true);
        const xq_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 8192 }, .int8, true);
        const xs_mut = try harness.allocGuardedTensor(&arena, &.{ 32, m_rows }, .float32, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.legacy_hc.encodeHcSmallMNormQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .h_in = h_in,
                .norm_w = norm_w,
                .inv_rms = inv_ref.view,
                .xq = xq_ref.view,
                .xs = xs_ref.view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const HcMutCtx = struct {
            h_in: qs.Tensor,
            norm_w: qs.Tensor,
            inv_rms: qs.Tensor,
            xq: qs.Tensor,
            xs: qs.Tensor,
            m_rows: u32,
        };
        const root = hc.graphs.graph_hc_smallm_norm_quant_bf16.single;
        const dispatchHc = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: HcMutCtx) !void {
                const facts = qs.op_contract.Facts(hc.legacy_hc.SmallMNormQuantArg).init(.{
                    .h_in = mc.h_in.facts(),
                    .norm_w = mc.norm_w.facts(),
                    .inj_w = null,
                    .prev_out = null,
                    .prev_inj = null,
                    .h_next = null,
                    .inv_rms = mc.inv_rms.facts(),
                    .xq = mc.xq.facts(),
                    .xs = mc.xs.facts(),
                    .inj_part = null,
                });
                const ticket = (try qs.op_contract.validate(&hc.legacy_hc.SMALLM_NORM_QUANT_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.h_in, comptime hc.common.bufSlot(root, "h_in"));
                try enc.setTensorReadOnly(mc.norm_w, comptime hc.common.bufSlot(root, "norm_w"));
                try enc.setTensor(mc.inv_rms, comptime hc.common.bufSlot(root, "inv_rms"));
                try enc.setTensor(mc.xq, comptime hc.common.bufSlot(root, "xq"));
                try enc.setTensor(mc.xs, comptime hc.common.bufSlot(root, "xs"));
                const prm: hc.graphs.HcSmallMNormQuantParams = .{ .m_rows = mc.m_rows };
                try enc.setValue(hc.graphs.HcSmallMNormQuantParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 4, mc.m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "inv_rms", .v1 = inv_ref, .v2 = inv_mut },
            .{ .name = "xq", .v1 = xq_ref, .v2 = xq_mut },
            .{ .name = "xs", .v1 = xs_ref, .v2 = xs_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "hc21_sign_flip", .site_class = .sign_or_scale, .needle = "const float inv_rms = metal::fast::rsqrt(metal::fma(total_sq, 1.0f / float(HIDDEN), eps));", .replacement = "const float inv_rms = metal::fast::rsqrt(metal::fma(total_sq, 0.5f / float(HIDDEN), eps));" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 2, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "hc21_last_row_wrap", .site_class = .bounds, .needle = "const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);", .replacement = "const size_t stream_off = (size_t((m_idx + 1 == m_rows) ? 0 : m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            HcMutCtx,
            allocator,
            &ctx,
            "hc_smallm_norm_quant",
            fusion_gen.hc_smallm_norm_quant_bf16_metal_fn,
            fusion_gen.hc_smallm_norm_quant_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .h_in = h_in, .norm_w = norm_w, .inv_rms = inv_mut.view, .xq = xq_mut.view, .xs = xs_mut.view, .m_rows = m_rows },
            dispatchHc,
        );
    }

    // 2. QSA QsaAttnPrefillQkvPrepBf16Core mutants (core math + dropped last row)
    {
        try arena.reset();
        const seq_len: u32 = 8;
        const q_proj = try arena.allocTensor(&.{ 1, seq_len, 8192 }, .bfloat16);
        const k_proj = try arena.allocTensor(&.{ 1, seq_len, 512 }, .bfloat16);
        const v_proj = try arena.allocTensor(&.{ 1, seq_len, 512 }, .bfloat16);
        const qw = try arena.allocTensor(&.{256}, .bfloat16);
        const kw = try arena.allocTensor(&.{256}, .bfloat16);
        fillBf16(q_proj, rnd, 1.5);
        fillBf16(k_proj, rnd, 1.5);
        fillBf16(v_proj, rnd, 1.5);
        fillBf16(qw, rnd, 1.2);
        fillBf16(kw, rnd, 1.2);

        const oq_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 16, seq_len, 256 }, .bfloat16, false);
        const ok_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, false);
        const ov_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, false);
        const oq_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 16, seq_len, 256 }, .bfloat16, true);
        const ok_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, true);
        const ov_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 2, seq_len, 256 }, .bfloat16, true);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeAttnPrefillQkvPrepBf16(ctx.dev, &ctx.pipelines, &enc, .{
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .qw = qw,
                .kw = kw,
                .oq = oq_ref.view,
                .ok = ok_ref.view,
                .ov = ov_ref.view,
                .offset = 17,
                .rope_dim = 64,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const QsaMutCtx = struct {
            q_proj: qs.Tensor,
            k_proj: qs.Tensor,
            v_proj: qs.Tensor,
            qw: qs.Tensor,
            kw: qs.Tensor,
            oq: qs.Tensor,
            ok: qs.Tensor,
            ov: qs.Tensor,
            seq_len: u32,
        };
        const root = qsa.legacy_qsa_graphs.graph_qsa_attn_prefill_qkv_prep_bf16.single;
        const dispatchQsa = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: QsaMutCtx) !void {
                const facts = qs.op_contract.Facts(qsa.legacy_qsa.QkvPrepArg).init(.{
                    .q_proj = mc.q_proj.facts(),
                    .k_proj = mc.k_proj.facts(),
                    .v_proj = mc.v_proj.facts(),
                    .qw = mc.qw.facts(),
                    .kw = mc.kw.facts(),
                    .oq = mc.oq.facts(),
                    .ok = mc.ok.facts(),
                    .ov = mc.ov.facts(),
                });
                const ticket = (try qs.op_contract.validate(&qsa.legacy_qsa.QKV_PREP_BF16_CONTRACT, .metal, &facts, .{
                    .rope_dim = 64,
                    .rope_theta = 10_000_000.0,
                    .eps = 1e-6,
                })).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.q_proj, comptime hc.common.bufSlot(root, "q_proj"));
                try enc.setTensorReadOnly(mc.k_proj, comptime hc.common.bufSlot(root, "k_proj"));
                try enc.setTensorReadOnly(mc.v_proj, comptime hc.common.bufSlot(root, "v_proj"));
                try enc.setTensorReadOnly(mc.qw, comptime hc.common.bufSlot(root, "qw"));
                try enc.setTensorReadOnly(mc.kw, comptime hc.common.bufSlot(root, "kw"));
                try enc.setTensor(mc.oq, comptime hc.common.bufSlot(root, "oq"));
                try enc.setTensor(mc.ok, comptime hc.common.bufSlot(root, "ok"));
                try enc.setTensor(mc.ov, comptime hc.common.bufSlot(root, "ov"));
                const prm: qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params = .{
                    .seq_len = mc.seq_len,
                    .offset = 17,
                    .rope_dim = 64,
                    .rope_theta = 10_000_000.0,
                    .eps = 1e-6,
                    .hq = 16,
                    .hk = 2,
                    .q_s1 = 8192,
                    .q_s2 = 1,
                    .k_s1 = 512,
                    .k_s2 = 1,
                    .v_s1 = 512,
                    .v_s2 = 1,
                    .qw_s0 = 1,
                    .kw_s0 = 1,
                };
                try enc.setValue(qsa.legacy_qsa_graphs.AttnPrefillQkvPrepBf16Params, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 20 * mc.seq_len, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "oq", .v1 = oq_ref, .v2 = oq_mut },
            .{ .name = "ok", .v1 = ok_ref, .v2 = ok_mut },
            .{ .name = "ov", .v1 = ov_ref, .v2 = ov_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "qsa26_rope_sign", .site_class = .sign_or_scale, .needle = "r = bfloat(float(nrm[j]) * cs - float(nrm[j + half_rd]) * sn);", .replacement = "r = bfloat(float(nrm[j]) * cs + float(nrm[j + half_rd]) * sn);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }, .{ .output_idx = 1, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "qsa26_v_last_row_wrap", .site_class = .bounds, .needle = "const device bfloat* src = LoaderT::v_src(b, t, head, v_s1, v_s2);", .replacement = "const device bfloat* src = LoaderT::v_src(b, (t + 1u == S) ? 0u : t, head, v_s1, v_s2);" },
                .killed_outputs = &.{.{ .output_idx = 2, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            QsaMutCtx,
            allocator,
            &ctx,
            "qsa_attn_prefill_qkv_prep_bf16",
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_fn,
            fusion_gen.qsa_attn_prefill_qkv_prep_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .q_proj = q_proj, .k_proj = k_proj, .v_proj = v_proj, .qw = qw, .kw = kw, .oq = oq_mut.view, .ok = ok_mut.view, .ov = ov_mut.view, .seq_len = seq_len },
            dispatchQsa,
        );
    }

    // 3. MoE MoeAddSharedGateCore mutants (sigmoid sign + dropped last row + swapped input slots)
    {
        try arena.reset();
        const m_rows: u32 = 8;
        const routed = try arena.allocTensor(&.{ m_rows, 2048 }, .float32);
        const shared = try arena.allocTensor(&.{ m_rows, 2048 }, .bfloat16);
        const gate = try arena.allocTensor(&.{m_rows}, .bfloat16);
        fillF32(routed, rnd, -2.0, 2.0);
        fillBf16(shared, rnd, 2.0);
        fillBf16(gate, rnd, 3.0);

        const out_ref = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, false);
        const out_mut = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.legacy_moe.encodeMoeAddSharedGate(ctx.dev, &ctx.pipelines, &enc, .{ .routed = routed, .shared = shared, .gate = gate, .out = out_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const MoeMutCtx = struct {
            routed: qs.Tensor,
            shared: qs.Tensor,
            gate: qs.Tensor,
            out: qs.Tensor,
            m_rows: u32,
        };
        const root = nax_int8.legacy_moe_graphs.graph_nax_int8_moe_add_shared_gate_bf16.single;
        const dispatchMoe = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, mc: MoeMutCtx) !void {
                const facts = qs.op_contract.Facts(nax_int8.legacy_moe.AddSharedArg).init(.{
                    .routed = mc.routed.facts(),
                    .shared = mc.shared.facts(),
                    .gate = mc.gate.facts(),
                    .out = mc.out.facts(),
                });
                const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.ADD_SHARED_CONTRACT, .metal, &facts, {})).ticket();
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(mc.routed, comptime hc.common.bufSlot(root, "routed"));
                try enc.setTensorReadOnly(mc.shared, comptime hc.common.bufSlot(root, "shared"));
                try enc.setTensorReadOnly(mc.gate, comptime hc.common.bufSlot(root, "gate"));
                try enc.setTensor(mc.out, comptime hc.common.bufSlot(root, "out"));
                const prm: nax_int8.legacy_moe_graphs.MoeAddSharedGateParams = .{ .m_rows = mc.m_rows, .k_dim = 2048 };
                try enc.setValue(nax_int8.legacy_moe_graphs.MoeAddSharedGateParams, &prm, comptime hc.common.paramsSlot(root));
                try enc.launchThreadgroups(ticket, .{ 1, mc.m_rows, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;

        const outputs = [_]harness.OutputPair{
            .{ .name = "out", .v1 = out_ref, .v2 = out_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{ .name = "moe14_sigmoid_sign", .site_class = .sign_or_scale, .needle = "? (1.0f / (1.0f + metal::exp(-LoaderT::load_gate(b, row))))", .replacement = "? (1.0f / (1.0f + metal::exp(LoaderT::load_gate(b, row))))" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{ .name = "moe14_last_row_wrap", .site_class = .bounds, .needle = "LoaderT::load_vec8(b, base, r0, r1, s0, s1);", .replacement = "LoaderT::load_vec8(b, (row + 1u == p.qs__op_m_rows) ? (size_t(c_idx) * 8ul) : base, r0, r1, s0, s1);" },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            MoeMutCtx,
            allocator,
            &ctx,
            "moe_add_shared_gate",
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
            fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
            .mlx_safe,
            &outputs,
            &cases,
            .{ .routed = routed, .shared = shared, .gate = gate, .out = out_mut.view, .m_rows = m_rows },
            dispatchMoe,
        );

        // Swapped buffer-slot mutant: bind `shared` to `gate` slot and verify parity catches it.
        const out_swap = try harness.allocGuardedTensor(&arena, &.{ m_rows, 2048 }, .bfloat16, true);
        {
            const facts = qs.op_contract.Facts(nax_int8.legacy_moe.AddSharedArg).init(.{
                .routed = routed.facts(),
                .shared = shared.facts(),
                .gate = gate.facts(),
                .out = out_swap.view.facts(),
            });
            const ticket = (try qs.op_contract.validate(&nax_int8.legacy_moe.ADD_SHARED_CONTRACT, .metal, &facts, {})).ticket();
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_fn,
                .msl_source = fusion_gen.nax_int8_moe_add_shared_gate_bf16_metal_msl,
                .math_mode = .mlx_safe,
            });
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(routed, comptime hc.common.bufSlot(root, "routed"));
            try enc.setTensorReadOnly(gate, comptime hc.common.bufSlot(root, "shared")); // swapped!
            try enc.setTensorReadOnly(shared, comptime hc.common.bufSlot(root, "gate")); // swapped!
            try enc.setTensor(out_swap.view, comptime hc.common.bufSlot(root, "out"));
            const prm: nax_int8.legacy_moe_graphs.MoeAddSharedGateParams = .{ .m_rows = m_rows, .k_dim = 2048 };
            try enc.setValue(nax_int8.legacy_moe_graphs.MoeAddSharedGateParams, &prm, comptime hc.common.paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ 1, m_rows, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const swap_diffs = try harness.assertGuardedEqualAndUntouched(out_ref, out_swap, "moe14.swapped_slot");
        try std.testing.expect(swap_diffs > 0);
    }

    std.debug.print("[PKG-D-MUTANTS] All 7 compiled/slot GPU mutants KILLED PASS\n", .{});
}

test "gpu-pkg-d-abba: paired A/B/B/A speed gate across all 29 legacy plugin rows vs verbatim v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xD500_0005);
    const rnd = prng.random();
    const pair_lut_hdr = try buildH4lPairLutHeader(allocator);
    defer allocator.free(pair_lut_hdr);

    var tracker: harness.SpeedGateTracker = .{};

    // HC 17 rows
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 4, 4, true, true)).?;
        _ = tracker.recordRow(44, "tnx_hc_silu_rot_up_mix2_inj_bm4", "hc_silu_rot_up_mix2_inj_bm4_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 1, 1, true, true)).?;
        _ = tracker.recordRow(61, "tnx_hc_silu_rot_up_mix2_inj_bm1", "hc_silu_rot_up_mix2_inj_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, true, true)).?;
        _ = tracker.recordRow(144, "tnx_hc_norm_rot_down_write_bm2", "hc_norm_rot_down_write_bm2_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 1, 1, true, true)).?;
        _ = tracker.recordRow(196, "tnx_hc_norm_rot_down_write_bm1", "hc_norm_rot_down_write_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 4, 4, false, true)).?;
        _ = tracker.recordRow(205, "tnx_hc_silu_rot_up_mix2_bm4", "hc_silu_rot_up_mix2_bm4_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSiluRotUpMix2(allocator, &ctx, &arena, rnd, 1, 1, false, true)).?;
        _ = tracker.recordRow(225, "tnx_hc_silu_rot_up_mix2_bm1", "hc_silu_rot_up_mix2_bm1_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 64, 16, true, true)).?;
        _ = tracker.recordRow(245, "tnx_hc_smallm_silu_quant_rf_inj_f16", "hc_smallm_silu_quant_rf_inj_f16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 64, 64, 16, true)).?;
        _ = tracker.recordRow(268, "tnx_hc_smallm_down_splitk_f16_bm64_sk16", "hc_smallm_down_splitk_f16_bm64", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 64, 64, 8, true)).?;
        _ = tracker.recordRow(269, "tnx_hc_smallm_down_splitk_f16_bm64_sk8", "hc_smallm_down_splitk_f16_bm64", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcUpMixPrefillFromHDbRule7(allocator, &ctx, &arena, rnd, 128, true)).?;
        _ = tracker.recordRow(270, "tnx_hc_up_mix_prefill_from_h_db", "hc_up_mix_prefill_from_h_bn32_swz0", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, false, true, true)).?;
        _ = tracker.recordRow(280, "tnx_hc_smallm_norm_quant_inj", "hc_smallm_norm_quant_inj_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, true, false, true)).?;
        _ = tracker.recordRow(281, "tnx_hc_smallm_norm_quant_write", "hc_smallm_norm_quant_write_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMNormQuant(allocator, &ctx, &arena, rnd, 64, true, true, true)).?;
        _ = tracker.recordRow(282, "tnx_hc_smallm_norm_quant_write_inj", "hc_smallm_norm_quant_write_inj_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMSiluQuantRf(allocator, &ctx, &arena, rnd, 64, 16, false, true)).?;
        _ = tracker.recordRow(283, "tnx_hc_smallm_silu_quant_rf_f16", "hc_smallm_silu_quant_rf_f16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcSmallMDownSplitK(allocator, &ctx, &arena, rnd, 32, 32, 16, true)).?;
        _ = tracker.recordRow(307, "tnx_hc_smallm_down_splitk_f16_bm32_sk16", "hc_smallm_down_splitk_f16_bm32", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 4, 2, false, true)).?;
        _ = tracker.recordRow(346, "tnx_hc_norm_rot_down_bm2", "hc_norm_rot_down_bm2_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHcNormRotDown(allocator, &ctx, &arena, rnd, 1, 1, false, true)).?;
        _ = tracker.recordRow(749, "tnx_hc_norm_rot_down_bm1", "hc_norm_rot_down_bm1_bf16", t.v1_us, t.v2_us, 100);
    }

    // QSA 6 rows
    {
        const t = (try runQsaPrefillQkvPrep(allocator, &ctx, &arena, rnd, 128, false, true)).?;
        _ = tracker.recordRow(222, "tnx_attn_prefill_qkv_prep", "qsa_attn_prefill_qkv_prep_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runQsaTreeDecodeParts(allocator, &ctx, &arena, rnd, 5, 2048, 512, 65, true, 0, true)).?;
        _ = tracker.recordRow(275, "tnx_qsa_tree_decode_parts", "qsa_tree_decode_parts_tree_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const tp = (try runQsaSelectSplitPair(allocator, &ctx, &arena, rnd, 4, 4096, 8, 16384, true)).?;
        _ = tracker.recordRow(351, "tnx_qsa_select_split_local", "qsa_select_split_local_f32_t512_k512_d8", tp.local.v1_us, tp.local.v2_us, 100);
        _ = tracker.recordRow(352, "tnx_qsa_select_split_merge", "qsa_select_split_merge_f32_t1024_k512_d8", tp.merge.v1_us, tp.merge.v2_us, 100);
    }
    {
        const t = (try runQsaSmallSParts(allocator, &ctx, &arena, rnd, 16, 1024, 256, true)).?;
        _ = tracker.recordRow(353, "tnx_qsa_small_s_parts", "qsa_small_s_parts_bf16_nsg1_bk16_ns16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runQsaDenseCausalNaxI8Paired(allocator, &ctx, &arena, rnd, 64, 128, 64, true)).?;
        _ = tracker.recordRow(760, "tnx_qsa_dense_causal_nax_i8_paired", "qsa_dense_causal_nax_i8_paired_m0_bf16", t.v1_us, t.v2_us, 100);
    }

    // MoE 6 rows
    {
        const t = (try runHint4lRegdirectS1(allocator, &ctx, &arena, rnd, pair_lut_hdr, 32, true)).?;
        _ = tracker.recordRow(277, "hint4l_moe_regdirect_s1_swiglu", "nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runHint4lRegdirectS2(allocator, &ctx, &arena, rnd, pair_lut_hdr, 32, true)).?;
        _ = tracker.recordRow(278, "hint4l_moe_regdirect_s2_sorted", "nax_int8_hint4l_moe_regdirect_s2_sorted_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeAddSharedGate(allocator, &ctx, &arena, rnd, 64, true)).?;
        _ = tracker.recordRow(366, "hint8_moe_add_shared_gate", "nax_int8_moe_add_shared_gate_bf16", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeCoopStage1PreB256(allocator, &ctx, &arena, rnd, 24, true)).?;
        _ = tracker.recordRow(367, "hint8_moe_coop_stage1_pre_b256", "nax_int8_moe_coop_stage1_pre_b256", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeGatherX(allocator, &ctx, &arena, rnd, 64, 512, true)).?;
        _ = tracker.recordRow(368, "hint8_moe_gather_x", "nax_int8_moe_gather_x_i8", t.v1_us, t.v2_us, 100);
    }
    {
        const t = (try runMoeSwigluQuant(allocator, &ctx, &arena, rnd, 512, true)).?;
        _ = tracker.recordRow(370, "hint8_moe_swiglu_quant", "nax_int8_moe_swiglu_quant_bf16", t.v1_us, t.v2_us, 100);
    }

    try tracker.finish(29, "pkg_d_29rows");
}
