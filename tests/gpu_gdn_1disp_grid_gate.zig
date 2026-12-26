// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Live Shader Mutant, and Paired Speed Gate for Issue #128 Item 1:
//! 128-TG Split-DV (`DV_SPLIT = 4`, `TG = 256`) GDN Linear Speculative Verify:
//!   `GdnVerify1DispCore` linear split4 2-disp (`128 TGs`) vs 1-disp (`16 TGs`), `TL in {2..8}`
//!   (joined + standalone, all 7 outputs 0-ULP, read-only live state/conv_state, GPU mutant).

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const harness = @import("gpu_gate_harness.zig");

const HK: usize = gdn.graphs.SUPPORTED_HK; // 16
const HV: usize = gdn.graphs.SUPPORTED_HV; // 32
const DK: usize = gdn.graphs.SUPPORTED_DK; // 128
const DV: usize = gdn.graphs.SUPPORTED_DV; // 128
const C_DIM: usize = gdn.graphs.SUPPORTED_CONV_DIM; // 8192
const K_DIM: usize = gdn.graphs.SUPPORTED_ROT_K; // 2048
const ROW_DIM: usize = HV * DV; // 4096

fn isMetal(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal;
}

fn f32ToBf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn fillBf16Rand(dst: []u16, seed: u64, scale: f32) void {
    var s: u64 = seed;
    for (dst) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: u32 = @truncate(s >> 40);
        const f: f32 = (@as(f32, @floatFromInt(u)) / 16777216.0 - 0.5) * 2.0 * scale;
        x.* = f32ToBf16Bits(f);
    }
}

fn viewContig(t: qs.Tensor, dims: []const i32) qs.Tensor {
    var v = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, t.dtype) catch unreachable;
    v.owner = t.owner;
    return v;
}

// ============================================================================
// 1. GdnVerify1DispCore Linear Split-DV (128-TG, 2-disp) vs 1-disp (16-TG)
// ============================================================================

test "gpu-gdn-1disp-grid-parity: verify_1disp linear split4 (128 TGs) 0-ULP vs 1-disp (16 TGs) across TL=2..8 + mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(w_ab.hostSlice(u16).?, 301, 0.15);
    fillBf16Rand(conv_st.hostSlice(u16).?, 302, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 303, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 304, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 305, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 306, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
    fillBf16Rand(norm_w.hostSlice(u16).?, 307, 0.8);

    const conv_snap = try allocator.dupe(u16, conv_st.hostSlice(u16).?);
    defer allocator.free(conv_snap);
    const st_snap = try allocator.dupe(u16, state_in.hostSlice(u16).?);
    defer allocator.free(st_snap);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const joined = (tl % 2 == 0);
        const qs_stride: i32 = if (joined) @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) else @intCast(C_DIM);
        const z_off: u32 = if (joined) gdn.graphs.SUPPORTED_Z_OFF else 0;

        const qkv = try arena.allocTensor(&.{ 1, tl_i, qs_stride }, .bfloat16);
        const z_standalone = try arena.allocTensor(&.{ 1, tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        fillBf16Rand(qkv.hostSlice(u16).?, 400 + tl * 10, 0.5);
        fillBf16Rand(z_standalone.hostSlice(u16).?, 401 + tl * 10, 0.7);
        fillBf16Rand(x_in.hostSlice(u16).?, 402 + tl * 10, 0.4);
        const z_buf = if (joined) qkv else z_standalone;

        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const pk_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, false);
        const pv_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, false);
        const pg_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, false);
        const ci_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const pk_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
        const pv_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
        const pg_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
        const ci_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);
        const co_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeVerify1Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .x_rot = xr_ref.view,
            .pk = pk_ref.view,
            .pv = pv_ref.view,
            .pg = pg_ref.view,
            .conv_in = ci_ref.view,
            .conv_out = co_ref.view,
            .state_out = so_ref.view,
            .z_off = z_off,
            .eps = 1e-6,
        });
        const res = try gdn.encodeVerify1DispSplit2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .y_scratch = y_scr,
            .x_rot = xr_new.view,
            .pk = pk_new.view,
            .pv = pv_new.view,
            .pg = pg_new.view,
            .conv_in = ci_new.view,
            .conv_out = co_new.view,
            .state_out = so_new.view,
            .z_off = z_off,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 4, 32, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "verify_split4.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "verify_split4.pk", .v1 = pk_ref, .v2 = pk_new },
            .{ .name = "verify_split4.pv", .v1 = pv_ref, .v2 = pv_new },
            .{ .name = "verify_split4.pg", .v1 = pg_ref, .v2 = pg_new },
            .{ .name = "verify_split4.conv_in", .v1 = ci_ref, .v2 = ci_new },
            .{ .name = "verify_split4.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "verify_split4.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&outs, "verify_1disp_split4");
        try std.testing.expectEqualSlices(u16, conv_snap, conv_st.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, st_snap, state_in.hostSlice(u16).?);

        if (tl == 4) {
            const MutCtx = struct {
                split_spec: gdn.Verify1DispSplitStateSpec,
                ng_spec: gdn.NormGateRotSpec,
            };
            const mctx: MutCtx = .{
                .split_spec = .{
                    .qkv = qkv,
                    .x_in = x_in,
                    .w_ab = w_ab,
                    .conv_state = conv_st,
                    .state_in = state_in,
                    .conv_w = conv_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .q_scale = q_sc,
                    .k_scale = k_sc,
                    .y_out = y_scr,
                    .pk = pk_new.view,
                    .pv = pv_new.view,
                    .pg = pg_new.view,
                    .conv_in = ci_new.view,
                    .conv_out = co_new.view,
                    .state_out = so_new.view,
                },
                .ng_spec = .{
                    .y_in = y_scr,
                    .z_buf = z_buf,
                    .norm_w = norm_w,
                    .x_rot_out = xr_new.view,
                    .z_off = z_off,
                    .eps = 1e-6,
                },
            };
            const dispFn = struct {
                fn run(c_ptr: *qs.Context, pso: qs.Pipeline, m: MutCtx) anyerror!void {
                    var cb2 = try c_ptr.beginCommandBuffer(false);
                    var enc2 = try cb2.beginCompute();
                    _ = try gdn.encodeVerify1DispSplitStateWithPso(&enc2, pso, m.split_spec);
                    enc2.memoryBarrierBuffers();
                    _ = try gdn.encodeNormGateRot(c_ptr.dev, &c_ptr.pipelines, &enc2, m.ng_spec);
                    enc2.end();
                    _ = try cb2.commitAndWait();
                }
            }.run;
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "v1d_split4_yout_perturb",
                    .site_class = .sign_or_scale,
                    .needle = "*reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(y0, y1, y2, y3);",
                    .replacement = "*reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(bfloat(float(y0) + 0.5f), y1, y2, y3);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                .unchanged_outputs = &.{ 1, 2, 3, 4, 5, 6 },
            }};
            const bundle = try gdn.verify_1disp.split4BundleForTl(4);
            try harness.runGpuMutantSuite(MutCtx, allocator, &ctx, "GDN-V1D-SPLIT4", bundle.fn_name_z, bundle.msl_source.?, bundle.math_mode, &outs, &muts, mctx, dispFn);
        }
    }
    std.debug.print("[GDN-1DISP-GRID] PASS verify_1disp linear split4 (TL=2..8, all 7 outputs 0-ULP + readonly + mutant)\n", .{});
}

// ============================================================================
// 2. Paired Standard Speed Gate (-Dmicrobench, verify_1disp TL=2, 4, 8)
// ============================================================================

test "gpu-gdn-1disp-grid-gate: paired speed gate (verify_1disp 16-TG vs split4 128-TG 2-disp)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};

    const qkvz = try arena.allocTensor(&.{ 1, 8, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 1, 8, @intCast(K_DIM) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const conv_out = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const conv_in = try arena.allocTensor(&.{ 1, 11, @intCast(C_DIM) }, .bfloat16);
    const state_bf16_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const state_bf16_out = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const y_scr = try arena.allocTensor(&.{ 8, @intCast(HV), @intCast(DV) }, .bfloat16);
    const x_rot = try arena.allocTensor(&.{ 8, @intCast(ROW_DIM) }, .bfloat16);
    const pk = try arena.allocTensor(&.{ 1, 8, @intCast(HK), @intCast(DK) }, .float32);
    const pv = try arena.allocTensor(&.{ 1, 8, @intCast(HV), @intCast(DV) }, .float32);
    const pg = try arena.allocTensor(&.{ 1, 8, @intCast(HV), 2 }, .float32);

    fillBf16Rand(qkvz.hostSlice(u16).?, 701, 0.5);
    fillBf16Rand(x_in.hostSlice(u16).?, 704, 0.4);
    fillBf16Rand(w_ab.hostSlice(u16).?, 705, 0.15);
    fillBf16Rand(conv_st.hostSlice(u16).?, 706, 0.4);
    fillBf16Rand(state_bf16_in.hostSlice(u16).?, 707, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 708, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 709, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 710, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
    fillBf16Rand(norm_w.hostSlice(u16).?, 711, 0.8);

    var lbuf: [64]u8 = undefined;
    for ([_]usize{ 2, 4, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkv_t = viewContig(qkvz, &.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) });
        const x_t = viewContig(x_in, &.{ 1, tl_i, @intCast(K_DIM) });
        const xr_t = viewContig(x_rot, &.{ tl_i, @intCast(ROW_DIM) });
        const y_t = viewContig(y_scr, &.{ tl_i, @intCast(HV), @intCast(DV) });
        const pk_t = viewContig(pk, &.{ 1, tl_i, @intCast(HK), @intCast(DK) });
        const pv_t = viewContig(pv, &.{ 1, tl_i, @intCast(HV), @intCast(DV) });
        const pg_t = viewContig(pg, &.{ 1, tl_i, @intCast(HV), 2 });
        const ci_t = viewContig(conv_in, &.{ 1, 3 + tl_i, @intCast(C_DIM) });

        const C = struct {
            ctx: *qs.Context,
            old_spec: gdn.Verify1DispSpec,
            new_spec: gdn.Verify1DispSplit2DispSpec,
            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeVerify1Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeVerify1DispSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
            }
        };
        const c: C = .{
            .ctx = &ctx,
            .old_spec = .{
                .qkv = qkv_t, .x_in = x_t, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_bf16_in,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .z_buf = qkv_t, .norm_w = norm_w, .x_rot = xr_t, .pk = pk_t, .pv = pv_t, .pg = pg_t,
                .conv_in = ci_t, .conv_out = conv_out, .state_out = state_bf16_out, .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            },
            .new_spec = .{
                .qkv = qkv_t, .x_in = x_t, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_bf16_in,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .z_buf = qkv_t, .norm_w = norm_w, .y_scratch = y_t, .x_rot = xr_t, .pk = pk_t, .pv = pv_t, .pg = pg_t,
                .conv_in = ci_t, .conv_out = conv_out, .state_out = state_bf16_out, .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            },
        };
        const lbl = std.fmt.bufPrint(&lbuf, "verify_1disp_TL{d}", .{tl}) catch "verify_1disp";
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
    }

    try gate.finish(3, "gdn_1disp_grid");
    try harness.doneSpeedGate();
    speed_done = true;
}
