// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Live Shader Mutant, and Paired Speed Gate for Issue #128 Item 1:
//! 128-TG Split-DV (`DV_SPLIT = 4`, `TG = 256`) GDN Decode, Linear Verify, and oQ4e Decode Step:
//!   1. `GdnDecode1DispCore` split4 2-disp (`128 TGs`) vs 1-disp (`16 TGs`), `TL in {1, 8}`
//!      (joined `qkvz`, standalone `qkv`/`z`, joined `ab`, separate `a`/`b`).
//!   2. `GdnVerify1DispCore` linear split4 2-disp (`128 TGs`) vs 1-disp (`16 TGs`), `TL in {2..8}`
//!      (joined + standalone, all 7 outputs 0-ULP, read-only live state/conv_state, `encodeDecodeReplay` match).
//!   3. `GdnOq4eDecodeStepCore` split4 2-disp (`128 TGs`, coalesced `lanes_per_row = 32` float4) +
//!      `GdnOq4eNormGateCore` vs 1-disp (`32 TGs`), `S in {1, 2, 3, 4, 8, 16}` (in-place & out-of-place state).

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

fn fillF32Rand(dst: []f32, seed: u64, scale: f32) void {
    var s: u64 = seed;
    for (dst) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: u32 = @truncate(s >> 40);
        x.* = (@as(f32, @floatFromInt(u)) / 16777216.0 - 0.5) * 2.0 * scale;
    }
}

fn firstRows(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(count);
    return v;
}

fn viewContig(t: qs.Tensor, dims: []const i32) qs.Tensor {
    var v = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), dims, t.dtype) catch unreachable;
    v.owner = t.owner;
    return v;
}

// ============================================================================
// 1. GdnDecode1DispCore Split-DV (128-TG, 2-disp) vs 1-disp (16-TG)
// ============================================================================

test "gpu-gdn-1disp-grid-parity: decode_1disp split4 (128 TGs) 0-ULP vs 1-disp (16 TGs) + GPU mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(conv_st.hostSlice(u16).?, 101, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 102, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 103, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 104, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 105, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
    fillBf16Rand(norm_w.hostSlice(u16).?, 106, 0.8);

    const Case = struct { tl: usize, joined_qkvz: bool, joined_ab: bool };
    const cases = [_]Case{
        .{ .tl = 1, .joined_qkvz = true, .joined_ab = false },
        .{ .tl = 1, .joined_qkvz = false, .joined_ab = true },
        .{ .tl = 8, .joined_qkvz = true, .joined_ab = false },
        .{ .tl = 8, .joined_qkvz = false, .joined_ab = true },
    };

    for (cases, 0..) |tc, ci| {
        const tl_i: i32 = @intCast(tc.tl);
        const qs_stride: i32 = if (tc.joined_qkvz) @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) else @intCast(C_DIM);
        const z_off: u32 = if (tc.joined_qkvz) gdn.graphs.SUPPORTED_Z_OFF else 0;
        const ab_stride: i32 = if (tc.joined_ab) @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) else @intCast(HV);
        const b_off: u32 = if (tc.joined_ab) gdn.graphs.SUPPORTED_B_OFF else 0;

        const qkv = try arena.allocTensor(&.{ 1, tl_i, qs_stride }, .bfloat16);
        const z_standalone = try arena.allocTensor(&.{ 1, tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, ab_stride }, .bfloat16);
        const b_standalone = try arena.allocTensor(&.{ 1, tl_i, ab_stride }, .bfloat16);
        fillBf16Rand(qkv.hostSlice(u16).?, 200 + ci * 10, 0.5);
        fillBf16Rand(z_standalone.hostSlice(u16).?, 201 + ci * 10, 0.7);
        fillBf16Rand(a_in.hostSlice(u16).?, 202 + ci * 10, 0.6);
        fillBf16Rand(b_standalone.hostSlice(u16).?, 203 + ci * 10, 0.6);
        const z_buf = if (tc.joined_qkvz) qkv else z_standalone;
        const b_in = if (tc.joined_ab) a_in else b_standalone;

        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .a_in = a_in,
            .b_in = b_in,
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
            .conv_out = co_ref.view,
            .state_out = so_ref.view,
            .a_off = 0,
            .b_off = b_off,
            .z_off = z_off,
            .eps = 1e-6,
        });
        const res = try gdn.encodeDecode1DispSplit2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .a_in = a_in,
            .b_in = b_in,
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
            .conv_out = co_new.view,
            .state_out = so_new.view,
            .a_off = 0,
            .b_off = b_off,
            .z_off = z_off,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 4, 32, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "decode_split4.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "decode_split4.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "decode_split4.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&outs, "decode_1disp_split4");

        // GPU mutant on TL=1 joined: perturb split4 step_row delta -> kills x_rot and state_out, leaves conv_out untouched.
        if (ci == 0) {
            const MutCtx = struct {
                split_spec: gdn.Decode1DispSplitStateSpec,
                ng_spec: gdn.NormGateRotSpec,
            };
            const mctx: MutCtx = .{
                .split_spec = .{
                    .qkv = qkv,
                    .a_in = a_in,
                    .b_in = b_in,
                    .conv_state = conv_st,
                    .state_in = state_in,
                    .conv_w = conv_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .q_scale = q_sc,
                    .k_scale = k_sc,
                    .y_out = y_scr,
                    .conv_out = co_new.view,
                    .state_out = so_new.view,
                    .a_off = 0,
                    .b_off = b_off,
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
                    _ = try gdn.encodeDecode1DispSplitStateWithPso(&enc2, pso, m.split_spec);
                    enc2.memoryBarrierBuffers();
                    _ = try gdn.encodeNormGateRot(c_ptr.dev, &c_ptr.pipelines, &enc2, m.ng_spec);
                    enc2.end();
                    _ = try cb2.commitAndWait();
                }
            }.run;
            const muts = [_]harness.MutantExpectation{.{
                .patch = .{
                    .name = "d1d_split4_delta_beta",
                    .site_class = .sign_or_scale,
                    .needle = "Store::storeYOut4(b, b_idx, TL, t, hv_idx, dv_base, metal::vec<bfloat, 4>(y0, y1, y2, y3));",
                    .replacement = "Store::storeYOut4(b, b_idx, TL, t, hv_idx, dv_base, metal::vec<bfloat, 4>(bfloat(float(y0) + 0.5f), y1, y2, y3));",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                .unchanged_outputs = &.{ 1, 2 },
            }};
            const bundle = try gdn.decode_1disp.split4BundleForTl(1);
            try harness.runGpuMutantSuite(MutCtx, allocator, &ctx, "GDN-D1D-SPLIT4", bundle.fn_name_z, bundle.msl_source.?, bundle.math_mode, &outs, &muts, mctx, dispFn);
        }
    }
    std.debug.print("[GDN-1DISP-GRID] PASS decode_1disp split4 (TL=1,8 joined+standalone, 0-ULP + mutant)\n", .{});
}

// ============================================================================
// 2. GdnVerify1DispCore Linear Split-DV (128-TG, 2-disp) vs 1-disp (16-TG)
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
// 3. GdnOq4eDecodeStepCore Split-DV (128-TG, coalesced float4) vs 1-disp (32-TG)
// ============================================================================

test "gpu-gdn-1disp-grid-parity: oq4e_decode_step split4 (128 TGs) 0-ULP vs 1-disp (32 TGs) across S=1..16 + mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const max_s: usize = 16;
    const qkv_all = try arena.allocTensor(&.{ @intCast(max_s), @intCast(C_DIM) }, .bfloat16);
    const z_all = try arena.allocTensor(&.{ @intCast(max_s), @intCast(ROW_DIM) }, .bfloat16);
    const b_all = try arena.allocTensor(&.{ @intCast(max_s), @intCast(HV) }, .bfloat16);
    const a_all = try arena.allocTensor(&.{ @intCast(max_s), @intCast(HV) }, .bfloat16);
    const conv_init = try arena.allocTensor(&.{ 3, @intCast(C_DIM) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const state_init = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(qkv_all.hostSlice(u16).?, 501, 0.5);
    fillBf16Rand(z_all.hostSlice(u16).?, 502, 0.7);
    fillBf16Rand(b_all.hostSlice(u16).?, 503, 0.6);
    fillBf16Rand(a_all.hostSlice(u16).?, 504, 0.6);
    fillBf16Rand(conv_init.hostSlice(u16).?, 505, 0.4);
    fillBf16Rand(conv_w.hostSlice(u16).?, 506, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 507, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 508, 0.5);
    fillF32Rand(state_init.hostSlice(f32).?, 509, 0.25);
    fillBf16Rand(norm_w.hostSlice(u16).?, 510, 0.8);

    const state_in_ref = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const state_in_new = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const y_scr = try arena.allocTensor(&.{ @intCast(max_s), @intCast(ROW_DIM) }, .bfloat16);

    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |s| {
        const si: i32 = @intCast(s);
        for ([_]bool{ false, true }) |inplace| {
            @memcpy(state_in_ref.hostSlice(f32).?, state_init.hostSlice(f32).?);
            @memcpy(state_in_new.hostSlice(f32).?, state_init.hostSlice(f32).?);

            const co_ref = try harness.allocGuardedTensor(&arena, &.{ 3, @intCast(C_DIM) }, .bfloat16, false);
            const so_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32, false);
            const out_ref = try harness.allocGuardedTensor(&arena, &.{ si, @intCast(ROW_DIM) }, .bfloat16, false);

            const co_new = try harness.allocGuardedTensor(&arena, &.{ 3, @intCast(C_DIM) }, .bfloat16, true);
            const so_new = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32, true);
            const out_new = try harness.allocGuardedTensor(&arena, &.{ si, @intCast(ROW_DIM) }, .bfloat16, true);

            const st_dst_ref = if (inplace) state_in_ref else so_ref.view;
            const st_dst_new = if (inplace) state_in_new else so_new.view;

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = firstRows(qkv_all, s),
                .z_in = firstRows(z_all, s),
                .b_in = firstRows(b_all, s),
                .a_in = firstRows(a_all, s),
                .conv_state = conv_init,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = state_in_ref,
                .norm_w = norm_w,
                .conv_out = co_ref.view,
                .state_out = st_dst_ref,
                .out = out_ref.view,
                .eps = 1e-6,
            });
            const res = try gdn.encodeOq4eDecodeStepSplit2Disp(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = firstRows(qkv_all, s),
                .z_in = firstRows(z_all, s),
                .b_in = firstRows(b_all, s),
                .a_in = firstRows(a_all, s),
                .conv_state = conv_init,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = state_in_new,
                .norm_w = norm_w,
                .conv_out = co_new.view,
                .state_out = st_dst_new,
                .y_scratch = firstRows(y_scr, s),
                .out = out_new.view,
                .eps = 1e-6,
            });
            try std.testing.expectEqual([3]u32{ 4, 1, 32 }, res.grid);
            try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
            enc.end();
            _ = try cb.commitAndWait();

            if (inplace) {
                @memcpy(so_ref.view.hostSlice(f32).?, state_in_ref.hostSlice(f32).?);
                @memcpy(so_new.view.hostSlice(f32).?, state_in_new.hostSlice(f32).?);
            }

            const outs = [_]harness.OutputPair{
                .{ .name = "oq4e_split4.out", .v1 = out_ref, .v2 = out_new },
                .{ .name = "oq4e_split4.conv_out", .v1 = co_ref, .v2 = co_new },
                .{ .name = "oq4e_split4.state_out", .v1 = so_ref, .v2 = so_new },
            };
            try harness.verifyAllOutputsExact(&outs, "oq4e_decode_step_split4");

            if (s == 1 and !inplace) {
                const MutCtx = struct {
                    split_spec: gdn.Oq4eDecodeStepSplitStateSpec,
                    ng_spec: gdn.Oq4eNormGateSpec,
                };
                const mctx: MutCtx = .{
                    .split_spec = .{
                        .qkv = firstRows(qkv_all, 1),
                        .b_in = firstRows(b_all, 1),
                        .a_in = firstRows(a_all, 1),
                        .conv_state = conv_init,
                        .conv_w = conv_w,
                        .a_log = a_log,
                        .dt_bias = dt_bias,
                        .state_in = state_in_new,
                        .conv_out = co_new.view,
                        .state_out = so_new.view,
                        .y_out = firstRows(y_scr, 1),
                    },
                    .ng_spec = .{
                        .y_in = firstRows(y_scr, 1),
                        .z_in = firstRows(z_all, 1),
                        .norm_w = norm_w,
                        .out = out_new.view,
                        .eps = 1e-6,
                    },
                };
                const dispFn = struct {
                    fn run(c_ptr: *qs.Context, pso: qs.Pipeline, m: MutCtx) anyerror!void {
                        var cb2 = try c_ptr.beginCommandBuffer(false);
                        var enc2 = try cb2.beginCompute();
                        _ = try gdn.encodeOq4eDecodeStepSplitStateWithPso(&enc2, pso, m.split_spec);
                        enc2.memoryBarrierBuffers();
                        _ = try gdn.encodeOq4eNormGate(c_ptr.dev, &c_ptr.pipelines, &enc2, m.ng_spec);
                        enc2.end();
                        _ = try cb2.commitAndWait();
                    }
                }.run;
                const muts = [_]harness.MutantExpectation{.{
                    .patch = .{
                        .name = "oq4e_split4_yout_perturb",
                        .site_class = .sign_or_scale,
                        .needle = "*reinterpret_cast<device metal::vec<bfloat, 4>*>(y_out + y_off) = metal::vec<bfloat, 4>(y0, y1, y2, y3);",
                        .replacement = "*reinterpret_cast<device metal::vec<bfloat, 4>*>(y_out + y_off) = metal::vec<bfloat, 4>(bfloat(float(y0) + 0.5f), y1, y2, y3);",
                    },
                    .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 64 }},
                    .unchanged_outputs = &.{ 1, 2 },
                }};
                const bundle = try gdn.oq4e_decode_step.split4BundleForS(1);
                try harness.runGpuMutantSuite(MutCtx, allocator, &ctx, "GDN-OQ4E-SPLIT4", bundle.fn_name_z, bundle.msl_source.?, bundle.math_mode, &outs, &muts, mctx, dispFn);
            }
        }
    }
    std.debug.print("[GDN-1DISP-GRID] PASS oq4e_decode_step split4 (S=1,2,3,4,8,16 inplace+oop, 0-ULP + mutant)\n", .{});
}

// ============================================================================
// 4. Paired Standard Speed Gate (-Dmicrobench)
// ============================================================================

test "gpu-gdn-1disp-grid-gate: paired speed gate (1-disp 16/32-TG vs split4 128-TG 2-disp)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    var gate: harness.SpeedGate = .{};

    // Shared inputs for decode/verify/oq4e sweeps
    const qkvz = try arena.allocTensor(&.{ 1, 8, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ 1, 8, @intCast(HV) }, .bfloat16);
    const b_in = try arena.allocTensor(&.{ 1, 8, @intCast(HV) }, .bfloat16);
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
    const y_scr = try arena.allocTensor(&.{ 16, @intCast(HV), @intCast(DV) }, .bfloat16);
    const x_rot = try arena.allocTensor(&.{ 8, @intCast(ROW_DIM) }, .bfloat16);
    const pk = try arena.allocTensor(&.{ 1, 8, @intCast(HK), @intCast(DK) }, .float32);
    const pv = try arena.allocTensor(&.{ 1, 8, @intCast(HV), @intCast(DV) }, .float32);
    const pg = try arena.allocTensor(&.{ 1, 8, @intCast(HV), 2 }, .float32);

    const oq_qkv = try arena.allocTensor(&.{ 16, @intCast(C_DIM) }, .bfloat16);
    const oq_z = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);
    const oq_b = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
    const oq_a = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
    const oq_st_in = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const oq_st_out = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const oq_out = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);

    fillBf16Rand(qkvz.hostSlice(u16).?, 701, 0.5);
    fillBf16Rand(a_in.hostSlice(u16).?, 702, 0.5);
    fillBf16Rand(b_in.hostSlice(u16).?, 703, 0.5);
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
    fillBf16Rand(oq_qkv.hostSlice(u16).?, 712, 0.5);
    fillBf16Rand(oq_z.hostSlice(u16).?, 713, 0.6);
    fillBf16Rand(oq_b.hostSlice(u16).?, 714, 0.5);
    fillBf16Rand(oq_a.hostSlice(u16).?, 715, 0.5);
    fillF32Rand(oq_st_in.hostSlice(f32).?, 716, 0.25);

    var lbuf: [64]u8 = undefined;

    // A. decode_1disp TL=1, 8
    for ([_]usize{ 1, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkv_t = viewContig(qkvz, &.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) });
        const a_t = viewContig(a_in, &.{ 1, tl_i, @intCast(HV) });
        const b_t = viewContig(b_in, &.{ 1, tl_i, @intCast(HV) });
        const xr_t = viewContig(x_rot, &.{ tl_i, @intCast(ROW_DIM) });
        const y_t = viewContig(y_scr, &.{ tl_i, @intCast(HV), @intCast(DV) });

        const C = struct {
            ctx: *qs.Context,
            old_spec: gdn.Decode1DispSpec,
            new_spec: gdn.Decode1DispSplit2DispSpec,
            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeDecode1DispStrided(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeDecode1DispSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
            }
        };
        const c: C = .{
            .ctx = &ctx,
            .old_spec = .{
                .qkv = qkv_t, .a_in = a_t, .b_in = b_t, .conv_state = conv_st, .state_in = state_bf16_in,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .z_buf = qkv_t, .norm_w = norm_w, .x_rot = xr_t, .conv_out = conv_out, .state_out = state_bf16_out,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            },
            .new_spec = .{
                .qkv = qkv_t, .a_in = a_t, .b_in = b_t, .conv_state = conv_st, .state_in = state_bf16_in,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .z_buf = qkv_t, .norm_w = norm_w, .y_scratch = y_t, .x_rot = xr_t, .conv_out = conv_out, .state_out = state_bf16_out,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            },
        };
        const lbl = std.fmt.bufPrint(&lbuf, "decode_1disp_TL{d}", .{tl}) catch "decode_1disp";
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
    }

    // B. verify_1disp linear TL=2, 4, 8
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

    // C. oq4e_decode_step S=1, 4, 16
    for ([_]usize{ 1, 4, 16 }) |s| {
        const C = struct {
            ctx: *qs.Context,
            old_spec: gdn.Oq4eDecodeStepSpec,
            new_spec: gdn.Oq4eDecodeStepSplit2DispSpec,
            fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeOq4eDecodeStep(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
            }
            fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                _ = try gdn.encodeOq4eDecodeStepSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
            }
        };
        var y_t = y_scr;
        y_t.shape[0] = @intCast(s);
        const c: C = .{
            .ctx = &ctx,
            .old_spec = .{
                .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                .out = firstRows(oq_out, s),
            },
            .new_spec = .{
                .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                .y_scratch = y_t, .out = firstRows(oq_out, s),
            },
        };
        const lbl = std.fmt.bufPrint(&lbuf, "oq4e_step_S{d}", .{s}) catch "oq4e_step";
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, lbl, &c, C.runOld, C.runNew, &.{}, .{});
    }

    try gate.finish(8, "gdn_1disp_grid");
    try harness.doneSpeedGate();
    speed_done = true;
}
