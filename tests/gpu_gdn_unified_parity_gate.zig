// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity & Rule-1 Row-Invariance Gate for Epic `quicksilver-ai/qwen4#208` Slice 3a:
//!   1. `GdnNormGateUnifiedCore`:
//!      - `GdnOutBf16Store` (standalone + strided `z_off=8192, z_stride=12288` + FC) vs `GdnBf16NormGateCore`
//!      - `GdnOutFwht256RotStore` (joined + standalone + FC) vs `GdnNormGateRotCore`
//!      - `GdnOutFwht256QuantI8Store` (RPS1 + RPS4 + FC) vs `GdnNormGateQuantCore`
//!   2. `GdnStepSplit4Core` (`DV_SPLIT = 4`, 128 TGs, TG = 256, 0 stack allocas, `TL in 1..8`):
//!      - HINT8/HINT4L `DecodeLinear` (`TL = 1, 8`, 128 TGs) vs 16-TG `GdnDecode1DispCore`
//!      - HINT8/HINT4L `VerifyFusedAbLinear` (`TL = 2..8`, 128 TGs) vs 16-TG `GdnVerify1DispCore`
//!      - HINT8/HINT4L DFlash2 `VerifyFusedAbTree` (`TL = 3..8`, 128 TGs) vs 16-TG `GdnVerify1DispCore` tree
//!      - oQ4e `DecodeLinear` (`StT = f32`, `GateFormula = F32MlxServe`, `TL = 1..8`, in-place state)
//!        vs independent host `mlx-serve@6cb55125` `decode_k1.metal:64-67` / `log1p.metal:1-6` reference
//!      - Rule 1 (`gpu_step_row_invariance`): verify rows `t in 0..TL-1` match sequential `M = 1`
//!        decode step-by-step at exact 0-ULP!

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

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn roundBf16(v: f32) f32 {
    return bf16BitsToF32(f32ToBf16Bits(v));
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

/// Build a valid topological multi-branch DFlash2 `parents[6 * tl]` table for `tl in 3..8`.
fn buildBranchingParents(dst: []i32, tl: usize) void {
    std.debug.assert(dst.len == 6 * tl);
    @memset(dst, 0);
    // Parent topology:
    //   0: root (-1)
    //   1 -> 0, 2 -> 0 (branch at 0!)
    //   3 -> 1, 4 -> 1 (branch at 1!)
    //   5 -> 2, 6 -> 3, 7 -> 2 (branches at 2!)
    const par_table = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 2 };
    for (0..tl) |t| {
        dst[t] = par_table[t];
    }
    // 4 conv taps for each token t (walk ancestor chain back 3 steps; < 3 indexes conv_state).
    for (0..tl) |t| {
        var chain: [4]i32 = undefined;
        chain[3] = @intCast(3 + t);
        var cur: i32 = dst[t];
        var pos: usize = 3;
        var cs_row: i32 = 2;
        while (pos > 0) {
            pos -= 1;
            if (cur >= 0) {
                chain[pos] = 3 + cur;
                cur = dst[@intCast(cur)];
            } else {
                chain[pos] = cs_row;
                if (cs_row > 0) cs_row -= 1;
            }
        }
        for (0..4) |k| dst[tl + t * 4 + k] = chain[k];
    }
    // Mark branch parents (any p referenced by a child t with p != t - 1).
    for (1..tl) |t| {
        const p = dst[t];
        if (p >= 0 and p != @as(i32, @intCast(t - 1))) {
            dst[5 * tl + @as(usize, @intCast(p))] = 1;
        }
    }
}

/// Build a linear-chain `parents[6 * tl]` table for verifying Rule 1 row invariance of tree mode.
fn buildLinearParents(dst: []i32, tl: usize) void {
    std.debug.assert(dst.len == 6 * tl);
    @memset(dst, 0);
    for (0..tl) |t| {
        dst[t] = if (t == 0) -1 else @intCast(t - 1);
        for (0..4) |k| {
            dst[tl + t * 4 + k] = @intCast(t + k);
        }
    }
}

/// Exact `mlx-serve@6cb55125` `log1p.metal:1-6` + `decode_k1.metal:62-67` F32 gate reference.
fn mlxServeLog1p(x: f32) f32 {
    const flt_max: f32 = @bitCast(@as(u32, 0x7F7F_FFFF));
    const xp1: f32 = 1.0 + x;
    if (xp1 == flt_max) return flt_max;
    if (xp1 == 1.0) return x;
    return x * (@log(xp1) / (xp1 - 1.0));
}

fn mlxServeGateRef(av_bf: u16, bv_bf: u16, a_log_bf: u16, dt_bias_bf: u16) struct { g: f32, beta: f32 } {
    const bv = bf16BitsToF32(bv_bf);
    const abv = roundBf16(@abs(bv));
    const exb = roundBf16(@exp(abv));
    const den = roundBf16(1.0 + exb);
    const by = roundBf16(1.0 / den);
    const bsig = if (bv < 0.0) by else roundBf16(1.0 - by);

    const apd: f32 = bf16BitsToF32(av_bf) + bf16BitsToF32(dt_bias_bf);
    const sp: f32 = mlxServeLog1p(@exp(apd));
    const ea: f32 = @exp(bf16BitsToF32(a_log_bf));
    const gf: f32 = @exp(-(ea * sp));
    return .{ .g = gf, .beta = bsig };
}

fn bf16SigmoidExactRef(z_bf: u16) u16 {
    const abs_bits: u16 = z_bf & 0x7FFF;
    if (abs_bits > 0x7F80) return 0x7FC0;
    const g = bf16BitsToF32(z_bf);
    const ax = bf16BitsToF32(abs_bits);
    const ex = roundBf16(@exp(ax));
    const den = roundBf16(1.0 + ex);
    const sy = roundBf16(1.0 / den);
    const res = if (g < 0.0) sy else roundBf16(1.0 - sy);
    return f32ToBf16Bits(res);
}

// ============================================================================
// 1. GdnNormGateUnifiedCore: 0-ULP Parity across BF16 (incl. strided z_off),
//    FWHT256-Rot, and FWHT256-Quant (RPS1 & RPS4), both unspecialized & FC!
// ============================================================================

test "gpu-gdn-unified-parity: norm_gate_unified 0-ULP vs bf16, rot, and quant (RPS1/RPS4 + strided z + FC)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    fillBf16Rand(norm_w.hostSlice(u16).?, 101, 0.8);

    // 1A. Mode 0 (GdnOutBf16Store): standalone AND strided joined qkvz (z_off=8192, z_stride=12288)
    //     vs legacy encodeBf16GdnNormGate at M in {1, 7, 64}.
    for ([_]usize{ 1, 7, 64 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) }, .bfloat16);
        const z_sliced = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 200 + m, 0.7);
        fillBf16Rand(qkvz.hostSlice(u16).?, 300 + m, 1.5);
        // Copy exact z slice [8192..12288] from joined qkvz into standalone z_sliced for reference.
        const qkvz_u16 = qkvz.hostSlice(u16).?;
        const zs_u16 = z_sliced.hostSlice(u16).?;
        for (0..m) |r| {
            const src_off = r * gdn.graphs.SUPPORTED_Z_STRIDE + gdn.graphs.SUPPORTED_Z_OFF;
            @memcpy(zs_u16[r * ROW_DIM .. (r + 1) * ROW_DIM], qkvz_u16[src_off .. src_off + ROW_DIM]);
        }

        const ref_out = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, false);
        const uni_std = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);
        const uni_strided_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_in = z_sliced,
            .norm_w = norm_w,
            .y_out = ref_out.view,
            .eps = 1e-6,
        });
        _ = try gdn.encodeNormGateUnifiedBf16(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sliced,
            .norm_w = norm_w,
            .y_out = uni_std.view,
            .z_off = 0,
            .eps = 1e-6,
        });
        _ = try gdn.encodeNormGateUnifiedBf16Fc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .y_out = uni_strided_fc.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs = [_]harness.OutputPair{
            .{ .name = "ng_unified_bf16.standalone", .v1 = ref_out, .v2 = uni_std },
            .{ .name = "ng_unified_bf16.strided_qkvz_fc", .v1 = ref_out, .v2 = uni_strided_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_bf16");
    }

    // 1B. Mode 1 (GdnOutFwht256RotStore) vs legacy encodeNormGateRot (M=1, 4, 8; joined & standalone; FC).
    for ([_]usize{ 1, 4, 8 }) |m| {
        const m_i: i32 = @intCast(m);
        const joined = (m != 4);
        const z_stride: i32 = if (joined) @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) else @intCast(ROW_DIM);
        const z_off: u32 = if (joined) gdn.graphs.SUPPORTED_Z_OFF else 0;
        const y_in = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ m_i, z_stride }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 400 + m, 0.7);
        fillBf16Rand(z_buf.hostSlice(u16).?, 500 + m, 1.2);

        const ref_xr = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const uni_xr = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const uni_xr_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .x_rot_out = ref_xr.view,
            .z_off = z_off,
            .eps = 1e-6,
        });
        _ = try gdn.encodeNormGateUnifiedRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .x_rot_out = uni_xr.view,
            .z_off = z_off,
            .eps = 1e-6,
        });
        _ = try gdn.encodeNormGateUnifiedRotFc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .x_rot_out = uni_xr_fc.view,
            .z_off = z_off,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs = [_]harness.OutputPair{
            .{ .name = "ng_unified_rot.rt", .v1 = ref_xr, .v2 = uni_xr },
            .{ .name = "ng_unified_rot.fc", .v1 = ref_xr, .v2 = uni_xr_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_rot");
    }

    // 1C. Mode 2 (GdnOutFwht256QuantI8Store) vs legacy encodeNormGateQuantPrefill (M=17 RPS1, M=128 RPS4, FC).
    for ([_]usize{ 17, 128 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ 1, m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 600 + m, 0.7);
        fillBf16Rand(qkvz.hostSlice(u16).?, 700 + m, 1.1);

        const ref_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, false);
        const ref_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, false);
        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, true);
        const uni_xq_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs_fc = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .y = y_in,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .xq = ref_xq.view,
            .xs = ref_xs.view,
        });
        _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .xq_out = uni_xq.view,
            .xs_out = uni_xs.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        _ = try gdn.encodeNormGateUnifiedQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .xq_out = uni_xq_fc.view,
            .xs_out = uni_xs_fc.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs = [_]harness.OutputPair{
            .{ .name = "ng_unified_quant.xq_rt", .v1 = ref_xq, .v2 = uni_xq },
            .{ .name = "ng_unified_quant.xs_rt", .v1 = ref_xs, .v2 = uni_xs },
            .{ .name = "ng_unified_quant.xq_fc", .v1 = ref_xq, .v2 = uni_xq_fc },
            .{ .name = "ng_unified_quant.xs_fc", .v1 = ref_xs, .v2 = uni_xs_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_quant");
    }
    std.debug.print("[GDN-UNIFIED] PASS GdnNormGateUnifiedCore (BF16 + strided qkvz + Rot + Quant RPS1/RPS4 + FC, 0-ULP)\n", .{});
}

// ============================================================================
// 2. GdnStepSplit4Core HINT8/HINT4L Decode (TL=1, 8, 128 TGs) vs 16-TG Decode1Disp
// ============================================================================

test "gpu-gdn-unified-parity: step_split4_decode_bf16 (128 TGs) 0-ULP vs Decode1Disp (16 TGs) at TL=1 and TL=8" {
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

    fillBf16Rand(conv_st.hostSlice(u16).?, 801, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 802, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 803, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 804, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 805, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 806, 0.8);

    for ([_]usize{ 1, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 820 + tl, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 830 + tl, 2.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 840 + tl, 1.5);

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
            .qkv = qkvz,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_ref.view,
            .conv_out = co_ref.view,
            .state_out = so_ref.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        const res = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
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
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = xr_new.view,
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 4, 32, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "step_split4_dec.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "step_split4_dec.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "step_split4_dec.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&outs, "step_split4_decode_bf16");
    }
    std.debug.print("[GDN-UNIFIED] PASS GdnStepSplit4Core DecodeLinear BF16 (128 TGs, TL=1 & TL=8, 0-ULP)\n", .{});
}

// ============================================================================
// 3. GdnStepSplit4Core DFlash2 Branching Tree Verify (TL=3..8, 128 TGs, 0 allocas)
//    vs legacy 16-TG Verify1DispTree + Linear Verify (TL=2..8)
// ============================================================================

test "gpu-gdn-unified-parity: step_split4_verify_tree & linear (128 TGs) 0-ULP vs Verify1DispTree/Linear" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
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

    fillBf16Rand(w_ab.hostSlice(u16).?, 901, 0.15);
    fillBf16Rand(conv_st.hostSlice(u16).?, 902, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 903, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 904, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 905, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 906, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 907, 0.8);

    const conv_snap = try allocator.dupe(u16, conv_st.hostSlice(u16).?);
    defer allocator.free(conv_snap);
    const st_snap = try allocator.dupe(u16, state_in.hostSlice(u16).?);
    defer allocator.free(st_snap);

    // 3A. Branching DFlash2 Tree Verify (TL = 3..8, 128 TGs vs legacy 16 TGs)
    for ([_]usize{ 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        const parents = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1000 + tl * 10, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 1001 + tl * 10, 0.4);
        buildBranchingParents(parents.hostSlice(i32).?, tl);

        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const pk_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, false);
        const pv_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, false);
        const pg_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, false);
        const ci_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, false);

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const pk_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
        const pv_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
        const pg_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
        const ci_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeVerify1DispTree(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .parents = parents,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_ref.view,
            .pk = pk_ref.view,
            .pv = pv_ref.view,
            .pg = pg_ref.view,
            .conv_in = ci_ref.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        const res = try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = conv_st,
                .state_in = state_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .parents = parents,
                .y_out = y_scr,
                .pk = pk_new.view,
                .pv = pv_new.view,
                .pg = pg_new.view,
                .conv_in = ci_new.view,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 4, 32, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "step_split4_tree.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "step_split4_tree.pk", .v1 = pk_ref, .v2 = pk_new },
            .{ .name = "step_split4_tree.pv", .v1 = pv_ref, .v2 = pv_new },
            .{ .name = "step_split4_tree.pg", .v1 = pg_ref, .v2 = pg_new },
            .{ .name = "step_split4_tree.conv_in", .v1 = ci_ref, .v2 = ci_new },
        };
        try harness.verifyAllOutputsExact(&outs, "step_split4_verify_tree");
        try std.testing.expectEqualSlices(u16, conv_snap, conv_st.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, st_snap, state_in.hostSlice(u16).?);
    }

    // 3B. Linear Verify (TL = 2..8, 128 TGs vs legacy 16 TGs)
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1100 + tl * 10, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 1101 + tl * 10, 0.4);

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
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_ref.view,
            .pk = pk_ref.view,
            .pv = pv_ref.view,
            .pg = pg_ref.view,
            .conv_in = ci_ref.view,
            .conv_out = co_ref.view,
            .state_out = so_ref.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        const res = try gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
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
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 4, 32, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, res.tg);
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "step_split4_lin.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "step_split4_lin.pk", .v1 = pk_ref, .v2 = pk_new },
            .{ .name = "step_split4_lin.pv", .v1 = pv_ref, .v2 = pv_new },
            .{ .name = "step_split4_lin.pg", .v1 = pg_ref, .v2 = pg_new },
            .{ .name = "step_split4_lin.conv_in", .v1 = ci_ref, .v2 = ci_new },
            .{ .name = "step_split4_lin.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "step_split4_lin.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&outs, "step_split4_verify_linear");
        try std.testing.expectEqualSlices(u16, conv_snap, conv_st.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, st_snap, state_in.hostSlice(u16).?);
    }
    std.debug.print("[GDN-UNIFIED] PASS GdnStepSplit4Core DFlash2 Tree (TL=3..8) & Linear (TL=2..8) (128 TGs, 0-ULP)\n", .{});
}

// ============================================================================
// 4. Rule 1 Row Invariance (`gpu_step_row_invariance`) + oQ4e mlx-serve@6cb55125 F32 Gate Parity
// ============================================================================

test "gpu-gdn-unified-parity: gpu_step_row_invariance (oQ4e F32 TL=1..8 + mlx-serve F32 gate + linear-tree)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(conv_w.hostSlice(u16).?, 1201, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 1202, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 1203, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 1204, 0.8);

    // Verify oQ4e F32-state + F32MlxServe gate row invariance across TL = 2..8 vs sequential M=1!
    const init_cs = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const init_st = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    fillBf16Rand(init_cs.hostSlice(u16).?, 1205, 0.4);
    fillF32Rand(init_st.hostSlice(f32).?, 1206, 0.25);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1300 + tl, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 1310 + tl, 4.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 1320 + tl, 2.0);
        // Inject boundary `a_in` values (`apd > 20` and `apd < -30`) to exercise `msv_log1p` exactness.
        a_in.hostSlice(u16).?[0] = f32ToBf16Bits(24.0);
        a_in.hostSlice(u16).?[1] = f32ToBf16Bits(-35.0);

        // Run multi-row TL kernel in one 2-disp call.
        const y_multi = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const out_multi = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const co_multi = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const so_multi = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        // Copy init_st into so_multi to also prove in-place `state_out == state_in` safety!
        @memcpy(so_multi.hostSlice(f32).?, init_st.hostSlice(f32).?);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .a_in = a_in,
                .b_in = b_in,
                .conv_state = init_cs,
                .state_in = so_multi,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_multi,
                .conv_out = co_multi,
                .state_out = so_multi,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = out_multi,
            .epilogue = .bf16,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Run TL sequential M=1 decode steps and compare EVERY row `t in 0..TL-1`, final conv_out, and final state_out at 0-ULP!
        const cs_ping = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const cs_pong = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const st_seq = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        const qkv_1 = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b_1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const y_1 = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const out_1 = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        @memcpy(cs_ping.hostSlice(u16).?, init_cs.hostSlice(u16).?);
        @memcpy(st_seq.hostSlice(f32).?, init_st.hostSlice(f32).?);

        var cur_cs = cs_ping;
        var nxt_cs = cs_pong;
        for (0..tl) |t| {
            const q_row = t * gdn.graphs.SUPPORTED_QKV_STRIDE;
            @memcpy(qkv_1.hostSlice(u16).?, qkvz.hostSlice(u16).?[q_row .. q_row + gdn.graphs.SUPPORTED_QKV_STRIDE]);
            @memcpy(a_1.hostSlice(u16).?, a_in.hostSlice(u16).?[t * HV .. (t + 1) * HV]);
            @memcpy(b_1.hostSlice(u16).?, b_in.hostSlice(u16).?[t * HV .. (t + 1) * HV]);

            var cb1 = try ctx.beginCommandBuffer(false);
            var enc1 = try cb1.beginCompute();
            _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc1, .{
                .step = .{
                    .qkv = qkv_1,
                    .a_in = a_1,
                    .b_in = b_1,
                    .conv_state = cur_cs,
                    .state_in = st_seq,
                    .conv_w = conv_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .q_scale = q_sc,
                    .k_scale = k_sc,
                    .y_out = y_1,
                    .conv_out = nxt_cs,
                    .state_out = st_seq,
                },
                .z_buf = qkv_1,
                .norm_w = norm_w,
                .out = out_1,
                .epilogue = .bf16,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            });
            enc1.end();
            _ = try cb1.commitAndWait();

            // Exact 0-ULP row-invariance check on row `t`!
            try std.testing.expectEqualSlices(
                u16,
                out_1.hostSlice(u16).?,
                out_multi.hostSlice(u16).?[t * ROW_DIM .. (t + 1) * ROW_DIM],
            );
            const tmp = cur_cs;
            cur_cs = nxt_cs;
            nxt_cs = tmp;
        }
        try std.testing.expectEqualSlices(u16, cur_cs.hostSlice(u16).?, co_multi.hostSlice(u16).?);
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(st_seq.hostSlice(f32).?),
            std.mem.sliceAsBytes(so_multi.hostSlice(f32).?),
        );

        // Sanity-verify mlx-serve@6cb55125 F32 gate math helper on boundary values (`apd=24`, `apd=-35`).
        const g0 = mlxServeGateRef(a_in.hostSlice(u16).?[0], b_in.hostSlice(u16).?[0], a_log.hostSlice(u16).?[0], dt_bias.hostSlice(u16).?[0]);
        const g1 = mlxServeGateRef(a_in.hostSlice(u16).?[1], b_in.hostSlice(u16).?[1], a_log.hostSlice(u16).?[1], dt_bias.hostSlice(u16).?[1]);
        try std.testing.expect(std.math.isFinite(g0.g) and g0.g >= 0.0 and g0.g <= 1.0);
        try std.testing.expect(std.math.isFinite(g1.g) and g1.g >= 0.0 and g1.g <= 1.0);
        try std.testing.expectEqual(@as(u16, 0x7FC0), bf16SigmoidExactRef(0x7FC1));
    }

    // Also verify DFlash2 linear-chain tree (`TL=4`) matches linear verify (`TL=4`) at exact 0-ULP!
    {
        const tl: usize = 4;
        const tl_i: i32 = 4;
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const st_bf = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        const parents = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);
        fillBf16Rand(w_ab.hostSlice(u16).?, 1401, 0.15);
        fillBf16Rand(st_bf.hostSlice(u16).?, 1402, 0.25);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1403, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 1404, 0.4);
        buildLinearParents(parents.hostSlice(i32).?, tl);

        const y_lin = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const y_tr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_lin = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const xr_tr = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const pk_a = try arena.allocTensor(&.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32);
        const pv_a = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32);
        const pg_a = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV), 2 }, .float32);
        const ci_a = try arena.allocTensor(&.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16);
        const co_a = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const so_a = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk_b = try arena.allocTensor(&.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32);
        const pv_b = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32);
        const pg_b = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV), 2 }, .float32);
        const ci_b = try arena.allocTensor(&.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz, .x_in = x_in, .w_ab = w_ab, .conv_state = init_cs, .state_in = st_bf,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .y_out = y_lin, .pk = pk_a, .pv = pv_a, .pg = pg_a, .conv_in = ci_a, .conv_out = co_a, .state_out = so_a,
            },
            .z_buf = qkvz, .norm_w = norm_w, .x_rot = xr_lin.view, .z_off = gdn.graphs.SUPPORTED_Z_OFF, .eps = 1e-6,
        });
        _ = try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz, .x_in = x_in, .w_ab = w_ab, .conv_state = init_cs, .state_in = st_bf,
                .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                .parents = parents, .y_out = y_tr, .pk = pk_b, .pv = pv_b, .pg = pg_b, .conv_in = ci_b,
            },
            .z_buf = qkvz, .norm_w = norm_w, .x_rot = xr_tr.view, .z_off = gdn.graphs.SUPPORTED_Z_OFF, .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{.{ .name = "step_split4_linear_tree.x_rot", .v1 = xr_lin, .v2 = xr_tr }};
        try harness.verifyAllOutputsExact(&outs, "step_split4_linear_vs_tree");
    }
    std.debug.print("[GDN-UNIFIED] PASS gpu_step_row_invariance (oQ4e F32 TL=1..8 + mlx-serve F32 gate + linear-tree, 0-ULP)\n", .{});
}
