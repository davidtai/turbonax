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
const n4 = @import("n4_sha256_fixture.zig");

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

/// Build a valid topological DFlash2 `parents[6 * tl]` table from `par_table[0..tl]`.
fn buildParentsFromTable(dst: []i32, par_table: []const i32) void {
    const tl = par_table.len;
    std.debug.assert(dst.len == 6 * tl);
    @memset(dst, 0);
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

/// Build a valid topological multi-branch DFlash2 `parents[6 * tl]` table for `tl in 3..8`.
fn buildBranchingParents(dst: []i32, tl: usize) void {
    // Parent topology:
    //   0: root (-1)
    //   1 -> 0, 2 -> 0 (branch at 0!)
    //   3 -> 1, 4 -> 1 (branch at 1!)
    //   5 -> 2, 6 -> 3, 7 -> 2 (branches at 2!)
    const par_table = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 2 };
    buildParentsFromTable(dst, par_table[0..tl]);
}

/// Build a highest-bank-slot DFlash2 `parents[6 * tl]` topology for `tl in 3..8`:
///   - For every `tl in 3..8`, token `tl - 1` has parent `tl - 3` (highest kept bank slot `MAX_KEPT - 1`).
///   - At `tl == 7`: includes branch `6 -> 4` (bank slot 4).
///   - At `tl == 8`: includes BOTH `6 -> 4` (bank slot 4) and `7 -> 5` (bank slot 5).
fn buildHighestBankParents(dst: []i32, tl: usize) void {
    std.debug.assert(tl >= 3 and tl <= 8);
    var par_table: [8]i32 = undefined;
    par_table[0] = -1;
    if (tl == 8) {
        // 0 -> 1 -> 2 -> 3 -> 4 -> 5, plus branches 6 -> 4 (slot 4) and 7 -> 5 (slot 5 == TL - 3).
        par_table = .{ -1, 0, 1, 2, 3, 4, 4, 5 };
    } else {
        for (1..tl - 1) |t| {
            par_table[t] = @intCast(t - 1);
        }
        // Final token restores from the highest valid bank slot `tl - 3`.
        par_table[tl - 1] = @intCast(tl - 3);
    }
    buildParentsFromTable(dst, par_table[0..tl]);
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

        const uni_std = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);
        const uni_strided_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, false);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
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
            .{ .name = "ng_unified_bf16.strided_qkvz_fc_vs_standalone", .v1 = uni_strided_fc, .v2 = uni_std },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_bf16");
        try n4.expectTensorKeyFmt("gdn_ng_bf16_m{d}", .{m}, uni_std.view);
    }

    // 1B. Mode 1 (GdnOutFwht256RotStore) vs N4 legacy golden (M=1, 4, 8; joined & standalone; RT == FC).
    for ([_]usize{ 1, 4, 8 }) |m| {
        const m_i: i32 = @intCast(m);
        const joined = (m != 4);
        const z_stride: i32 = if (joined) @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) else @intCast(ROW_DIM);
        const z_off: u32 = if (joined) gdn.graphs.SUPPORTED_Z_OFF else 0;
        const y_in = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ m_i, z_stride }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 400 + m, 0.7);
        fillBf16Rand(z_buf.hostSlice(u16).?, 500 + m, 1.2);

        const uni_xr = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const uni_xr_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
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
            .{ .name = "ng_unified_rot.fc_vs_rt", .v1 = uni_xr, .v2 = uni_xr_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_rot");
        try n4.expectTensorKeyFmt("gdn_ng_rot_m{d}", .{m}, uni_xr.view);
    }

    // 1C. Mode 2 (GdnOutFwht256QuantI8Store) vs N4 legacy golden (M=17 RPS1, M=128 RPS4, RT == FC).
    for ([_]usize{ 17, 128 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ 1, m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 600 + m, 0.7);
        fillBf16Rand(qkvz.hostSlice(u16).?, 700 + m, 1.1);

        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, false);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, false);
        const uni_xq_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs_fc = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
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
            .{ .name = "ng_unified_quant.xq_fc_vs_rt", .v1 = uni_xq, .v2 = uni_xq_fc },
            .{ .name = "ng_unified_quant.xs_fc_vs_rt", .v1 = uni_xs, .v2 = uni_xs_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "norm_gate_unified_quant");
        try n4.expectTensorKeyFmt("gdn_ng_quant_m{d}_xq", .{m}, uni_xq.view);
        try n4.expectTensorKeyFmt("gdn_ng_quant_m{d}_xs", .{m}, uni_xs.view);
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

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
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

        try harness.assertGuardTailUntouched(xr_new);
        try harness.assertGuardTailUntouched(co_new);
        try harness.assertGuardTailUntouched(so_new);
        {
            var s: n4.Stream = .{};
            s.updateTensor(xr_new.view);
            s.updateTensor(co_new.view);
            s.updateTensor(so_new.view);
            try n4.expectHexKeyFmt("gdn_dec_tl{d}", .{tl}, s.finalHex());
        }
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
    //     Tests both multi-branch and highest-bank-slot (`t = TL - 1` -> `par = TL - 3`, plus
    //     `6 -> 4` and `7 -> 5` at TL=8) topologies.
    for ([_]usize{ 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        const parents = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1000 + tl * 10, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 1001 + tl * 10, 0.4);

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const pk_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
        const pv_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
        const pg_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
        const ci_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);

        // At TL=3 there is only one non-linear rooted tree (`[-1, 0, 0]`), so `br` and `hb`
        // produce the exact same parent table; pin that algebraically and skip redundant `hb` at TL=3,
        // while pinning that `br` and `hb` are distinct topologies for every TL in 4..8.
        {
            var br_chk: [6 * 8]i32 = undefined;
            var hb_chk: [6 * 8]i32 = undefined;
            buildBranchingParents(br_chk[0 .. 6 * tl], tl);
            buildHighestBankParents(hb_chk[0 .. 6 * tl], tl);
            if (tl == 3) {
                try std.testing.expectEqualSlices(i32, br_chk[0 .. 6 * tl], hb_chk[0 .. 6 * tl]);
            } else {
                try std.testing.expect(!std.mem.eql(i32, br_chk[0 .. 6 * tl], hb_chk[0 .. 6 * tl]));
            }
        }

        for ([_]bool{ false, true }) |highest_bank| {
            if (highest_bank and tl == 3) continue;
            const p_slice = parents.hostSlice(i32).?;
            if (highest_bank) {
                buildHighestBankParents(p_slice, tl);
                // Explicitly assert the highest kept bank slot (`tl - 3`) and `6->4`, `7->5` are exercised.
                try std.testing.expectEqual(@as(i32, @intCast(tl - 3)), p_slice[tl - 1]);
                try std.testing.expectEqual(@as(i32, 1), p_slice[5 * tl + (tl - 3)]);
                if (tl == 7) {
                    try std.testing.expectEqual(@as(i32, 4), p_slice[6]);
                    try std.testing.expectEqual(@as(i32, 1), p_slice[5 * 7 + 4]);
                } else if (tl == 8) {
                    try std.testing.expectEqual(@as(i32, 4), p_slice[6]);
                    try std.testing.expectEqual(@as(i32, 5), p_slice[7]);
                    try std.testing.expectEqual(@as(i32, 1), p_slice[5 * 8 + 4]);
                    try std.testing.expectEqual(@as(i32, 1), p_slice[5 * 8 + 5]);
                }
            } else {
                buildBranchingParents(p_slice, tl);
            }

            try xr_new.resetSentinel();
            try pk_new.resetSentinel();
            try pv_new.resetSentinel();
            try pg_new.resetSentinel();
            try ci_new.resetSentinel();

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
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

            try harness.assertGuardTailUntouched(xr_new);
            try harness.assertGuardTailUntouched(pk_new);
            try harness.assertGuardTailUntouched(pv_new);
            try harness.assertGuardTailUntouched(pg_new);
            try harness.assertGuardTailUntouched(ci_new);
            {
                var s: n4.Stream = .{};
                s.updateTensor(xr_new.view);
                s.updateTensor(pk_new.view);
                s.updateTensor(pv_new.view);
                s.updateTensor(pg_new.view);
                s.updateTensor(ci_new.view);
                try n4.expectHexKeyFmt("gdn_ver_tree_tl{d}_{s}", .{ tl, if (highest_bank) "hb" else "br" }, s.finalHex());
            }
            try std.testing.expectEqualSlices(u16, conv_snap, conv_st.hostSlice(u16).?);
            try std.testing.expectEqualSlices(u16, st_snap, state_in.hostSlice(u16).?);
        }
    }

    // 3B. Linear Verify (TL = 2..8, 128 TGs vs N4 legacy golden)
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1100 + tl * 10, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 1101 + tl * 10, 0.4);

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

        try harness.assertGuardTailUntouched(xr_new);
        try harness.assertGuardTailUntouched(pk_new);
        try harness.assertGuardTailUntouched(pv_new);
        try harness.assertGuardTailUntouched(pg_new);
        try harness.assertGuardTailUntouched(ci_new);
        try harness.assertGuardTailUntouched(co_new);
        try harness.assertGuardTailUntouched(so_new);
        {
            var s: n4.Stream = .{};
            s.updateTensor(xr_new.view);
            s.updateTensor(pk_new.view);
            s.updateTensor(pv_new.view);
            s.updateTensor(pg_new.view);
            s.updateTensor(ci_new.view);
            s.updateTensor(co_new.view);
            s.updateTensor(so_new.view);
            try n4.expectHexKeyFmt("gdn_ver_lin_tl{d}", .{tl}, s.finalHex());
        }
        try std.testing.expectEqualSlices(u16, conv_snap, conv_st.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, st_snap, state_in.hostSlice(u16).?);
    }
    std.debug.print("[GDN-UNIFIED] PASS GdnStepSplit4Core DFlash2 Tree (TL=3..8) & Linear (TL=2..8) (128 TGs, 0-ULP)\n", .{});
}

// ============================================================================
// 4. Rule 1 Row Invariance (`gpu_step_row_invariance`):
//    - BF16 DecodeLinear `TL = 8` (in-place `state_out == state_in`) vs 8 sequential `M = 1` steps
//    - DFlash2 linear-chain tree (`TL = 4`) vs linear verify (`TL = 4`)
// ============================================================================

test "gpu-gdn-unified-parity: gpu_step_row_invariance (BF16 TL=8 vs 8x M=1 + linear-tree)" {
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

    // Verify BF16-state DecodeLinear row invariance: TL = 8 vs 8 sequential M = 1 steps!
    const init_cs = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const init_st = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    fillBf16Rand(init_cs.hostSlice(u16).?, 1205, 0.4);
    fillBf16Rand(init_st.hostSlice(u16).?, 1206, 0.25);

    {
        const tl: usize = 8;
        const tl_i: i32 = 8;
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 1300 + tl, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 1310 + tl, 4.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 1320 + tl, 2.0);
        // Inject boundary `a_in` values (`apd > 20` and `apd < -30`) to exercise softplus extremes.
        a_in.hostSlice(u16).?[0] = f32ToBf16Bits(24.0);
        a_in.hostSlice(u16).?[1] = f32ToBf16Bits(-35.0);

        // Run multi-row TL=8 kernel in one 2-disp call with in-place `state_out == state_in`.
        const y_multi = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const out_multi = try arena.allocTensor(&.{ tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const co_multi = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const so_multi = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        @memcpy(so_multi.hostSlice(u16).?, init_st.hostSlice(u16).?);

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
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Run 8 sequential M=1 decode steps and compare EVERY row `t in 0..7`, final conv_out, and final state_out at 0-ULP!
        const cs_ping = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const cs_pong = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const st_seq = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const qkv_1 = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b_1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const y_1 = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const out_1 = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .bfloat16);
        @memcpy(cs_ping.hostSlice(u16).?, init_cs.hostSlice(u16).?);
        @memcpy(st_seq.hostSlice(u16).?, init_st.hostSlice(u16).?);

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
                .epilogue = .fwht256_rot,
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
        try std.testing.expectEqualSlices(u16, st_seq.hostSlice(u16).?, so_multi.hostSlice(u16).?);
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
                .qkv = qkvz,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = init_cs,
                .state_in = st_bf,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_lin,
                .pk = pk_a,
                .pv = pv_a,
                .pg = pg_a,
                .conv_in = ci_a,
                .conv_out = co_a,
                .state_out = so_a,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_lin.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        _ = try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = init_cs,
                .state_in = st_bf,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .parents = parents,
                .y_out = y_tr,
                .pk = pk_b,
                .pv = pv_b,
                .pg = pg_b,
                .conv_in = ci_b,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_tr.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{.{ .name = "step_split4_linear_tree.x_rot", .v1 = xr_lin, .v2 = xr_tr }};
        try harness.verifyAllOutputsExact(&outs, "step_split4_linear_vs_tree");
    }
    std.debug.print("[GDN-UNIFIED] PASS gpu_step_row_invariance (BF16 TL=8 vs 8x M=1 + linear-tree, 0-ULP)\n", .{});
}

// ============================================================================
// 5. GPU Mutants for GdnStepSplit4Core VerifyFusedAbTree (TL=8, slots 4 & 5):
//    - Restore from wrong parent (`par - 1`)
//    - Skip BF16 state round
//    - Unbalanced A/B tree reduction order & swapped A/B channel order
// ============================================================================

test "gpu-gdn-unified-parity: step_split4_verify_tree GPU mutants (wrong parent, no bf16 round, A/B order)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const tl: usize = 8;
    const tl_i: i32 = 8;
    const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const parents = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);

    fillBf16Rand(qkvz.hostSlice(u16).?, 2001, 0.5);
    fillBf16Rand(x_in.hostSlice(u16).?, 2002, 0.4);
    fillBf16Rand(w_ab.hostSlice(u16).?, 2003, 0.15);
    fillBf16Rand(conv_st.hostSlice(u16).?, 2004, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 2005, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 2006, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 2007, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 2008, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 2009, 0.8);

    // Highest-bank-slot topology: 6 -> 4 (slot 4) and 7 -> 5 (slot 5 == TL - 3).
    buildHighestBankParents(parents.hostSlice(i32).?, tl);

    // Plant exact cancelling 8-chunk A-channel terms at token 0, head 0 (chunks 0..7, sub_chunk=16):
    //   p0 = +2^24, p4 = -2^24, p5 = +0.25, p6 = +0.25, others 0.
    //   Balanced `((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))` evaluates to 0.0 (0.25 absorbed into -2^24),
    //   whereas sequential `((((((p0+p1)+p2)+p3)+p4)+p5)+p6)+p7` cancels 2^24 first and gives +0.5.
    const x_u16 = x_in.hostSlice(u16).?;
    const w_u16 = w_ab.hostSlice(u16).?;
    const w_str: usize = 2 * HV;
    @memset(x_u16[0..128], 0);
    for (0..w_str) |col| {
        w_u16[0 * w_str + col] = 0;
        w_u16[64 * w_str + col] = 0;
    }
    x_u16[0] = f32ToBf16Bits(4096.0);
    w_u16[0 * w_str + 0] = f32ToBf16Bits(4096.0);
    x_u16[64] = f32ToBf16Bits(-4096.0);
    w_u16[64 * w_str + 0] = f32ToBf16Bits(4096.0);
    x_u16[80] = f32ToBf16Bits(0.5);
    w_u16[80 * w_str + 0] = f32ToBf16Bits(0.5);
    x_u16[96] = f32ToBf16Bits(0.5);
    w_u16[96 * w_str + 0] = f32ToBf16Bits(0.5);

    const xr_ref = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
    const pk_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, false);
    const pv_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, false);
    const pg_ref = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, false);
    const ci_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, false);

    const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
    const xr_mut = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
    const pk_mut = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
    const pv_mut = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
    const pg_mut = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
    const ci_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);

    // Produce unmutated baseline outputs once and pin bit-exact against N4 legacy golden!
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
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
                .pk = pk_ref.view,
                .pv = pv_ref.view,
                .pg = pg_ref.view,
                .conv_in = ci_ref.view,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_ref.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();
        var s: n4.Stream = .{};
        s.updateTensor(xr_ref.view);
        s.updateTensor(pk_ref.view);
        s.updateTensor(pv_ref.view);
        s.updateTensor(pg_ref.view);
        s.updateTensor(ci_ref.view);
        try n4.expectHexKey("gdn_mut_tree_tl8", s.finalHex());
    }

    const MutCtx = struct {
        step_spec: gdn.StepSplit4VerifyTreeSpec,
        z_buf: qs.Tensor,
        norm_w: qs.Tensor,
        x_rot: qs.Tensor,
    };
    const mctx: MutCtx = .{
        .step_spec = .{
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
            .pk = pk_mut.view,
            .pv = pv_mut.view,
            .pg = pg_mut.view,
            .conv_in = ci_mut.view,
        },
        .z_buf = qkvz,
        .norm_w = norm_w,
        .x_rot = xr_mut.view,
    };
    const Dispatch = struct {
        fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) anyerror!void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeStepSplit4VerifyTreeWithPso(&enc, pso, u.step_spec);
            enc.memoryBarrierBuffers();
            _ = try gdn.encodeNormGateUnifiedRot(c.dev, &c.pipelines, &enc, .{
                .y_in = u.step_spec.y_out,
                .z_buf = u.z_buf,
                .norm_w = u.norm_w,
                .x_rot_out = u.x_rot,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
    };

    const outs = [_]harness.OutputPair{
        .{ .name = "tree_mut.x_rot", .v1 = xr_ref, .v2 = xr_mut },
        .{ .name = "tree_mut.pk", .v1 = pk_ref, .v2 = pk_mut },
        .{ .name = "tree_mut.pv", .v1 = pv_ref, .v2 = pv_mut },
        .{ .name = "tree_mut.pg", .v1 = pg_ref, .v2 = pg_mut },
        .{ .name = "tree_mut.conv_in", .v1 = ci_ref, .v2 = ci_mut },
    };

    const cases = [_]harness.MutantExpectation{
        .{
            .patch = .{
                .name = "tree_restore_wrong_parent",
                .site_class = .indexing,
                .needle = "kept.load(par, s0, s1, s2, s3);",
                .replacement = "kept.load(par > 0 ? (par - 1) : 0, s0, s1, s2, s3);",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            .unchanged_outputs = &.{ 1, 2, 3, 4 },
        },
        .{
            .patch = .{
                .name = "tree_skip_bf16_state_round",
                .site_class = .rounding,
                .needle = "const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));\n            st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));",
                .replacement = "(void)st;",
            },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            .unchanged_outputs = &.{ 1, 2, 3, 4 },
        },
        .{
            .patch = .{
                .name = "tree_ab_unbalanced_reduction",
                .site_class = .reduction,
                .needle = "acc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));",
                .replacement = "acc = ((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7;",
            },
            .killed_outputs = &.{
                .{ .output_idx = 0, .min_kills = 1 },
                .{ .output_idx = 3, .min_kills = 1 },
            },
            .unchanged_outputs = &.{ 1, 2, 4 },
        },
        .{
            .patch = .{
                .name = "tree_ab_swapped_channels",
                .site_class = .stride,
                .needle = "smem.red_ab[sgid][0] = acc;\n                    smem.red_ab[sgid][1] = tot_b;",
                .replacement = "smem.red_ab[sgid][0] = tot_b;\n                    smem.red_ab[sgid][1] = acc;",
            },
            .killed_outputs = &.{
                .{ .output_idx = 0, .min_kills = 1 },
                .{ .output_idx = 3, .min_kills = 1 },
            },
            .unchanged_outputs = &.{ 1, 2, 4 },
        },
    };

    const bundle = try gdn.gdn_unified.stepVerTreeBundle(8);
    try harness.runGpuMutantSuite(
        MutCtx,
        allocator,
        &ctx,
        "step_split4_verify_tree_tl8",
        bundle.fn_name_z,
        bundle.msl_source.?,
        bundle.math_mode,
        &outs,
        &cases,
        mctx,
        Dispatch.run,
    );
    std.debug.print("[GDN-UNIFIED] PASS step_split4_verify_tree GPU mutants (4/4 killed: wrong parent, no bf16 round, A/B order & swap)\n", .{});
}

// ============================================================================
// 6. Accepted Layouts with Zero-ULP Parity vs Legacy:
//    - Standalone `qkv` stride 8192 (`[1, tl, 8192]`)
//    - Standalone `z` (`[1, tl, 4096]`, `z_off = 0`)
//    - Joined `ab` (`[1, tl, 64]`, `a_off = 0, b_off = 32`)
//    - Legacy generic `encodeNormGateQuant` comparison on standalone `z`
// ============================================================================

test "gpu-gdn-unified-parity: accepted layouts (standalone qkv 8192, standalone z 4096, joined ab 64)" {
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

    fillBf16Rand(w_ab.hostSlice(u16).?, 3001, 0.15);
    fillBf16Rand(conv_st.hostSlice(u16).?, 3002, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 3003, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 3004, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 3005, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 3006, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 3007, 0.8);

    // 6A. Decode (TL = 1, 8; RT & FC): standalone qkv (8192) + standalone z (4096, z_off=0) + joined ab (64, 0, 32).
    for ([_]usize{ 1, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkv_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(C_DIM) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const ab_joined = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        fillBf16Rand(qkv_sa.hostSlice(u16).?, 3100 + tl, 0.5);
        fillBf16Rand(z_sa.hostSlice(u16).?, 3110 + tl, 1.3);
        fillBf16Rand(ab_joined.hostSlice(u16).?, 3120 + tl, 2.0);

        const y_rt = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_rt = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_rt = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_rt = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const y_fc = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_fc = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_fc = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_fc = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkv_sa,
                .a_in = ab_joined,
                .b_in = ab_joined,
                .conv_state = conv_st,
                .state_in = state_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_rt,
                .conv_out = co_rt.view,
                .state_out = so_rt.view,
                .a_off = gdn.graphs.SUPPORTED_A_OFF,
                .b_off = gdn.graphs.SUPPORTED_B_OFF,
            },
            .z_buf = z_sa,
            .norm_w = norm_w,
            .out = xr_rt.view,
            .epilogue = .fwht256_rot,
            .z_off = 0,
            .eps = 1e-6,
        });
        _ = try gdn.encodeStepSplit4DecodeFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv_sa,
            .a_in = ab_joined,
            .b_in = ab_joined,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .y_out = y_fc,
            .conv_out = co_fc.view,
            .state_out = so_fc.view,
            .a_off = gdn.graphs.SUPPORTED_A_OFF,
            .b_off = gdn.graphs.SUPPORTED_B_OFF,
        });
        enc.memoryBarrierBuffers();
        _ = try gdn.encodeNormGateUnifiedRotFc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_fc,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .x_rot_out = xr_fc.view,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const outs = [_]harness.OutputPair{
            .{ .name = "layout_dec_fc_vs_rt.x_rot", .v1 = xr_rt, .v2 = xr_fc },
            .{ .name = "layout_dec_fc_vs_rt.conv_out", .v1 = co_rt, .v2 = co_fc },
            .{ .name = "layout_dec_fc_vs_rt.state_out", .v1 = so_rt, .v2 = so_fc },
        };
        try harness.verifyAllOutputsExact(&outs, "layout_decode_standalone_qkv_z_joined_ab");
        {
            var s: n4.Stream = .{};
            s.updateTensor(xr_rt.view);
            s.updateTensor(co_rt.view);
            s.updateTensor(so_rt.view);
            try n4.expectHexKeyFmt("gdn_layout_dec_tl{d}", .{tl}, s.finalHex());
        }
    }

    // 6B. Linear Verify (TL = 4): standalone qkv (8192) + standalone z (4096, z_off=0).
    {
        const tl_i: i32 = 4;
        const qkv_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(C_DIM) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        fillBf16Rand(qkv_sa.hostSlice(u16).?, 3201, 0.5);
        fillBf16Rand(z_sa.hostSlice(u16).?, 3202, 1.1);
        fillBf16Rand(x_in.hostSlice(u16).?, 3203, 0.4);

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
        _ = try gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkv_sa,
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
            .z_buf = z_sa,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(xr_new);
        try harness.assertGuardTailUntouched(pk_new);
        try harness.assertGuardTailUntouched(pv_new);
        try harness.assertGuardTailUntouched(pg_new);
        try harness.assertGuardTailUntouched(ci_new);
        try harness.assertGuardTailUntouched(co_new);
        try harness.assertGuardTailUntouched(so_new);
        {
            var s: n4.Stream = .{};
            s.updateTensor(xr_new.view);
            s.updateTensor(pk_new.view);
            s.updateTensor(pv_new.view);
            s.updateTensor(pg_new.view);
            s.updateTensor(ci_new.view);
            s.updateTensor(co_new.view);
            s.updateTensor(so_new.view);
            try n4.expectHexKey("gdn_layout_ver_lin_tl4", s.finalHex());
        }
    }

    // 6C. Tree Verify (TL = 8, highest-bank topology): standalone qkv (8192) + standalone z (4096, z_off=0).
    {
        const tl: usize = 8;
        const tl_i: i32 = 8;
        const qkv_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(C_DIM) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        const parents = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);
        fillBf16Rand(qkv_sa.hostSlice(u16).?, 3301, 0.5);
        fillBf16Rand(z_sa.hostSlice(u16).?, 3302, 1.1);
        fillBf16Rand(x_in.hostSlice(u16).?, 3303, 0.4);
        buildHighestBankParents(parents.hostSlice(i32).?, tl);

        const y_scr = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_new = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const pk_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
        const pv_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
        const pg_new = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
        const ci_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4VerifyTree2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkv_sa,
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
            .z_buf = z_sa,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(xr_new);
        try harness.assertGuardTailUntouched(pk_new);
        try harness.assertGuardTailUntouched(pv_new);
        try harness.assertGuardTailUntouched(pg_new);
        try harness.assertGuardTailUntouched(ci_new);
        {
            var s: n4.Stream = .{};
            s.updateTensor(xr_new.view);
            s.updateTensor(pk_new.view);
            s.updateTensor(pv_new.view);
            s.updateTensor(pg_new.view);
            s.updateTensor(ci_new.view);
            try n4.expectHexKey("gdn_layout_ver_tree_tl8", s.finalHex());
        }
    }

    // 6D. QuantI8 (M=17 RPS1, M=128 RPS4; RT & FC): standalone z (4096, z_off=0) vs N4 legacy golden.
    for ([_]usize{ 17, 128 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, m_i, @intCast(ROW_DIM) }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 3400 + m, 0.7);
        fillBf16Rand(z_sa.hostSlice(u16).?, 3500 + m, 1.1);

        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, false);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, false);
        const uni_xq_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs_fc = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .xq_out = uni_xq.view,
            .xs_out = uni_xs.view,
            .z_off = 0,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        _ = try gdn.encodeNormGateUnifiedQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .xq_out = uni_xq_fc.view,
            .xs_out = uni_xs_fc.view,
            .z_off = 0,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs = [_]harness.OutputPair{
            .{ .name = "layout_quant_sa_z.xq_fc_vs_rt", .v1 = uni_xq, .v2 = uni_xq_fc },
            .{ .name = "layout_quant_sa_z.xs_fc_vs_rt", .v1 = uni_xs, .v2 = uni_xs_fc },
        };
        try harness.verifyAllOutputsExact(&pairs, "layout_quant_standalone_z");
        try n4.expectTensorKeyFmt("gdn_layout_quant_m{d}_xq", .{m}, uni_xq.view);
        try n4.expectTensorKeyFmt("gdn_layout_quant_m{d}_xs", .{m}, uni_xs.view);
    }
    std.debug.print("[GDN-UNIFIED] PASS accepted layouts (standalone qkv 8192, standalone z 4096, joined ab 64, 0-ULP)\n", .{});
}

// ============================================================================
// 7. NaN/Inf Row for GdnOutFwht256QuantI8Store (RPS1 + RPS4 + FC):
//    Documented non-finite rule: unified QuantI8 uses `qs_max_nan_f32` /
//    `qs_simd_max_nan_f32` / `qs_floor_nonfinite_f32`, so any NaN or Inf
//    entering a 256-element FWHT block keeps `NaN` in `xs_out[blk, row]`
//    (whereas legacy `fast::max` swallows NaN). All finite blocks in the same
//    dispatch remain 0-ULP identical to legacy `encodeNormGateQuantPrefill`.
// ============================================================================

test "gpu-gdn-unified-parity: norm_gate_unified_quant NaN/Inf rule (keeps NaN, finite blocks 0-ULP)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const BF16_QNAN: u16 = 0x7FC0;
    const BF16_POS_INF: u16 = 0x7F80;
    const BF16_NEG_INF: u16 = 0xFF80;
    const n_blk: usize = HV / 2;

    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    fillBf16Rand(norm_w.hostSlice(u16).?, 4001, 0.8);

    // 7A. Mixed finite + poisoned blocks at M=17 (RPS1) and M=128 (RPS4), both RT and FC.
    const Poison = struct { row: usize, blk: usize };
    const poisons = [_]Poison{
        .{ .row = 0, .blk = 0 }, // y_in = qNaN
        .{ .row = 1, .blk = 1 }, // y_in = +Inf (inv_rms=0 -> (+Inf)*0 = NaN)
        .{ .row = 2, .blk = 2 }, // y_in = -Inf (inv_rms=0 -> (-Inf)*0 = NaN)
        .{ .row = 3, .blk = 3 }, // z_buf = qNaN
    };

    for ([_]usize{ 17, 128 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ 1, m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) }, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 4100 + m, 0.7);
        fillBf16Rand(qkvz.hostSlice(u16).?, 4200 + m, 1.1);

        const y_u16 = y_in.hostSlice(u16).?;
        const z_u16 = qkvz.hostSlice(u16).?;
        // Inject non-finite inputs strictly into the 4 poisoned (row, blk) cells.
        y_u16[(poisons[0].row * HV + poisons[0].blk * 2) * DV + 7] = BF16_QNAN;
        y_u16[(poisons[1].row * HV + poisons[1].blk * 2) * DV + 19] = BF16_POS_INF;
        y_u16[(poisons[2].row * HV + poisons[2].blk * 2) * DV + 31] = BF16_NEG_INF;
        z_u16[poisons[3].row * gdn.graphs.SUPPORTED_Z_STRIDE + gdn.graphs.SUPPORTED_Z_OFF + (poisons[3].blk * 2) * DV + 5] = BF16_QNAN;

        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_blk), m_i }, .float32, true);
        const uni_xq_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs_fc = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_blk), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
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

        try harness.assertGuardTailUntouched(uni_xq);
        try harness.assertGuardTailUntouched(uni_xs);
        try harness.assertGuardTailUntouched(uni_xq_fc);
        try harness.assertGuardTailUntouched(uni_xs_fc);

        const u_xq = uni_xq.raw.hostSlice(i8).?;
        const u_xs = uni_xs.raw.hostSlice(f32).?;
        const f_xq = uni_xq_fc.raw.hostSlice(i8).?;
        const f_xs = uni_xs_fc.raw.hostSlice(f32).?;

        var fin_stream: n4.Stream = .{};
        for (0..n_blk) |blk| {
            for (0..m) |row| {
                const is_poisoned = blk_p: {
                    for (poisons) |po| {
                        if (po.row == row and po.blk == blk) break :blk_p true;
                    }
                    break :blk_p false;
                };
                const xs_idx = blk * m + row;
                if (is_poisoned) {
                    // Unified QuantI8 MUST preserve NaN (not swallow it into floor_s or finite).
                    try std.testing.expect(std.math.isNan(u_xs[xs_idx]));
                    try std.testing.expect(std.math.isNan(f_xs[xs_idx]));
                    // Confirm sentinel was overwritten (kernel actually wrote a NaN scale, not untouched V2 sentinel).
                    const u_bits: u32 = @bitCast(u_xs[xs_idx]);
                    const f_bits: u32 = @bitCast(f_xs[xs_idx]);
                    try std.testing.expect(u_bits != harness.SENTINEL_F32_BITS_V2);
                    try std.testing.expect(f_bits != harness.SENTINEL_F32_BITS_V2);
                    // Also check poisoned block's xq overwritten and identical across RT and FC.
                    const q_off = row * ROW_DIM + blk * 256;
                    try std.testing.expectEqualSlices(i8, u_xq[q_off .. q_off + 256], f_xq[q_off .. q_off + 256]);
                    for (u_xq[q_off .. q_off + 256]) |qv| {
                        try std.testing.expect(qv != harness.SENTINEL_I8_V2);
                    }
                } else {
                    // All finite blocks in the same dispatch MUST match N4 legacy golden & RT == FC at exact 0-ULP!
                    const u_bits: u32 = @bitCast(u_xs[xs_idx]);
                    const f_bits: u32 = @bitCast(f_xs[xs_idx]);
                    try std.testing.expectEqual(u_bits, f_bits);
                    const q_off = row * ROW_DIM + blk * 256;
                    try std.testing.expectEqualSlices(i8, u_xq[q_off .. q_off + 256], f_xq[q_off .. q_off + 256]);
                    fin_stream.updateSlice(u32, &.{u_bits});
                    fin_stream.updateSlice(i8, u_xq[q_off .. q_off + 256]);
                }
            }
        }
        try n4.expectHexKeyFmt("gdn_nan_finite_m{d}", .{m}, fin_stream.finalHex());
    }

    // 7B. Two +Inf entries entering FWHT-256 via `norm_w[0] = +Inf` (both heads in each 256-block
    //     produce +Inf): FWHT butterfly mixes +Inf - (+Inf) -> NaN, so `xs` MUST be NaN (never +Inf
    //     or floor_s) and `xq` must overwrite its sentinel cleanly.
    {
        const m: usize = 2;
        const m_i: i32 = 2;
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, m_i, @intCast(ROW_DIM) }, .bfloat16);
        const nw_inf = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 4301, 0.7);
        fillBf16Rand(z_sa.hostSlice(u16).?, 4302, 0.5);
        fillBf16Rand(nw_inf.hostSlice(u16).?, 4303, 0.8);
        // Ensure lane 0 is strictly non-zero finite so `y_norm * (+Inf) = ±Inf` (not `0 * Inf`).
        for (0..m) |r| {
            for (0..HV) |h| {
                y_in.hostSlice(u16).?[(r * HV + h) * DV + 0] = f32ToBf16Bits(1.0);
                z_sa.hostSlice(u16).?[(r * HV + h) * DV + 0] = f32ToBf16Bits(1.0);
            }
        }
        nw_inf.hostSlice(u16).?[0] = BF16_POS_INF;

        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_blk), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sa,
            .norm_w = nw_inf,
            .xq_out = uni_xq.view,
            .xs_out = uni_xs.view,
            .z_off = 0,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(uni_xq);
        try harness.assertGuardTailUntouched(uni_xs);
        const u_xs = uni_xs.raw.hostSlice(f32).?;
        const u_xq = uni_xq.raw.hostSlice(i8).?;
        for (0..n_blk * m) |i| {
            try std.testing.expect(std.math.isNan(u_xs[i]));
            const bits: u32 = @bitCast(u_xs[i]);
            try std.testing.expect(bits != harness.SENTINEL_F32_BITS_V2);
        }
        // Every poisoned block's xq must be overwritten (NaN * inv -> clamp(rint(NaN), -127, 127) != V2 sentinel 0xA5).
        for (0..m * ROW_DIM) |i| {
            try std.testing.expect(u_xq[i] != harness.SENTINEL_I8_V2);
        }
    }

    // 7C. Single +Inf entering FWHT-256 in block 0 (all other 255 elements finite):
    //     A single ±Inf in a 256-block spreads ±Inf to all 256 FWHT outputs with no Inf - Inf
    //     cancellation, so `xs` MUST be `+Inf` (never finite/floor_s), and `xq` must overwrite
    //     its sentinel cleanly (identical across RT and FC).
    {
        const m: usize = 2;
        const m_i: i32 = 2;
        const y_in = try arena.allocTensor(&.{ 1, m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, m_i, @intCast(ROW_DIM) }, .bfloat16);
        const nw_big = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        @memset(y_in.hostSlice(u16).?, 0);
        @memset(z_sa.hostSlice(u16).?, f32ToBf16Bits(1.0));
        @memset(nw_big.hostSlice(u16).?, f32ToBf16Bits(1.0));
        // `nw_big[0] = 1e38` (BF16 finite): on head 0 (`y[0]=1`, rest 0) `inv_rms = sqrt(128)`,
        // so `bfloat(y_norm * 1e38 * sigmoid(1))` overflows to `+Inf` ONLY at `(h=0, d=0)`.
        // On head 1 (`y[0]=1, y[1]=1e20`), `inv_rms = sqrt(128)/1e20`, so `(h=1, d=0)` stays finite (~1e19)!
        nw_big.hostSlice(u16).?[0] = f32ToBf16Bits(1.0e38);
        for (0..m) |r| {
            // Head 0: single +Inf at d=0
            y_in.hostSlice(u16).?[(r * HV + 0) * DV + 0] = f32ToBf16Bits(1.0);
            // Head 1..HV-1: finite everywhere (large y[1] keeps y_norm[0] * 1e38 finite)
            for (1..HV) |h| {
                y_in.hostSlice(u16).?[(r * HV + h) * DV + 0] = f32ToBf16Bits(1.0);
                y_in.hostSlice(u16).?[(r * HV + h) * DV + 1] = f32ToBf16Bits(1.0e20);
            }
        }

        const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_blk), m_i }, .float32, true);
        const uni_xq_fc = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
        const uni_xs_fc = try harness.allocGuardedTensor(&arena, &.{ @intCast(n_blk), m_i }, .float32, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sa,
            .norm_w = nw_big,
            .xq_out = uni_xq.view,
            .xs_out = uni_xs.view,
            .z_off = 0,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        _ = try gdn.encodeNormGateUnifiedQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .y_in = y_in,
            .z_buf = z_sa,
            .norm_w = nw_big,
            .xq_out = uni_xq_fc.view,
            .xs_out = uni_xs_fc.view,
            .z_off = 0,
            .eps = 1e-6,
            .floor_s = 1e-20,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(uni_xq);
        try harness.assertGuardTailUntouched(uni_xs);
        try harness.assertGuardTailUntouched(uni_xq_fc);
        try harness.assertGuardTailUntouched(uni_xs_fc);

        const u_xs = uni_xs.raw.hostSlice(f32).?;
        const f_xs = uni_xs_fc.raw.hostSlice(f32).?;
        const u_xq = uni_xq.raw.hostSlice(i8).?;
        const f_xq = uni_xq_fc.raw.hostSlice(i8).?;
        for (0..m) |r| {
            // Block 0 (single +Inf): xs MUST be +Inf, RT == FC, xq sentinel overwritten & RT == FC.
            const idx0 = 0 * m + r;
            try std.testing.expect(std.math.isPositiveInf(u_xs[idx0]));
            try std.testing.expect(std.math.isPositiveInf(f_xs[idx0]));
            const q0 = r * ROW_DIM;
            try std.testing.expectEqualSlices(i8, u_xq[q0 .. q0 + 256], f_xq[q0 .. q0 + 256]);
            for (u_xq[q0 .. q0 + 256]) |qv| {
                try std.testing.expect(qv != harness.SENTINEL_I8_V2);
            }
            // Blocks 1..n_blk-1: finite everywhere, RT == FC at 0 ULP.
            for (1..n_blk) |blk| {
                const idx = blk * m + r;
                try std.testing.expect(std.math.isFinite(u_xs[idx]));
                try std.testing.expectEqual(@as(u32, @bitCast(u_xs[idx])), @as(u32, @bitCast(f_xs[idx])));
            }
        }
    }
    std.debug.print("[GDN-UNIFIED] PASS norm_gate_unified_quant NaN/Inf rule (keeps NaN on poisoned blocks, 0-ULP on finite blocks)\n", .{});
}

// ============================================================================
// 8. f32 State Refusal (oQ4e keeps 1-dispatch GdnOq4eDecodeStepCore):
//    GdnStepSplit4Core refuses `.float32` state before any GPU launch across
//    `stepDecBundle`, `encodeStepSplit4Decode`, `encodeStepSplit4DecodeFc`,
//    and `encodeStepSplit4Decode2Disp`, leaving all guarded outputs untouched.
// ============================================================================

test "gpu-gdn-unified-parity: step_split4_decode refuses f32 state before any GPU launch" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    // 8A. Bundle table refuses `.float32` for every TL in 1..8.
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        try std.testing.expectError(error.InvalidDType, gdn.gdn_unified.stepDecBundle(.float32, tl));
    }

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const state_f32_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
    const state_bf16_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(conv_st.hostSlice(u16).?, 5001, 0.4);
    fillF32Rand(state_f32_in.hostSlice(f32).?, 5002, 0.25);
    fillBf16Rand(state_bf16_in.hostSlice(u16).?, 5003, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 5004, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 5005, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 5006, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 5007, 0.8);

    // 8B. All decode dispatch entrypoints refuse `.float32` state (out-of-place, in-place, and mixed)
    //     for TL=1 and TL=8 before encoding any GPU work, leaving every output cell at its V2 sentinel.
    for ([_]usize{ 1, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkv_sa = try arena.allocTensor(&.{ tl_i, @intCast(C_DIM) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkv_sa.hostSlice(u16).?, 5100 + tl, 0.5);
        fillBf16Rand(z_sa.hostSlice(u16).?, 5110 + tl, 1.2);
        fillBf16Rand(a_in.hostSlice(u16).?, 5120 + tl, 2.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 5130 + tl, 1.5);

        const y_out = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);
        const co_out = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_f32 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32, true);
        const so_bf16 = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);
        const out_bf16 = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);
        const out_rot = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);

        const step_f32: gdn.StepSplit4DecodeSpec = .{
            .qkv = qkv_sa,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_st,
            .state_in = state_f32_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .y_out = y_out.view,
            .conv_out = co_out.view,
            .state_out = so_f32.view,
        };
        var step_f32_inplace = step_f32;
        step_f32_inplace.state_in = so_f32.view;
        var step_mixed_in = step_f32;
        step_mixed_in.state_out = so_bf16.view;
        var step_mixed_out = step_f32;
        step_mixed_out.state_in = state_bf16_in;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc, step_f32));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc, step_f32_inplace));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc, step_mixed_in));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc, step_mixed_out));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4DecodeFc(ctx.dev, &ctx.pipelines, &enc, step_f32));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = step_f32,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .out = out_bf16.view,
            .epilogue = .bf16,
            .z_off = 0,
            .eps = 1e-6,
        }));
        try std.testing.expectError(error.InvalidDType, gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = step_f32,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .out = out_rot.view,
            .epilogue = .fwht256_rot,
            .z_off = 0,
            .eps = 1e-6,
        }));
        enc.end();
        _ = try cb.commitAndWait();

        // Confirm zero GPU writes occurred (every logical cell + guard tail stayed at V2 sentinel).
        for (y_out.raw.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);
        for (co_out.raw.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);
        for (so_f32.raw.hostSlice(u32).?) |v| try std.testing.expectEqual(harness.SENTINEL_F32_BITS_V2, v);
        for (so_bf16.raw.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);
        for (out_bf16.raw.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);
        for (out_rot.raw.hostSlice(u16).?) |v| try std.testing.expectEqual(harness.SENTINEL_BF16_V2, v);
    }
    std.debug.print("[GDN-UNIFIED] PASS step_split4_decode f32 state refusal (refused before launch across TL=1..8)\n", .{});
}

// ============================================================================
// 9. Canceling-Sum 0-ULP Stress Round (exposes any reduction/butterfly order diff!)
//    Pairs large opposite-sign magnitudes with small perturbations so inner sums
//    cancel down to rounding noise; verifies NormGate (BF16, Rot, Quant RPS1/RPS4)
//    and StepSplit4 (Decode TL=1/8, VerifyLinear TL=4) against legacy references.
// ============================================================================

fn fillBf16Canceling(dst: []u16, seed: u64, big_mag: f32, eps_mag: f32) void {
    var st: u64 = seed | 1;
    for (dst, 0..) |*v, i| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        const r01: f32 = @as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0;
        const s: f32 = if ((i & 1) == 0) big_mag else -big_mag;
        const jitter: f32 = (r01 * 2.0 - 1.0) * eps_mag;
        v.* = f32ToBf16Bits(s + jitter);
    }
}

test "gpu-gdn-unified-parity: canceling-sum 0-ULP order proof across NormGate and StepSplit4" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    fillBf16Canceling(norm_w.hostSlice(u16).?, 9001, 4.0, 0.05);

    // 9A. NormGate (BF16 strided, Rot, Quant RPS1 M=17, Quant RPS4 M=64) with canceling inputs.
    for ([_]usize{ 1, 8, 17, 64 }) |m| {
        const m_i: i32 = @intCast(m);
        const y_in = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const qkvz = try arena.allocTensor(&.{ m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) }, .bfloat16);
        const z_sl = try arena.allocTensor(&.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        fillBf16Canceling(y_in.hostSlice(u16).?, 9100 + m, 16.0, 0.02);
        fillBf16Canceling(qkvz.hostSlice(u16).?, 9200 + m, 2.0, 0.05);
        for (0..m) |r| {
            const src_off = r * gdn.graphs.SUPPORTED_Z_STRIDE + gdn.graphs.SUPPORTED_Z_OFF;
            @memcpy(z_sl.hostSlice(u16).?[r * ROW_DIM .. (r + 1) * ROW_DIM], qkvz.hostSlice(u16).?[src_off .. src_off + ROW_DIM]);
        }

        if (m <= 8) {
            const uni_bf = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(HV), @intCast(DV) }, .bfloat16, true);
            const uni_rot = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .bfloat16, true);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateUnifiedBf16Fc(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = y_in,
                .z_buf = qkvz,
                .norm_w = norm_w,
                .y_out = uni_bf.view,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            });
            _ = try gdn.encodeNormGateUnifiedRotFc(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = y_in,
                .z_buf = qkvz,
                .norm_w = norm_w,
                .x_rot_out = uni_rot.view,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try harness.assertGuardTailUntouched(uni_bf);
            try harness.assertGuardTailUntouched(uni_rot);
            try n4.expectTensorKeyFmt("gdn_cancel_ng_bf16_m{d}", .{m}, uni_bf.view);
            try n4.expectTensorKeyFmt("gdn_cancel_ng_rot_m{d}", .{m}, uni_rot.view);
        } else {
            const y_4d = try y_in.reshape(&.{ 1, m_i, @intCast(HV), @intCast(DV) });
            const qkvz_3d = try qkvz.reshape(&.{ 1, m_i, @intCast(gdn.graphs.SUPPORTED_Z_STRIDE) });
            const uni_xq = try harness.allocGuardedTensor(&arena, &.{ m_i, @intCast(ROW_DIM) }, .int8, true);
            const uni_xs = try harness.allocGuardedTensor(&arena, &.{ @intCast(HV / 2), m_i }, .float32, true);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateUnifiedQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
                .y_in = y_4d,
                .z_buf = qkvz_3d,
                .norm_w = norm_w,
                .xq_out = uni_xq.view,
                .xs_out = uni_xs.view,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
                .floor_s = 1e-20,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try harness.assertGuardTailUntouched(uni_xq);
            try harness.assertGuardTailUntouched(uni_xs);
            try n4.expectTensorKeyFmt("gdn_cancel_ng_xq_m{d}", .{m}, uni_xq.view);
            try n4.expectTensorKeyFmt("gdn_cancel_ng_xs_m{d}", .{m}, uni_xs.view);
        }
    }

    // 9B. StepSplit4 Decode (TL=1, 8) and VerifyLinear (TL=4) with canceling qkv/state/x_in/w_ab!
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const st_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    fillBf16Canceling(conv_w.hostSlice(u16).?, 9301, 2.0, 0.02);
    fillBf16Rand(a_log.hostSlice(u16).?, 9302, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 9303, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Canceling(conv_st.hostSlice(u16).?, 9304, 4.0, 0.02);
    fillBf16Canceling(st_in.hostSlice(u16).?, 9305, 4.0, 0.02);
    fillBf16Canceling(w_ab.hostSlice(u16).?, 9306, 1.0, 0.02);

    for ([_]usize{ 1, 8 }) |tl| {
        const tl_i: i32 = @intCast(tl);
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Canceling(qkvz.hostSlice(u16).?, 9400 + tl, 8.0, 0.02);
        fillBf16Rand(a_in.hostSlice(u16).?, 9410 + tl, 2.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 9420 + tl, 2.0);

        const uni_y = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const uni_xr = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const uni_co = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const uni_so = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .a_in = a_in,
                .b_in = b_in,
                .conv_state = conv_st,
                .state_in = st_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = uni_y,
                .conv_out = uni_co.view,
                .state_out = uni_so.view,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = uni_xr.view,
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(uni_xr);
        try harness.assertGuardTailUntouched(uni_co);
        try harness.assertGuardTailUntouched(uni_so);
        {
            var s: n4.Stream = .{};
            s.updateTensor(uni_xr.view);
            s.updateTensor(uni_co.view);
            s.updateTensor(uni_so.view);
            try n4.expectHexKeyFmt("gdn_cancel_dec_tl{d}", .{tl}, s.finalHex());
        }
    }

    {
        const tl_i: i32 = 4;
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(K_DIM) }, .bfloat16);
        fillBf16Canceling(qkvz.hostSlice(u16).?, 9501, 8.0, 0.02);
        fillBf16Canceling(x_in.hostSlice(u16).?, 9502, 2.0, 0.02);

        const uni_y = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const uni_xr = try harness.allocGuardedTensor(&arena, &.{ tl_i, @intCast(ROW_DIM) }, .bfloat16, true);
        const uni_pk = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HK), @intCast(DK) }, .float32, true);
        const uni_pv = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), @intCast(DV) }, .float32, true);
        const uni_pg = try harness.allocGuardedTensor(&arena, &.{ 1, tl_i, @intCast(HV), 2 }, .float32, true);
        const uni_ci = try harness.allocGuardedTensor(&arena, &.{ 1, 3 + tl_i, @intCast(C_DIM) }, .bfloat16, true);
        const uni_co = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const uni_so = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4VerifyLinear2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = conv_st,
                .state_in = st_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = uni_y,
                .pk = uni_pk.view,
                .pv = uni_pv.view,
                .pg = uni_pg.view,
                .conv_in = uni_ci.view,
                .conv_out = uni_co.view,
                .state_out = uni_so.view,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = uni_xr.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try harness.assertGuardTailUntouched(uni_xr);
        try harness.assertGuardTailUntouched(uni_pk);
        try harness.assertGuardTailUntouched(uni_pv);
        try harness.assertGuardTailUntouched(uni_pg);
        try harness.assertGuardTailUntouched(uni_ci);
        try harness.assertGuardTailUntouched(uni_co);
        try harness.assertGuardTailUntouched(uni_so);
        {
            var s: n4.Stream = .{};
            s.updateTensor(uni_xr.view);
            s.updateTensor(uni_pk.view);
            s.updateTensor(uni_pv.view);
            s.updateTensor(uni_pg.view);
            s.updateTensor(uni_ci.view);
            s.updateTensor(uni_co.view);
            s.updateTensor(uni_so.view);
            try n4.expectHexKey("gdn_cancel_ver_lin_tl4", s.finalHex());
        }
    }
    std.debug.print("[GDN-UNIFIED] PASS canceling-sum 0-ULP order proof (NormGate BF16/Rot/Quant + StepSplit4 Decode/VerifyLinear)\n", .{});
}

// ============================================================================
// 10. GdnDecode1DispCore (TL == 1, 16 TGs, 1-dispatch) 0-ULP Parity vs Served
//     GdnStepSplit4Core(TL=1) + GdnNormGateUnifiedCore(.fwht256_rot):
//     - Served joined qkvz + separate a/b (RT & FC + prewarm rt_jit == 0)
//     - Standalone qkv/z + joined ab + in-place state_out == state_in
//     - Canceling sums + edge/non-finite inputs (NaN, +/-Inf in state_in, conv_state, z; apd extremes; -0.0)
//     - Rule-1 row invariance: 8x M=1 1-disp == TL=8 2-disp
//     - Live GPU shader mutants (recurrence delta + Stage-4 FWHT scale)
// ============================================================================

test "gpu-gdn-unified-parity: decode_1disp_tl1 0-ULP vs step_split4_2disp (served, layouts, in-place, NaN/Inf, row-invariance, mutants)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);

    fillBf16Rand(conv_st.hostSlice(u16).?, 10101, 0.4);
    fillBf16Rand(state_in.hostSlice(u16).?, 10102, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 10103, 0.3);
    fillBf16Rand(a_log.hostSlice(u16).?, 10104, 0.5);
    fillBf16Rand(dt_bias.hostSlice(u16).?, 10105, 0.5);
    q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / 128.0);
    k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0 / @sqrt(@as(f32, 128.0)));
    fillBf16Rand(norm_w.hostSlice(u16).?, 10106, 0.8);

    // 10A. Exact served qwen4 form: joined qkvz (12288, z_off=8192) + separate a/b (32, 0, 0),
    //      prewarmDecode1DispTl1Fc -> rt_jit == 0, RT & FC & in-place state_out == state_in.
    {
        const qkvz = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        fillBf16Canceling(qkvz.hostSlice(u16).?, 10201, 8.0, 0.02);
        fillBf16Rand(a_in.hostSlice(u16).?, 10202, 3.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 10203, 2.0);
        a_in.hostSlice(u16).?[0] = f32ToBf16Bits(24.0);
        a_in.hostSlice(u16).?[1] = f32ToBf16Bits(-35.0);
        a_in.hostSlice(u16).?[2] = 0x8000; // -0.0
        b_in.hostSlice(u16).?[2] = 0x8000; // -0.0

        const y_ref = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const xr_rt = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_rt = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_rt = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        const xr_fc = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_fc = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_fc = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);
        @memcpy(so_fc.view.hostSlice(u16).?, state_in.hostSlice(u16).?);

        _ = try gdn.prewarmDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, .{
            .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .ab_stride = @intCast(HV),
            .a_off = 0,
            .b_off = 0,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .z_stride = gdn.graphs.SUPPORTED_Z_STRIDE,
            .eps_bits = @bitCast(@as(f32, 1e-6)),
        });
        const rt_before = ctx.dev.runtimeCompileCount();

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const res_fc = try gdn.encodeDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = conv_st,
            .state_in = so_fc.view, // in-place state_out == state_in
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .x_rot = xr_fc.view,
            .conv_out = co_fc.view,
            .state_out = so_fc.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 1, 16, 1 }, res_fc.grid);
        try std.testing.expectEqual([3]u32{ 32, 32, 1 }, res_fc.tg);
        try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());

        _ = try gdn.encodeDecode1DispTl1(ctx.dev, &ctx.pipelines, &enc, .{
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
            .x_rot = xr_rt.view,
            .conv_out = co_rt.view,
            .state_out = so_rt.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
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
                .y_out = y_ref,
                .conv_out = co_ref.view,
                .state_out = so_ref.view,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = xr_ref.view,
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs_rt = [_]harness.OutputPair{
            .{ .name = "d1d_served_rt.x_rot", .v1 = xr_ref, .v2 = xr_rt },
            .{ .name = "d1d_served_rt.conv_out", .v1 = co_ref, .v2 = co_rt },
            .{ .name = "d1d_served_rt.state_out", .v1 = so_ref, .v2 = so_rt },
        };
        try harness.verifyAllOutputsExact(&pairs_rt, "decode_1disp_tl1_served_rt");
        const pairs_fc = [_]harness.OutputPair{
            .{ .name = "d1d_served_fc_inplace.x_rot", .v1 = xr_ref, .v2 = xr_fc },
            .{ .name = "d1d_served_fc_inplace.conv_out", .v1 = co_ref, .v2 = co_fc },
            .{ .name = "d1d_served_fc_inplace.state_out", .v1 = so_ref, .v2 = so_fc },
        };
        try harness.verifyAllOutputsExact(&pairs_fc, "decode_1disp_tl1_served_fc_inplace");
    }

    // 10B. Standalone qkv (8192) + standalone z (4096) + joined ab (64, 0, 32).
    {
        const qkv_sa = try arena.allocTensor(&.{ 1, 1, @intCast(C_DIM) }, .bfloat16);
        const z_sa = try arena.allocTensor(&.{ 1, 1, @intCast(ROW_DIM) }, .bfloat16);
        const ab_j = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        fillBf16Rand(qkv_sa.hostSlice(u16).?, 10301, 0.5);
        fillBf16Rand(z_sa.hostSlice(u16).?, 10302, 1.3);
        fillBf16Rand(ab_j.hostSlice(u16).?, 10303, 2.0);

        const y_ref = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const xr_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkv_sa,
                .a_in = ab_j,
                .b_in = ab_j,
                .conv_state = conv_st,
                .state_in = state_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_ref,
                .conv_out = co_ref.view,
                .state_out = so_ref.view,
                .a_off = gdn.graphs.SUPPORTED_A_OFF,
                .b_off = gdn.graphs.SUPPORTED_B_OFF,
            },
            .z_buf = z_sa,
            .norm_w = norm_w,
            .out = xr_ref.view,
            .epilogue = .fwht256_rot,
            .z_off = 0,
            .eps = 1e-6,
        });
        _ = try gdn.encodeDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv_sa,
            .a_in = ab_j,
            .b_in = ab_j,
            .conv_state = conv_st,
            .state_in = state_in,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = z_sa,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .conv_out = co_new.view,
            .state_out = so_new.view,
            .a_off = gdn.graphs.SUPPORTED_A_OFF,
            .b_off = gdn.graphs.SUPPORTED_B_OFF,
            .z_off = 0,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const pairs = [_]harness.OutputPair{
            .{ .name = "d1d_standalone.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "d1d_standalone.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "d1d_standalone.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&pairs, "decode_1disp_tl1_standalone_joined_ab");
    }

    // 10C. Non-finite inputs (NaN, +Inf, -Inf in state_in, conv_state, and z) vs today's served split4 + NormGate.
    {
        const qkvz_nf = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const cs_nf = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const st_nf = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const a_nf = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b_nf = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz_nf.hostSlice(u16).?, 10401, 0.5);
        @memcpy(cs_nf.hostSlice(u16).?, conv_st.hostSlice(u16).?);
        @memcpy(st_nf.hostSlice(u16).?, state_in.hostSlice(u16).?);
        fillBf16Rand(a_nf.hostSlice(u16).?, 10402, 2.0);
        fillBf16Rand(b_nf.hostSlice(u16).?, 10403, 2.0);

        // Inject NaN / +Inf / -Inf into disjoint heads of state_in, conv_state, and z slice of qkvz:
        //   - state_in: head 0 -> qNaN, head 2 -> +Inf, head 4 -> -Inf
        st_nf.hostSlice(u16).?[0 * DV * DK + 7] = 0x7FC0;
        st_nf.hostSlice(u16).?[2 * DV * DK + 13] = 0x7F80;
        st_nf.hostSlice(u16).?[4 * DV * DK + 19] = 0xFF80;
        //   - conv_state: Q head 3 (hk=3 -> hv=6,7) -> qNaN, V head 8 -> +Inf, V head 10 -> -Inf
        cs_nf.hostSlice(u16).?[1 * C_DIM + 3 * DK + 5] = 0x7FC0;
        cs_nf.hostSlice(u16).?[2 * C_DIM + (2 * HK + 8) * DV + 9] = 0x7F80;
        cs_nf.hostSlice(u16).?[0 * C_DIM + (2 * HK + 10) * DV + 11] = 0xFF80;
        //   - z slice (offset 8192): head 12 -> qNaN, head 14 -> +Inf, head 16 -> -Inf, head 18 -> -0.0
        qkvz_nf.hostSlice(u16).?[gdn.graphs.SUPPORTED_Z_OFF + 12 * DV + 3] = 0x7FC0;
        qkvz_nf.hostSlice(u16).?[gdn.graphs.SUPPORTED_Z_OFF + 14 * DV + 4] = 0x7F80;
        qkvz_nf.hostSlice(u16).?[gdn.graphs.SUPPORTED_Z_OFF + 16 * DV + 5] = 0xFF80;
        qkvz_nf.hostSlice(u16).?[gdn.graphs.SUPPORTED_Z_OFF + 18 * DV + 6] = 0x8000;

        const y_ref = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);

        const xr_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_new = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_new = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz_nf,
                .a_in = a_nf,
                .b_in = b_nf,
                .conv_state = cs_nf,
                .state_in = st_nf,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_ref,
                .conv_out = co_ref.view,
                .state_out = so_ref.view,
            },
            .z_buf = qkvz_nf,
            .norm_w = norm_w,
            .out = xr_ref.view,
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        _ = try gdn.encodeDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz_nf,
            .a_in = a_nf,
            .b_in = b_nf,
            .conv_state = cs_nf,
            .state_in = st_nf,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .z_buf = qkvz_nf,
            .norm_w = norm_w,
            .x_rot = xr_new.view,
            .conv_out = co_new.view,
            .state_out = so_new.view,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Confirm non-finite values actually propagated in x_rot (test is non-vacuous) and match bit-for-bit.
        var nan_count: usize = 0;
        for (xr_ref.view.hostSlice(u16).?) |bits| {
            if ((bits & 0x7FFF) > 0x7F80) nan_count += 1;
        }
        try std.testing.expect(nan_count >= 256);

        const pairs = [_]harness.OutputPair{
            .{ .name = "d1d_nonfinite.x_rot", .v1 = xr_ref, .v2 = xr_new },
            .{ .name = "d1d_nonfinite.conv_out", .v1 = co_ref, .v2 = co_new },
            .{ .name = "d1d_nonfinite.state_out", .v1 = so_ref, .v2 = so_new },
        };
        try harness.verifyAllOutputsExact(&pairs, "decode_1disp_tl1_nonfinite");
    }

    // 10D. Rule-1 row invariance: 8 sequential M=1 encodeDecode1DispTl1Fc == TL=8 encodeStepSplit4Decode2Disp.
    {
        const tl: usize = 8;
        const tl_i: i32 = 8;
        const qkvz = try arena.allocTensor(&.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, tl_i, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 10501, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 10502, 3.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 10503, 2.0);

        const y_m = try arena.allocTensor(&.{ tl_i, @intCast(HV), @intCast(DV) }, .bfloat16);
        const xr_m = try arena.allocTensor(&.{ tl_i, @intCast(ROW_DIM) }, .bfloat16);
        const co_m = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const so_m = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        @memcpy(so_m.hostSlice(u16).?, state_in.hostSlice(u16).?);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeStepSplit4Decode2Disp(ctx.dev, &ctx.pipelines, &enc, .{
            .step = .{
                .qkv = qkvz,
                .a_in = a_in,
                .b_in = b_in,
                .conv_state = conv_st,
                .state_in = so_m,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .y_out = y_m,
                .conv_out = co_m,
                .state_out = so_m,
            },
            .z_buf = qkvz,
            .norm_w = norm_w,
            .out = xr_m,
            .epilogue = .fwht256_rot,
            .z_off = gdn.graphs.SUPPORTED_Z_OFF,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const cs_a = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const cs_b = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const st_seq = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const q1 = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b1 = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const xr1 = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .bfloat16);
        @memcpy(cs_a.hostSlice(u16).?, conv_st.hostSlice(u16).?);
        @memcpy(st_seq.hostSlice(u16).?, state_in.hostSlice(u16).?);

        var cur_cs = cs_a;
        var nxt_cs = cs_b;
        for (0..tl) |t| {
            const q_row = t * gdn.graphs.SUPPORTED_QKV_STRIDE;
            @memcpy(q1.hostSlice(u16).?, qkvz.hostSlice(u16).?[q_row .. q_row + gdn.graphs.SUPPORTED_QKV_STRIDE]);
            @memcpy(a1.hostSlice(u16).?, a_in.hostSlice(u16).?[t * HV .. (t + 1) * HV]);
            @memcpy(b1.hostSlice(u16).?, b_in.hostSlice(u16).?[t * HV .. (t + 1) * HV]);

            var cb1 = try ctx.beginCommandBuffer(false);
            var enc1 = try cb1.beginCompute();
            _ = try gdn.encodeDecode1DispTl1Fc(ctx.dev, &ctx.pipelines, &enc1, .{
                .qkv = q1,
                .a_in = a1,
                .b_in = b1,
                .conv_state = cur_cs,
                .state_in = st_seq,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .z_buf = q1,
                .norm_w = norm_w,
                .x_rot = xr1,
                .conv_out = nxt_cs,
                .state_out = st_seq,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            });
            enc1.end();
            _ = try cb1.commitAndWait();

            const exp_row = xr_m.hostSlice(u16).?[t * ROW_DIM .. (t + 1) * ROW_DIM];
            try std.testing.expectEqualSlices(u16, exp_row, xr1.hostSlice(u16).?);
            const tmp = cur_cs;
            cur_cs = nxt_cs;
            nxt_cs = tmp;
        }
        try std.testing.expectEqualSlices(u16, co_m.hostSlice(u16).?, cur_cs.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, so_m.hostSlice(u16).?, st_seq.hostSlice(u16).?);
    }
    std.debug.print("[GDN-UNIFIED] PASS decode_1disp_tl1 0-ULP comparisons (10A served/FC/in-place, 10B standalone/joined-ab, 10C NaN/Inf, 10D 8x M=1 vs TL=8 row-invariance)\n", .{});

    // 10E. Live GPU shader mutants on gdn_decode_1disp_tl1_fwht256_rot_bf16.
    {
        const qkvz = try arena.allocTensor(&.{ 1, 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, 1, @intCast(HV) }, .bfloat16);
        fillBf16Rand(qkvz.hostSlice(u16).?, 10601, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 10602, 2.0);
        fillBf16Rand(b_in.hostSlice(u16).?, 10603, 2.0);

        const xr_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, false);
        const co_ref = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, false);
        const so_ref = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, false);
        const xr_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(ROW_DIM) }, .bfloat16, true);
        const co_mut = try harness.allocGuardedTensor(&arena, &.{ 1, 3, @intCast(C_DIM) }, .bfloat16, true);
        const so_mut = try harness.allocGuardedTensor(&arena, &.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16, true);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispTl1(ctx.dev, &ctx.pipelines, &enc, .{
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
        enc.end();
        _ = try cb.commitAndWait();

        const MutCtx = struct { spec: gdn.Decode1DispTl1Spec };
        const mctx: MutCtx = .{
            .spec = .{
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
                .x_rot = xr_mut.view,
                .conv_out = co_mut.view,
                .state_out = so_mut.view,
                .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                .eps = 1e-6,
            },
        };
        const Dispatch = struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) anyerror!void {
                var cb_m = try c.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                _ = try gdn.encodeDecode1DispTl1WithPso(&enc_m, pso, false, u.spec);
                enc_m.end();
                _ = try cb_m.commitAndWait();
            }
        };
        const outs = [_]harness.OutputPair{
            .{ .name = "d1d_mut.x_rot", .v1 = xr_ref, .v2 = xr_mut },
            .{ .name = "d1d_mut.conv_out", .v1 = co_ref, .v2 = co_mut },
            .{ .name = "d1d_mut.state_out", .v1 = so_ref, .v2 = so_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "d1d_recurrence_delta_half",
                    .site_class = .rounding,
                    .needle = "const float delta = (vt_r - kv_mem) * beta;",
                    .replacement = "const float delta = (vt_r - kv_mem) * beta * 0.5f;",
                },
                .killed_outputs = &.{
                    .{ .output_idx = 0, .min_kills = 1 },
                    .{ .output_idx = 2, .min_kills = 1 },
                },
                .unchanged_outputs = &.{1},
            },
            .{
                .patch = .{
                    .name = "d1d_fwht_scale_corrupt",
                    .site_class = .sign_or_scale,
                    .needle = "::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));\n            Store::storeXRot8(b, b_idx, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);",
                    .replacement = "::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3E000000u));\n            Store::storeXRot8(b, b_idx, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
                .unchanged_outputs = &.{ 1, 2 },
            },
        };
        const bundle = gdn.decode1DispTl1Bundle();
        try harness.runGpuMutantSuite(
            MutCtx,
            allocator,
            &ctx,
            "decode_1disp_tl1_fwht256_rot",
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &outs,
            &cases,
            mctx,
            Dispatch.run,
        );
    }
    std.debug.print("[GDN-UNIFIED] PASS GdnDecode1DispCore TL=1 (served, standalone, in-place, NaN/Inf, row-invariance, 2/2 mutants)\n", .{});
}
