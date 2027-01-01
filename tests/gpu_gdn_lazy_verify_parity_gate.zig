// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Multi-Round Lazy-Commit Chain, NaN-Isolation, Mutant & PairedGate for GDN PR 2:
//!   1. `encodeLazyVerifyPoolRot{,Fc}` & `encodeLazyVerifyPoolQuant{,Fc}` (`GdnDecode1DispCore::run_lazy_verify`):
//!      - `TL4` (`rows in {1,2,3,4}`, `prev_acc in {-1,0,1,2,4,9}`, linear & branching `prev_path`,
//!        `B=6` in `P=10` with `0xA5` canary holes, joined `qkvz` & standalone `z_buf`, in-place & out-of-place).
//!      - `TL8` (`rows in {1,4,5,7,8}`, `prev_tl_cap=8`, `prev_acc in {0,3,6,8}` covering both SMEM `pt<4`
//!        and device-fallback `pt>=4`, `B=5` in `P=8` with canary holes).
//!      - `B=256` full-scale in-place spot-check (`P=256`, reversed places).
//!      - Exact 0-ULP bit-equality of `state_out`, `cur_pk/pv/pg/conv_in`, `x_rot`, `xq`, `xs` vs `N` solo runs
//!        on `encodeDecodeReplay` + `encodeStepSplit4VerifyLinear` + `encodeNormGateUnified{Rot,Quant}`.
//!   2. Multi-round lazy-commit chain (Round 0 -> Round 1 -> Round 2 -> PR 1 `encodeDecodeReplayPool` final commit,
//!      reordering/shrinking batches across rounds, alternating `Rot`/`QuantI8` and ping-pong prework buffers):
//!      0-ULP bit-equal to `N` independent solo chains at every round and final state/conv.
//!   3. Neighbor invariance & NaN isolation across `TL4`/`TL8` and `Rot`/`QuantI8`.
//!   4. Live GPU kernel-source mutants (skip lazy commit, corrupt `prev_conv_row`, swallow QuantI8 NaN).
//!   5. `gpu-gdn-lazy-verify-paired:`: M5 Ultra Box `PairedGate` vs verbatim v1 `EPI_MODE == 11` (`EPI11_V2=1`,
//!      `ROW_MAP=1`, `OUT_I8=1`, `TL=4`) at `B = 1, 16, 64, 256` and vs `B` solo launches at `B = 16, 64`.

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const gdn = @import("turbonax_gdn");
const req_table = gdn.request_table;
const sign_lut = @import("sign_lut");
const harness = @import("gpu_gate_harness.zig");
const mb = @import("microbench_core");
const v1_epilogue_src = @embedFile("ref/v1/qwen4/epilogue.metal");

const HK: usize = gdn.graphs.SUPPORTED_HK; // 16
const HV: usize = gdn.graphs.SUPPORTED_HV; // 32
const DK: usize = gdn.graphs.SUPPORTED_DK; // 128
const DV: usize = gdn.graphs.SUPPORTED_DV; // 128
const C_DIM: usize = gdn.graphs.SUPPORTED_CONV_DIM; // 8192
const K_DIM: usize = gdn.lazy_verify_dispatch.SUPPORTED_K_DIM; // 2048
const ROW_DIM: usize = HV * DV; // 4096
const FWHT_BLKS: usize = ROW_DIM / 256; // 16
const STATE_ELEMS: usize = HV * DV * DK; // 524,288
const CONV_ELEMS: usize = 3 * C_DIM; // 24,576
const QKVZ_STRIDE: usize = gdn.graphs.SUPPORTED_QKV_STRIDE; // 12288

fn isMetal(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal;
}

fn fillBf16Rand(dst: []u16, seed: u64, scale: f32) void {
    var s: u64 = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: u32 = @truncate(s >> 40);
        const f: f32 = (@as(f32, @floatFromInt(u)) / 16777216.0 - 0.5) * 2.0 * scale;
        x.* = harness.f32ToBf16Bits(f);
    }
}

fn fillBf16Range(dst: []u16, seed: u64, lo: f32, hi: f32) void {
    var s: u64 = seed +% 0xD1B54A32D192ED03;
    const span = hi - lo;
    for (dst) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: u32 = @truncate(s >> 40);
        x.* = harness.f32ToBf16Bits(lo + (@as(f32, @floatFromInt(u)) / 16777216.0) * span);
    }
}

fn fillF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var s: u64 = seed +% 0xBF58476D1CE4E5B9;
    const span = hi - lo;
    for (dst) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: u32 = @truncate(s >> 40);
        x.* = lo + (@as(f32, @floatFromInt(u)) / 16777216.0) * span;
    }
}

fn expectSliceBitsEq(comptime T: type, a: []const T, b: []const T, label: []const u8) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |va, vb, i| {
        if (!std.mem.eql(u8, std.mem.asBytes(&va), std.mem.asBytes(&vb))) {
            std.debug.print("[gpu-gdn-lazy-verify] FAIL {s}: mismatch at idx={d}\n", .{ label, i });
            return error.ParityMismatch;
        }
    }
}

fn expectAllU16Eq(slice: []const u16, expected: u16, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != expected) {
            std.debug.print("[gpu-gdn-lazy-verify] FAIL {s}: canary clobbered at idx={d} (got 0x{x:0>4}, want 0x{x:0>4})\n", .{
                label, i, v, expected,
            });
            return error.CanaryClobbered;
        }
    }
}

fn expectAllI8Eq(slice: []const i8, expected: i8, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != expected) {
            std.debug.print("[gpu-gdn-lazy-verify] FAIL {s}: canary clobbered at idx={d}\n", .{ label, i });
            return error.CanaryClobbered;
        }
    }
}

fn expectAllF32BitsEq(slice: []const f32, expected: f32, label: []const u8) !void {
    const eb: u32 = @bitCast(expected);
    for (slice, 0..) |v, i| {
        const vb: u32 = @bitCast(v);
        if (vb != eb) {
            std.debug.print("[gpu-gdn-lazy-verify] FAIL {s}: canary clobbered at idx={d}\n", .{ label, i });
            return error.CanaryClobbered;
        }
    }
}

fn computeSoloConvRows(acc: usize, path: []const i32) [3]i32 {
    var out: [3]i32 = undefined;
    for (0..3) |r| {
        const s = r + acc;
        out[r] = if (s < 3) @intCast(s) else 3 + path[s - 3];
    }
    return out;
}

const SoloVerifyResult = struct {
    committed_state: qs.Tensor, // [1, HV, DV, DK] bf16
    committed_conv: qs.Tensor, // [1, 3, C_DIM] bf16
    pk_f32: []f32, // raw unmodified F32 output of `GdnStepSplit4Core`
    pv_f32: []f32, // raw unmodified F32 output of `GdnStepSplit4Core`
    pk_bf16: []u16, // [rows * HK * DK]
    pv_bf16: []u16, // [rows * HV * DV]
    pg: []f32, // [rows * HV * 2]
    conv_in: []u16, // [(3 + rows) * C_DIM]
    x_rot: []u16, // [rows * ROW_DIM]
    xq: []i8, // [rows * ROW_DIM]
    xs: []f32, // [16 * rows]

    fn deinit(self: *@This(), gpa: std.mem.Allocator) void {
        gpa.free(self.pk_f32);
        gpa.free(self.pv_f32);
        gpa.free(self.pk_bf16);
        gpa.free(self.pv_bf16);
        gpa.free(self.pg);
        gpa.free(self.conv_in);
        gpa.free(self.x_rot);
        gpa.free(self.xq);
        gpa.free(self.xs);
    }
};

/// Runs the exact solo reference pipeline on `main`'s served cores for one request:
///   1. `encodeDecodeReplay` (if `prev_acc > 0`, else copies `state_in` & `prev_conv_in[0..3]`)
///      Accepts either BF16 `prev_pk`/`prev_pv` or raw F32 `prev_pk_f32`/`prev_pv_f32` (to prove
///      zero loss from BF16 `pk`/`pv` storage against `main`'s raw F32 `GdnStepSplit4Core` output).
///   2. `encodeStepSplit4VerifyLinear(TL = max(rows, 2))` (for `rows == 1`, row 0 of `TL = 2` is 0-ULP identical)
///   3. `encodeNormGateUnifiedRot` AND `encodeNormGateUnifiedQuant`
fn runSoloVerifyReferenceEx(
    gpa: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    state_in_slice: []const u16,
    prev_pk_bf16: ?[]const u16,
    prev_pv_bf16: ?[]const u16,
    prev_pk_f32: ?[]const f32,
    prev_pv_f32: ?[]const f32,
    prev_pg_slice: []const f32,
    prev_conv_in_slice: []const u16,
    prev_tl_cap: usize,
    prev_acc_raw: i32,
    prev_path_slice: []const i32,
    qkv_rows: []const u16, // [rows * qs_stride]
    qs_stride: usize,
    x_in_rows: []const u16, // [rows * K_DIM]
    z_rows: []const u16, // [rows * z_stride]
    z_off: usize,
    z_stride: usize,
    rows: usize,
    w_ab: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    norm_w: qs.Tensor,
) !SoloVerifyResult {
    const prev_L: usize = if (prev_acc_raw <= 0) 0 else @min(@as(usize, @intCast(prev_acc_raw)), prev_tl_cap);
    const tl_eff: usize = @max(rows, 2);

    const s_state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const s_state_committed = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const s_conv_committed = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    @memcpy(s_state_in.hostSlice(u16).?, state_in_slice);

    if (prev_L > 0) {
        const s_pk = try arena.allocTensor(&.{ @intCast(prev_tl_cap), @intCast(HK), @intCast(DK) }, .float32);
        const s_pv = try arena.allocTensor(&.{ @intCast(prev_tl_cap), @intCast(HV), @intCast(DV) }, .float32);
        const s_pg = try arena.allocTensor(&.{ @intCast(prev_tl_cap), @intCast(HV), 2 }, .float32);
        const s_ci = try arena.allocTensor(&.{ 1, @intCast(3 + prev_tl_cap), @intCast(C_DIM) }, .bfloat16);
        const s_path = try arena.allocTensor(&.{@intCast(prev_tl_cap)}, .int32);
        const s_n_path = try arena.allocTensor(&.{1}, .int32);
        const s_cr = try arena.allocTensor(&.{3}, .int32);
        if (prev_pk_f32) |pkf| {
            @memcpy(s_pk.hostSlice(f32).?, pkf);
        } else {
            for (prev_pk_bf16.?, s_pk.hostSlice(f32).?) |bv, *fv| fv.* = harness.bf16BitsToF32(bv);
        }
        if (prev_pv_f32) |pvf| {
            @memcpy(s_pv.hostSlice(f32).?, pvf);
        } else {
            for (prev_pv_bf16.?, s_pv.hostSlice(f32).?) |bv, *fv| fv.* = harness.bf16BitsToF32(bv);
        }
        @memcpy(s_pg.hostSlice(f32).?, prev_pg_slice);
        @memcpy(s_ci.hostSlice(u16).?, prev_conv_in_slice);
        @memset(s_path.hostSlice(i32).?, 0);
        for (0..prev_L) |pt| {
            const raw = prev_path_slice[pt];
            s_path.hostSlice(i32).?[pt] = if (raw > 0 and @as(usize, @intCast(raw)) < prev_tl_cap) raw else 0;
        }
        s_n_path.hostSlice(i32).?[0] = @intCast(prev_L);
        const crows = computeSoloConvRows(prev_L, s_path.hostSlice(i32).?[0..prev_L]);
        @memcpy(s_cr.hostSlice(i32).?, &crows);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = s_state_in,
            .pk = s_pk,
            .pv = s_pv,
            .pg = s_pg,
            .path = s_path,
            .n_path = s_n_path,
            .conv_in = s_ci,
            .conv_rows = s_cr,
            .state_out = s_state_committed,
            .conv_out = s_conv_committed,
        });
        enc.end();
        _ = try cb.commitAndWait();
    } else {
        @memcpy(s_state_committed.hostSlice(u16).?, state_in_slice);
        @memcpy(s_conv_committed.hostSlice(u16).?, prev_conv_in_slice[0..CONV_ELEMS]);
    }

    // Step 2: `encodeStepSplit4VerifyLinear(TL = tl_eff)`
    const s_qkv = try arena.allocTensor(&.{ 1, @intCast(tl_eff), @intCast(qs_stride) }, .bfloat16);
    const s_xin = try arena.allocTensor(&.{ 1, @intCast(tl_eff), @intCast(K_DIM) }, .bfloat16);
    const s_y = try arena.allocTensor(&.{ @intCast(tl_eff), @intCast(HV), @intCast(DV) }, .bfloat16);
    const s_co_full = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
    const s_so_full = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const s_pk_out = try arena.allocTensor(&.{ 1, @intCast(tl_eff), @intCast(HK), @intCast(DK) }, .float32);
    const s_pv_out = try arena.allocTensor(&.{ 1, @intCast(tl_eff), @intCast(HV), @intCast(DV) }, .float32);
    const s_pg_out = try arena.allocTensor(&.{ 1, @intCast(tl_eff), @intCast(HV), 2 }, .float32);
    const s_ci_out = try arena.allocTensor(&.{ 1, @intCast(3 + tl_eff), @intCast(C_DIM) }, .bfloat16);

    @memset(s_qkv.hostSlice(u16).?, 0);
    @memset(s_xin.hostSlice(u16).?, 0);
    @memcpy(s_qkv.hostSlice(u16).?[0 .. rows * qs_stride], qkv_rows);
    @memcpy(s_xin.hostSlice(u16).?[0 .. rows * K_DIM], x_in_rows);

    const s_z = try arena.allocTensor(&.{ @intCast(rows), @intCast(z_stride) }, .bfloat16);
    @memcpy(s_z.hostSlice(u16).?, z_rows);
    const s_xrot = try arena.allocTensor(&.{ @intCast(rows), @intCast(ROW_DIM) }, .bfloat16);
    const s_xq = try arena.allocTensor(&.{ @intCast(rows), @intCast(ROW_DIM) }, .int8);
    const s_xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(rows) }, .float32);

    var cb2 = try ctx.beginCommandBuffer(false);
    var enc2 = try cb2.beginCompute();
    _ = try gdn.encodeStepSplit4VerifyLinear(ctx.dev, &ctx.pipelines, &enc2, .{
        .qkv = s_qkv,
        .x_in = s_xin,
        .w_ab = w_ab,
        .conv_state = s_conv_committed,
        .state_in = s_state_committed,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .y_out = s_y,
        .conv_out = s_co_full,
        .state_out = s_so_full,
        .pk = s_pk_out,
        .pv = s_pv_out,
        .pg = s_pg_out,
        .conv_in = s_ci_out,
    });
    enc2.memoryBarrierBuffers();
    const y_live = try s_y.sliceDim0(0, rows);
    _ = try gdn.encodeNormGateUnifiedRot(ctx.dev, &ctx.pipelines, &enc2, .{
        .y_in = y_live,
        .z_buf = s_z,
        .norm_w = norm_w,
        .x_rot_out = s_xrot,
        .z_off = @intCast(z_off),
    });
    _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc2, .{
        .y_in = y_live,
        .z_buf = s_z,
        .norm_w = norm_w,
        .xq_out = s_xq,
        .xs_out = s_xs,
        .z_off = @intCast(z_off),
    });
    enc2.end();
    _ = try cb2.commitAndWait();

    const pk_f32 = try gpa.dupe(f32, s_pk_out.hostSlice(f32).?[0 .. rows * HK * DK]);
    errdefer gpa.free(pk_f32);
    const pv_f32 = try gpa.dupe(f32, s_pv_out.hostSlice(f32).?[0 .. rows * HV * DV]);
    errdefer gpa.free(pv_f32);

    // Prove directly that real `GdnStepSplit4Core` F32 pk/pv outputs are already BF16-exact (0-ULP)!
    const pk_bf16 = try gpa.alloc(u16, rows * HK * DK);
    errdefer gpa.free(pk_bf16);
    for (pk_f32, pk_bf16) |fv, *bv| {
        const b = harness.f32ToBf16Bits(fv);
        bv.* = b;
        if (!std.math.isNan(fv)) try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(harness.bf16BitsToF32(b))));
    }

    const pv_bf16 = try gpa.alloc(u16, rows * HV * DV);
    errdefer gpa.free(pv_bf16);
    for (pv_f32, pv_bf16) |fv, *bv| {
        const b = harness.f32ToBf16Bits(fv);
        bv.* = b;
        if (!std.math.isNan(fv)) try std.testing.expectEqual(@as(u32, @bitCast(fv)), @as(u32, @bitCast(harness.bf16BitsToF32(b))));
    }

    const pg = try gpa.dupe(f32, s_pg_out.hostSlice(f32).?[0 .. rows * HV * 2]);
    errdefer gpa.free(pg);
    const conv_in = try gpa.dupe(u16, s_ci_out.hostSlice(u16).?[0 .. (3 + rows) * C_DIM]);
    errdefer gpa.free(conv_in);
    const x_rot = try gpa.dupe(u16, s_xrot.hostSlice(u16).?);
    errdefer gpa.free(x_rot);
    const xq = try gpa.dupe(i8, s_xq.hostSlice(i8).?);
    errdefer gpa.free(xq);
    const xs = try gpa.dupe(f32, s_xs.hostSlice(f32).?);
    return .{
        .committed_state = s_state_committed,
        .committed_conv = s_conv_committed,
        .pk_f32 = pk_f32,
        .pv_f32 = pv_f32,
        .pk_bf16 = pk_bf16,
        .pv_bf16 = pv_bf16,
        .pg = pg,
        .conv_in = conv_in,
        .x_rot = x_rot,
        .xq = xq,
        .xs = xs,
    };
}

fn runSoloVerifyReference(
    gpa: std.mem.Allocator,
    ctx: *qs.Context,
    arena: *qs.Arena,
    state_in_slice: []const u16,
    prev_pk_slice: []const u16,
    prev_pv_slice: []const u16,
    prev_pg_slice: []const f32,
    prev_conv_in_slice: []const u16,
    prev_tl_cap: usize,
    prev_acc_raw: i32,
    prev_path_slice: []const i32,
    qkv_rows: []const u16,
    qs_stride: usize,
    x_in_rows: []const u16,
    z_rows: []const u16,
    z_off: usize,
    z_stride: usize,
    rows: usize,
    w_ab: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    norm_w: qs.Tensor,
) !SoloVerifyResult {
    return runSoloVerifyReferenceEx(
        gpa,
        ctx,
        arena,
        state_in_slice,
        prev_pk_slice,
        prev_pv_slice,
        null,
        null,
        prev_pg_slice,
        prev_conv_in_slice,
        prev_tl_cap,
        prev_acc_raw,
        prev_path_slice,
        qkv_rows,
        qs_stride,
        x_in_rows,
        z_rows,
        z_off,
        z_stride,
        rows,
        w_ab,
        conv_w,
        a_log,
        dt_bias,
        q_scale,
        k_scale,
        norm_w,
    );
}

test "gpu-gdn-lazy-verify-parity: TL4, TL8 & B=256 0-ULP vs N solo runs (holes, mixed rows/acc, branching path, in-place, FC)" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    const CANARY_U16: u16 = 0xA5A5;
    const CANARY_I8: i8 = -91;
    const CANARY_F32: f32 = @bitCast(@as(u32, 0x3F25A5A5));

    // ── 1A. TL4 bucket (`B = 6` in `P = 10`, mixed `rows in {1,2,3,4}`, `prev_acc in {-1,0,1,2,4,9}`,
    //         linear & branching `prev_path`, joined `qkvz`, in-place & out-of-place, FC & unspec) ──
    {
        const places: usize = 10;
        const prev_tl: usize = 4;
        const cur_tl: usize = 4;
        const m_tot: usize = 19; // 15 active rows + 4 unused canary rows at {3, 8, 12, 18}
        const requests = [_]req_table.Request{
            .{ .place = 9, .row0 = 0, .rows = 3, .pos = 100 },
            .{ .place = 1, .row0 = 4, .rows = 4, .pos = 200 },
            .{ .place = 6, .row0 = 9, .rows = 1, .pos = 300 },
            .{ .place = 0, .row0 = 10, .rows = 2, .pos = 400 },
            .{ .place = 4, .row0 = 13, .rows = 4, .pos = 500 },
            .{ .place = 7, .row0 = 17, .rows = 1, .pos = 600 },
        };
        const unused_rows = [_]usize{ 3, 8, 12, 18 };
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(QKVZ_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_oop = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_ip = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const prev_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const prev_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const prev_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HV), 2 }, .float32);
        const prev_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + prev_tl), @intCast(C_DIM) }, .bfloat16);
        const prev_acc = try arena.allocTensor(&.{@intCast(places)}, .int32);
        const prev_path = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl) }, .int32);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(requests.len), @intCast(req_table.WORDS) }, .uint32);

        const cur_pk_rot = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const cur_pv_rot = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const cur_pg_rot = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), 2 }, .float32);
        const cur_ci_rot = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + cur_tl), @intCast(C_DIM) }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);

        const cur_pk_q = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const cur_pv_q = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const cur_pg_q = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), 2 }, .float32);
        const cur_ci_q = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + cur_tl), @intCast(C_DIM) }, .bfloat16);
        const xq = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

        fillBf16Rand(qkvz.hostSlice(u16).?, 101, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 102, 0.4);
        fillBf16Rand(w_ab.hostSlice(u16).?, 103, 0.25);
        fillBf16Rand(state_in.hostSlice(u16).?, 104, 0.3);
        fillBf16Rand(prev_pk.hostSlice(u16).?, 105, 0.4);
        fillBf16Rand(prev_pv.hostSlice(u16).?, 106, 0.4);
        fillF32Range(prev_pg.hostSlice(f32).?, 107, 0.15, 0.9);
        fillBf16Rand(prev_ci.hostSlice(u16).?, 108, 0.5);
        fillBf16Rand(conv_w.hostSlice(u16).?, 109, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 110, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 111, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 112, 0.5, 1.5);
        try req_table.write(rt_t, &requests);

        // Per-place mixed prev_acc & branching/linear prev_path (including <0, 0, >cap, out-of-range node).
        @memset(prev_acc.hostSlice(i32).?, 0);
        @memset(prev_path.hostSlice(i32).?, 0);
        const acc_vals = [_]i32{ 0, 2, -1, 1, 9, 4 };
        for (requests, acc_vals) |r, av| {
            const p: usize = r.place;
            prev_acc.hostSlice(i32).?[p] = av;
            prev_path.hostSlice(i32).?[p * prev_tl + 0] = 0;
            prev_path.hostSlice(i32).?[p * prev_tl + 1] = 2; // branching jump!
            prev_path.hostSlice(i32).?[p * prev_tl + 2] = 3;
            prev_path.hostSlice(i32).?[p * prev_tl + 3] = 1;
        }
        // Plant an out-of-range prev_path node on place 7 (acc=4) to verify safe clamp to 0.
        prev_path.hostSlice(i32).?[7 * prev_tl + 2] = 99;

        @memset(state_oop.hostSlice(u16).?, CANARY_U16);
        @memcpy(state_ip.hostSlice(u16).?, state_in.hostSlice(u16).?);
        @memset(cur_pk_rot.hostSlice(u16).?, CANARY_U16);
        @memset(cur_pv_rot.hostSlice(u16).?, CANARY_U16);
        @memset(cur_ci_rot.hostSlice(u16).?, CANARY_U16);
        @memset(x_rot.hostSlice(u16).?, CANARY_U16);
        @memset(cur_pk_q.hostSlice(u16).?, CANARY_U16);
        @memset(cur_pv_q.hostSlice(u16).?, CANARY_U16);
        @memset(cur_ci_q.hostSlice(u16).?, CANARY_U16);
        @memset(xq.hostSlice(i8).?, CANARY_I8);
        @memset(xs.hostSlice(f32).?, CANARY_F32);

        _ = try gdn.prewarmLazyVerifyPoolRotFc(ctx.dev, &ctx.pipelines, .{ .bucket = .tl4 });
        _ = try gdn.prewarmLazyVerifyPoolQuantFc(ctx.dev, &ctx.pipelines, .{ .bucket = .tl4 });

        // Pre-fill `rt_t` with bogus lines: encoder MUST overwrite `req_table` from validated `requests`.
        @memset(rt_t.hostSlice(u32).?, 0xDEADBEEF);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolRotFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = state_oop,
            .cur_pk = cur_pk_rot,
            .cur_pv = cur_pv_rot,
            .cur_pg = cur_pg_rot,
            .cur_conv_in = cur_ci_rot,
            .x_rot = x_rot,
            .requests = &requests,
            .verify_shape = .linear,
        });
        const expected_rt_1a: []const u32 = @ptrCast(&requests);
        try std.testing.expectEqualSlices(u32, expected_rt_1a, rt_t.hostSlice(u32).?[0..expected_rt_1a.len]);
        @memset(rt_t.hostSlice(u32).?, 0xCAFEBABE);
        _ = try gdn.encodeLazyVerifyPoolQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_ip,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = state_ip,
            .cur_pk = cur_pk_q,
            .cur_pv = cur_pv_q,
            .cur_pg = cur_pg_q,
            .cur_conv_in = cur_ci_q,
            .xq = xq,
            .xs = xs,
            .requests = &requests,
            .verify_shape = .linear,
        });
        try std.testing.expectEqualSlices(u32, expected_rt_1a, rt_t.hostSlice(u32).?[0..expected_rt_1a.len]);
        enc.end();
        _ = try cb.commitAndWait();

        var solo_arena = try ctx.createArena(64 * 1024 * 1024);
        defer solo_arena.deinit();
        var used_places: [places]bool = @splat(false);

        for (requests) |r| {
            const p: usize = r.place;
            const row0: usize = r.row0;
            const rows: usize = r.rows;
            used_places[p] = true;
            try solo_arena.reset();
            var ref = try runSoloVerifyReference(
                gpa,
                &ctx,
                &solo_arena,
                state_in.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
                prev_pk.hostSlice(u16).?[p * prev_tl * HK * DK .. (p + 1) * prev_tl * HK * DK],
                prev_pv.hostSlice(u16).?[p * prev_tl * HV * DV .. (p + 1) * prev_tl * HV * DV],
                prev_pg.hostSlice(f32).?[p * prev_tl * HV * 2 .. (p + 1) * prev_tl * HV * 2],
                prev_ci.hostSlice(u16).?[p * (3 + prev_tl) * C_DIM .. (p + 1) * (3 + prev_tl) * C_DIM],
                prev_tl,
                prev_acc.hostSlice(i32).?[p],
                prev_path.hostSlice(i32).?[p * prev_tl .. (p + 1) * prev_tl],
                qkvz.hostSlice(u16).?[row0 * QKVZ_STRIDE .. (row0 + rows) * QKVZ_STRIDE],
                QKVZ_STRIDE,
                x_in.hostSlice(u16).?[row0 * K_DIM .. (row0 + rows) * K_DIM],
                qkvz.hostSlice(u16).?[row0 * QKVZ_STRIDE .. (row0 + rows) * QKVZ_STRIDE],
                gdn.graphs.SUPPORTED_Z_OFF,
                QKVZ_STRIDE,
                rows,
                w_ab,
                conv_w,
                a_log,
                dt_bias,
                q_scale,
                k_scale,
                norm_w,
            );
            defer ref.deinit(gpa);

            try expectSliceBitsEq(u16, state_oop.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], ref.committed_state.hostSlice(u16).?, "tl4_rot.state_oop");
            try expectSliceBitsEq(u16, state_ip.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], ref.committed_state.hostSlice(u16).?, "tl4_quant.state_ip");
            try expectSliceBitsEq(u16, cur_pk_rot.hostSlice(u16).?[p * cur_tl * HK * DK .. p * cur_tl * HK * DK + rows * HK * DK], ref.pk_bf16, "tl4_rot.cur_pk");
            try expectSliceBitsEq(u16, cur_pv_rot.hostSlice(u16).?[p * cur_tl * HV * DV .. p * cur_tl * HV * DV + rows * HV * DV], ref.pv_bf16, "tl4_rot.cur_pv");
            try expectSliceBitsEq(f32, cur_pg_rot.hostSlice(f32).?[p * cur_tl * HV * 2 .. p * cur_tl * HV * 2 + rows * HV * 2], ref.pg, "tl4_rot.cur_pg");
            try expectSliceBitsEq(u16, cur_ci_rot.hostSlice(u16).?[p * (3 + cur_tl) * C_DIM .. p * (3 + cur_tl) * C_DIM + (3 + rows) * C_DIM], ref.conv_in, "tl4_rot.cur_conv_in");
            try expectSliceBitsEq(u16, x_rot.hostSlice(u16).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.x_rot, "tl4_rot.x_rot");

            try expectSliceBitsEq(u16, cur_pk_q.hostSlice(u16).?[p * cur_tl * HK * DK .. p * cur_tl * HK * DK + rows * HK * DK], ref.pk_bf16, "tl4_quant.cur_pk");
            try expectSliceBitsEq(u16, cur_pv_q.hostSlice(u16).?[p * cur_tl * HV * DV .. p * cur_tl * HV * DV + rows * HV * DV], ref.pv_bf16, "tl4_quant.cur_pv");
            try expectSliceBitsEq(f32, cur_pg_q.hostSlice(f32).?[p * cur_tl * HV * 2 .. p * cur_tl * HV * 2 + rows * HV * 2], ref.pg, "tl4_quant.cur_pg");
            try expectSliceBitsEq(u16, cur_ci_q.hostSlice(u16).?[p * (3 + cur_tl) * C_DIM .. p * (3 + cur_tl) * C_DIM + (3 + rows) * C_DIM], ref.conv_in, "tl4_quant.cur_conv_in");
            try expectSliceBitsEq(i8, xq.hostSlice(i8).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.xq, "tl4_quant.xq");
            for (0..FWHT_BLKS) |blk| {
                try expectSliceBitsEq(f32, xs.hostSlice(f32).?[blk * m_tot + row0 .. blk * m_tot + row0 + rows], ref.xs[blk * rows .. (blk + 1) * rows], "tl4_quant.xs");
            }
        }

        // Verify untouched canary places & unused rows were never touched.
        for (0..places) |p| {
            if (used_places[p]) continue;
            try expectAllU16Eq(state_oop.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], CANARY_U16, "tl4.unused_state_oop");
            try expectSliceBitsEq(u16, state_ip.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], state_in.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], "tl4.unused_state_ip");
            try expectAllU16Eq(cur_pk_rot.hostSlice(u16).?[p * cur_tl * HK * DK .. (p + 1) * cur_tl * HK * DK], CANARY_U16, "tl4.unused_cur_pk");
            try expectAllU16Eq(cur_ci_rot.hostSlice(u16).?[p * (3 + cur_tl) * C_DIM .. (p + 1) * (3 + cur_tl) * C_DIM], CANARY_U16, "tl4.unused_cur_ci");
        }
        for (unused_rows) |r_idx| {
            try expectAllU16Eq(x_rot.hostSlice(u16).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], CANARY_U16, "tl4.unused_x_rot");
            try expectAllI8Eq(xq.hostSlice(i8).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], CANARY_I8, "tl4.unused_xq");
            for (0..FWHT_BLKS) |blk| {
                try expectAllF32BitsEq(xs.hostSlice(f32).?[blk * m_tot + r_idx .. blk * m_tot + r_idx + 1], CANARY_F32, "tl4.unused_xs");
            }
        }
    }

    // ── 1B. TL8 bucket (`B = 5` in `P = 8`, mixed `rows in {1,4,5,7,8}`, `prev_tl = 8`,
    //         `prev_acc in {0,3,6,8,5}` exercising BOTH SMEM `pt<4` and device fallback `pt>=4`,
    //         standalone `z_buf` with `z_off=0`, unspecialized & FC) ──
    {
        const places: usize = 8;
        const prev_tl: usize = 8;
        const cur_tl: usize = 8;
        const m_tot: usize = 27; // 25 active + 2 canary rows {5, 26}
        const requests = [_]req_table.Request{
            .{ .place = 7, .row0 = 0, .rows = 5, .pos = 10 },
            .{ .place = 2, .row0 = 6, .rows = 8, .pos = 20 },
            .{ .place = 5, .row0 = 14, .rows = 1, .pos = 30 },
            .{ .place = 0, .row0 = 15, .rows = 7, .pos = 40 },
            .{ .place = 3, .row0 = 22, .rows = 4, .pos = 50 },
        };
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const qkv = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(C_DIM) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const prev_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const prev_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const prev_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl), @intCast(HV), 2 }, .float32);
        const prev_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + prev_tl), @intCast(C_DIM) }, .bfloat16);
        const prev_acc = try arena.allocTensor(&.{@intCast(places)}, .int32);
        const prev_path = try arena.allocTensor(&.{ @intCast(places), @intCast(prev_tl) }, .int32);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(requests.len), @intCast(req_table.WORDS) }, .uint32);

        const cur_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const cur_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const cur_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(cur_tl), @intCast(HV), 2 }, .float32);
        const cur_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + cur_tl), @intCast(C_DIM) }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
        const xq = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

        fillBf16Rand(qkv.hostSlice(u16).?, 201, 0.5);
        fillBf16Rand(z_buf.hostSlice(u16).?, 202, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 203, 0.4);
        fillBf16Rand(w_ab.hostSlice(u16).?, 204, 0.25);
        fillBf16Rand(state_in.hostSlice(u16).?, 205, 0.3);
        fillBf16Rand(prev_pk.hostSlice(u16).?, 206, 0.4);
        fillBf16Rand(prev_pv.hostSlice(u16).?, 207, 0.4);
        fillF32Range(prev_pg.hostSlice(f32).?, 208, 0.2, 0.85);
        fillBf16Rand(prev_ci.hostSlice(u16).?, 209, 0.5);
        fillBf16Rand(conv_w.hostSlice(u16).?, 210, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 211, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 212, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 213, 0.5, 1.5);
        try req_table.write(rt_t, &requests);

        const acc8 = [_]i32{ 6, 8, 0, 5, 3 };
        @memset(prev_acc.hostSlice(i32).?, 0);
        for (requests, acc8) |r, av| {
            const p: usize = r.place;
            prev_acc.hostSlice(i32).?[p] = av;
            for (0..prev_tl) |t| prev_path.hostSlice(i32).?[p * prev_tl + t] = @intCast((t * 3) % prev_tl);
        }

        _ = try gdn.prewarmLazyVerifyPoolQuantFc(ctx.dev, &ctx.pipelines, .{
            .bucket = .tl8,
            .qs_stride = C_DIM,
            .z_off = 0,
            .z_stride = ROW_DIM,
        });

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = state_out,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .x_rot = x_rot,
            .requests = &requests,
            .verify_shape = .linear,
            .z_off = 0,
        });
        _ = try gdn.encodeLazyVerifyPoolQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = state_out,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .xq = xq,
            .xs = xs,
            .requests = &requests,
            .verify_shape = .linear,
            .z_off = 0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        var solo_arena = try ctx.createArena(64 * 1024 * 1024);
        defer solo_arena.deinit();
        for (requests) |r| {
            const p: usize = r.place;
            const row0: usize = r.row0;
            const rows: usize = r.rows;
            try solo_arena.reset();
            var ref = try runSoloVerifyReference(
                gpa,
                &ctx,
                &solo_arena,
                state_in.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
                prev_pk.hostSlice(u16).?[p * prev_tl * HK * DK .. (p + 1) * prev_tl * HK * DK],
                prev_pv.hostSlice(u16).?[p * prev_tl * HV * DV .. (p + 1) * prev_tl * HV * DV],
                prev_pg.hostSlice(f32).?[p * prev_tl * HV * 2 .. (p + 1) * prev_tl * HV * 2],
                prev_ci.hostSlice(u16).?[p * (3 + prev_tl) * C_DIM .. (p + 1) * (3 + prev_tl) * C_DIM],
                prev_tl,
                prev_acc.hostSlice(i32).?[p],
                prev_path.hostSlice(i32).?[p * prev_tl .. (p + 1) * prev_tl],
                qkv.hostSlice(u16).?[row0 * C_DIM .. (row0 + rows) * C_DIM],
                C_DIM,
                x_in.hostSlice(u16).?[row0 * K_DIM .. (row0 + rows) * K_DIM],
                z_buf.hostSlice(u16).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM],
                0,
                ROW_DIM,
                rows,
                w_ab,
                conv_w,
                a_log,
                dt_bias,
                q_scale,
                k_scale,
                norm_w,
            );
            defer ref.deinit(gpa);

            try expectSliceBitsEq(u16, state_out.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], ref.committed_state.hostSlice(u16).?, "tl8.state_out");
            try expectSliceBitsEq(u16, x_rot.hostSlice(u16).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.x_rot, "tl8.x_rot");
            try expectSliceBitsEq(i8, xq.hostSlice(i8).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.xq, "tl8.xq");
            for (0..FWHT_BLKS) |blk| {
                try expectSliceBitsEq(f32, xs.hostSlice(f32).?[blk * m_tot + row0 .. blk * m_tot + row0 + rows], ref.xs[blk * rows .. (blk + 1) * rows], "tl8.xs");
            }
        }
    }

    // ── 1C. Full-scale B = 256, P = 256, TL4, in-place state_io, reversed place order ──
    {
        const n: usize = 256;
        const tl: usize = 4;
        const m_tot: usize = n * tl;
        var requests: [n]req_table.Request = undefined;
        for (0..n) |i| {
            requests[i] = .{ .place = @intCast(n - 1 - i), .row0 = @intCast(i * tl), .rows = @intCast(tl), .pos = @intCast(i) };
        }
        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(QKVZ_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const st_orig = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const st_io = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const prev_pk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const prev_pv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const prev_pg = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), 2 }, .float32);
        const prev_ci = try arena.allocTensor(&.{ @intCast(n), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const prev_acc = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const prev_path = try arena.allocTensor(&.{ @intCast(n), @intCast(tl) }, .int32);
        const cur_pk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const cur_pv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const cur_pg = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), 2 }, .float32);
        const cur_ci = try arena.allocTensor(&.{ @intCast(n), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(n), @intCast(req_table.WORDS) }, .uint32);
        const xq = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

        @memset(qkvz.hostSlice(u16).?, 0);
        @memset(x_in.hostSlice(u16).?, 0);
        @memset(st_orig.hostSlice(u16).?, 0);
        @memset(prev_pk.hostSlice(u16).?, 0);
        @memset(prev_pv.hostSlice(u16).?, 0);
        @memset(prev_pg.hostSlice(f32).?, 0.5);
        @memset(prev_ci.hostSlice(u16).?, 0);
        fillBf16Rand(w_ab.hostSlice(u16).?, 3001, 0.25);
        fillBf16Rand(conv_w.hostSlice(u16).?, 3002, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 3003, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 3004, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 3005, 0.5, 1.5);
        try req_table.write(rt_t, &requests);
        for (0..n) |i| {
            const p: usize = requests[i].place;
            prev_acc.hostSlice(i32).?[p] = @intCast(i % (tl + 1));
            for (0..tl) |t| prev_path.hostSlice(i32).?[p * tl + t] = @intCast(t);
        }

        const spots = [_]usize{ 0, 1, 63, 128, 255 };
        for (spots) |i| {
            const p: usize = requests[i].place;
            const r0: usize = requests[i].row0;
            fillBf16Rand(qkvz.hostSlice(u16).?[r0 * QKVZ_STRIDE .. (r0 + tl) * QKVZ_STRIDE], 3100 + i, 0.5);
            fillBf16Rand(x_in.hostSlice(u16).?[r0 * K_DIM .. (r0 + tl) * K_DIM], 3200 + i, 0.4);
            fillBf16Rand(st_orig.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], 3300 + i, 0.3);
            fillBf16Rand(prev_pk.hostSlice(u16).?[p * tl * HK * DK .. (p + 1) * tl * HK * DK], 3400 + i, 0.4);
            fillBf16Rand(prev_pv.hostSlice(u16).?[p * tl * HV * DV .. (p + 1) * tl * HV * DV], 3500 + i, 0.4);
            fillF32Range(prev_pg.hostSlice(f32).?[p * tl * HV * 2 .. (p + 1) * tl * HV * 2], 3600 + i, 0.2, 0.85);
            fillBf16Rand(prev_ci.hostSlice(u16).?[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM], 3700 + i, 0.5);
        }
        @memcpy(st_io.hostSlice(u16).?, st_orig.hostSlice(u16).?);

        // Poison prev_path to 999 while running `linear_prev_path = true` at B = 256 to prove
        // linear mode skips prev_path[] reads and matches solo 0-ULP!
        @memset(prev_path.hostSlice(i32).?, 999);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = st_io,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_io,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .xq = xq,
            .xs = xs,
            .requests = &requests,
            .verify_shape = .linear,
            .linear_prev_path = true,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const lin_path_256 = [_]i32{ 0, 1, 2, 3 };
        var solo_arena = try ctx.createArena(64 * 1024 * 1024);
        defer solo_arena.deinit();
        for (spots) |i| {
            const p: usize = requests[i].place;
            const r0: usize = requests[i].row0;
            try solo_arena.reset();
            var ref = try runSoloVerifyReference(
                gpa,
                &ctx,
                &solo_arena,
                st_orig.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
                prev_pk.hostSlice(u16).?[p * tl * HK * DK .. (p + 1) * tl * HK * DK],
                prev_pv.hostSlice(u16).?[p * tl * HV * DV .. (p + 1) * tl * HV * DV],
                prev_pg.hostSlice(f32).?[p * tl * HV * 2 .. (p + 1) * tl * HV * 2],
                prev_ci.hostSlice(u16).?[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM],
                tl,
                prev_acc.hostSlice(i32).?[p],
                &lin_path_256,
                qkvz.hostSlice(u16).?[r0 * QKVZ_STRIDE .. (r0 + tl) * QKVZ_STRIDE],
                QKVZ_STRIDE,
                x_in.hostSlice(u16).?[r0 * K_DIM .. (r0 + tl) * K_DIM],
                qkvz.hostSlice(u16).?[r0 * QKVZ_STRIDE .. (r0 + tl) * QKVZ_STRIDE],
                gdn.graphs.SUPPORTED_Z_OFF,
                QKVZ_STRIDE,
                tl,
                w_ab,
                conv_w,
                a_log,
                dt_bias,
                q_scale,
                k_scale,
                norm_w,
            );
            defer ref.deinit(gpa);
            try expectSliceBitsEq(u16, st_io.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], ref.committed_state.hostSlice(u16).?, "b256.state_io");
            try expectSliceBitsEq(i8, xq.hostSlice(i8).?[r0 * ROW_DIM .. (r0 + tl) * ROW_DIM], ref.xq, "b256.xq");
            for (0..FWHT_BLKS) |blk| {
                try expectSliceBitsEq(f32, xs.hostSlice(f32).?[blk * m_tot + r0 .. blk * m_tot + r0 + tl], ref.xs[blk * tl .. (blk + 1) * tl], "b256.xs");
            }
        }
    }
}

test "gpu-gdn-lazy-verify-parity: multi-round lazy-commit chain (Round 0 -> 1 -> 2 -> PR1 commit) 0-ULP vs solo chains" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    const places: usize = 8;
    const tl: usize = 4;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Shared layer weights
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    fillBf16Rand(w_ab.hostSlice(u16).?, 4001, 0.25);
    fillBf16Rand(conv_w.hostSlice(u16).?, 4002, 0.5);
    fillBf16Range(a_log.hostSlice(u16).?, 4003, -0.8, 0.4);
    fillBf16Range(dt_bias.hostSlice(u16).?, 4004, -0.8, 0.8);
    q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    fillBf16Range(norm_w.hostSlice(u16).?, 4005, 0.5, 1.5);

    // Pooled persistent state + ping-pong A/B prework buffers
    const st_init = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const st_io = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const pk_a = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const pv_a = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const pg_a = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const ci_a = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const pk_b = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const pv_b = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const pg_b = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const ci_b = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const prev_acc = try arena.allocTensor(&.{@intCast(places)}, .int32);
    const prev_path = try arena.allocTensor(&.{ @intCast(places), @intCast(tl) }, .int32);
    const final_conv = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);

    fillBf16Rand(st_init.hostSlice(u16).?, 4010, 0.3);
    @memcpy(st_io.hostSlice(u16).?, st_init.hostSlice(u16).?);
    fillBf16Rand(ci_a.hostSlice(u16).?, 4011, 0.5);
    const init_conv0 = try gpa.dupe(u16, ci_a.hostSlice(u16).?);
    defer gpa.free(init_conv0);
    @memset(prev_acc.hostSlice(i32).?, 0);
    for (0..places) |p| {
        for (0..tl) |t| prev_path.hostSlice(i32).?[p * tl + t] = @intCast(t);
    }

    // Round 0: 3 requests in places {5, 1, 7}, rows {4, 3, 2}, prev_acc = {0, 0, 0} -> writes buf B, emits Rot
    const r0_reqs = [_]req_table.Request{
        .{ .place = 5, .row0 = 0, .rows = 4, .pos = 10 },
        .{ .place = 1, .row0 = 4, .rows = 3, .pos = 20 },
        .{ .place = 7, .row0 = 7, .rows = 2, .pos = 30 },
    };
    const r0_m: usize = 9;
    const r0_qkvz = try arena.allocTensor(&.{ @intCast(r0_m), @intCast(QKVZ_STRIDE) }, .bfloat16);
    const r0_xin = try arena.allocTensor(&.{ @intCast(r0_m), @intCast(K_DIM) }, .bfloat16);
    const r0_rt = try arena.allocTensor(&.{ @intCast(r0_reqs.len), @intCast(req_table.WORDS) }, .uint32);
    const r0_xrot = try arena.allocTensor(&.{ @intCast(r0_m), @intCast(ROW_DIM) }, .bfloat16);
    fillBf16Rand(r0_qkvz.hostSlice(u16).?, 4101, 0.5);
    fillBf16Rand(r0_xin.hostSlice(u16).?, 4102, 0.4);
    try req_table.write(r0_rt, &r0_reqs);

    // Round 1: reordered & shrunk {7, 5} (place 1 finished -> standalone commit from buf B!),
    //          prev_acc[7]=2, prev_acc[5]=3, rows={4, 2} -> reads buf B, writes buf A, emits QuantI8
    const r1_reqs = [_]req_table.Request{
        .{ .place = 7, .row0 = 0, .rows = 4, .pos = 32 },
        .{ .place = 5, .row0 = 4, .rows = 2, .pos = 13 },
    };
    const r1_m: usize = 6;
    const r1_qkvz = try arena.allocTensor(&.{ @intCast(r1_m), @intCast(QKVZ_STRIDE) }, .bfloat16);
    const r1_xin = try arena.allocTensor(&.{ @intCast(r1_m), @intCast(K_DIM) }, .bfloat16);
    const r1_rt = try arena.allocTensor(&.{ @intCast(r1_reqs.len), @intCast(req_table.WORDS) }, .uint32);
    const r1_xq = try arena.allocTensor(&.{ @intCast(r1_m), @intCast(ROW_DIM) }, .int8);
    const r1_xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(r1_m) }, .float32);
    fillBf16Rand(r1_qkvz.hostSlice(u16).?, 4201, 0.5);
    fillBf16Rand(r1_xin.hostSlice(u16).?, 4202, 0.4);
    try req_table.write(r1_rt, &r1_reqs);

    // Execute Round 0
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = r0_qkvz,
            .x_in = r0_xin,
            .w_ab = w_ab,
            .state_in = st_io,
            .prev_pk = pk_a,
            .prev_pv = pv_a,
            .prev_pg = pg_a,
            .prev_conv_in = ci_a,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = r0_qkvz,
            .norm_w = norm_w,
            .req_table = r0_rt,
            .state_out = st_io,
            .cur_pk = pk_b,
            .cur_pv = pv_b,
            .cur_pg = pg_b,
            .cur_conv_in = ci_b,
            .x_rot = r0_xrot,
            .requests = &r0_reqs,
            .verify_shape = .linear,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Update prev_acc for Round 1 (place 5 accepted 3, place 7 accepted 2; place 1 commits 2 via PR 1 replay!)
    prev_acc.hostSlice(i32).?[5] = 3;
    prev_acc.hostSlice(i32).?[7] = 2;

    const p1_fin_reqs = [_]req_table.Request{.{ .place = 1, .row0 = 0, .rows = 3, .pos = 20 }};
    const p1_rt = try arena.allocTensor(&.{ 1, @intCast(req_table.WORDS) }, .uint32);
    const p1_acc = try arena.allocTensor(&.{1}, .int32);
    const p1_path = try arena.allocTensor(&.{3}, .int32);
    try req_table.write(p1_rt, &p1_fin_reqs);
    p1_acc.hostSlice(i32).?[0] = 2;
    p1_path.hostSlice(i32).?[0] = 0;
    p1_path.hostSlice(i32).?[1] = 1;
    p1_path.hostSlice(i32).?[2] = 2;

    // Execute Round 1 (lazy-commits places 7 & 5 from buf B -> writes buf A) + standalone commit for place 1
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = r1_qkvz,
            .x_in = r1_xin,
            .w_ab = w_ab,
            .state_in = st_io,
            .prev_pk = pk_b,
            .prev_pv = pv_b,
            .prev_pg = pg_b,
            .prev_conv_in = ci_b,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = r1_qkvz,
            .norm_w = norm_w,
            .req_table = r1_rt,
            .state_out = st_io,
            .cur_pk = pk_a,
            .cur_pv = pv_a,
            .cur_pg = pg_a,
            .cur_conv_in = ci_a,
            .xq = r1_xq,
            .xs = r1_xs,
            .requests = &r1_reqs,
            .verify_shape = .linear,
        });
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = st_io,
            .pk = pk_b,
            .pv = pv_b,
            .pg = pg_b,
            .conv_in = ci_b,
            .req_table = p1_rt,
            .acc_lens = p1_acc,
            .path = p1_path,
            .state_out = st_io,
            .conv_out = final_conv,
            .requests = &p1_fin_reqs,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Final commit of places {7, 5} from buf A via PR 1 `encodeDecodeReplayPool` (acc = {4, 1})
    const fin_reqs = [_]req_table.Request{
        .{ .place = 7, .row0 = 0, .rows = 4, .pos = 32 },
        .{ .place = 5, .row0 = 4, .rows = 2, .pos = 13 },
    };
    const fin_rt = try arena.allocTensor(&.{ 2, @intCast(req_table.WORDS) }, .uint32);
    const fin_acc = try arena.allocTensor(&.{2}, .int32);
    const fin_path = try arena.allocTensor(&.{6}, .int32);
    try req_table.write(fin_rt, &fin_reqs);
    fin_acc.hostSlice(i32).?[0] = 4;
    fin_acc.hostSlice(i32).?[1] = 1;
    fin_path.hostSlice(i32).?[0] = 0;
    fin_path.hostSlice(i32).?[1] = 1;
    fin_path.hostSlice(i32).?[2] = 2;
    fin_path.hostSlice(i32).?[3] = 3;
    fin_path.hostSlice(i32).?[4] = 0;
    fin_path.hostSlice(i32).?[5] = 1;

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = st_io,
            .pk = pk_a,
            .pv = pv_a,
            .pg = pg_a,
            .conv_in = ci_a,
            .req_table = fin_rt,
            .acc_lens = fin_acc,
            .path = fin_path,
            .state_out = st_io,
            .conv_out = final_conv,
            .requests = &fin_reqs,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Verify all 3 places (5, 1, 7) against completely independent solo chains!
    var solo_arena = try ctx.createArena(64 * 1024 * 1024);
    defer solo_arena.deinit();

    // Place 5: Round 0 (4 rows, acc 3) -> Round 1 (2 rows, acc 1)
    {
        try solo_arena.reset();
        const p: usize = 5;
        const dummy_pk = try gpa.alloc(u16, tl * HK * DK);
        defer gpa.free(dummy_pk);
        const dummy_pv = try gpa.alloc(u16, tl * HV * DV);
        defer gpa.free(dummy_pv);
        const dummy_pg = try gpa.alloc(f32, tl * HV * 2);
        defer gpa.free(dummy_pg);
        const lin_path = [_]i32{ 0, 1, 2, 3 };
        var r0_ref = try runSoloVerifyReference(
            gpa,
            &ctx,
            &solo_arena,
            st_init.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
            dummy_pk,
            dummy_pv,
            dummy_pg,
            init_conv0[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM],
            tl,
            0,
            &lin_path,
            r0_qkvz.hostSlice(u16).?[0 .. 4 * QKVZ_STRIDE],
            QKVZ_STRIDE,
            r0_xin.hostSlice(u16).?[0 .. 4 * K_DIM],
            r0_qkvz.hostSlice(u16).?[0 .. 4 * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            4,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer r0_ref.deinit(gpa);
        try expectSliceBitsEq(u16, r0_xrot.hostSlice(u16).?[0 .. 4 * ROW_DIM], r0_ref.x_rot, "chain.p5.r0.x_rot");

        // Pass RAW unmodified F32 pk/pv from Round 0's `GdnStepSplit4Core` into Round 1's solo replay!
        const st_after_r0 = try gpa.dupe(u16, r0_ref.committed_state.hostSlice(u16).?);
        defer gpa.free(st_after_r0);
        try solo_arena.reset();
        var r1_ref = try runSoloVerifyReferenceEx(
            gpa,
            &ctx,
            &solo_arena,
            st_after_r0,
            null,
            null,
            r0_ref.pk_f32,
            r0_ref.pv_f32,
            r0_ref.pg,
            r0_ref.conv_in,
            4,
            3,
            &lin_path,
            r1_qkvz.hostSlice(u16).?[4 * QKVZ_STRIDE .. 6 * QKVZ_STRIDE],
            QKVZ_STRIDE,
            r1_xin.hostSlice(u16).?[4 * K_DIM .. 6 * K_DIM],
            r1_qkvz.hostSlice(u16).?[4 * QKVZ_STRIDE .. 6 * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            2,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer r1_ref.deinit(gpa);
        try expectSliceBitsEq(i8, r1_xq.hostSlice(i8).?[4 * ROW_DIM .. 6 * ROW_DIM], r1_ref.xq, "chain.p5.r1.xq");
        for (0..FWHT_BLKS) |blk| {
            try expectSliceBitsEq(f32, r1_xs.hostSlice(f32).?[blk * r1_m + 4 .. blk * r1_m + 6], r1_ref.xs[blk * 2 .. (blk + 1) * 2], "chain.p5.r1.xs");
        }

        // Final solo replay of 1 accepted token from Round 1
        const st_after_r1_commit = try gpa.dupe(u16, r1_ref.committed_state.hostSlice(u16).?);
        defer gpa.free(st_after_r1_commit);
        try solo_arena.reset();
        const s_st_in = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_st_out = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_co_out = try solo_arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_pk = try solo_arena.allocTensor(&.{ 2, @intCast(HK), @intCast(DK) }, .float32);
        const s_pv = try solo_arena.allocTensor(&.{ 2, @intCast(HV), @intCast(DV) }, .float32);
        const s_pg = try solo_arena.allocTensor(&.{ 2, @intCast(HV), 2 }, .float32);
        const s_ci = try solo_arena.allocTensor(&.{ 1, 5, @intCast(C_DIM) }, .bfloat16);
        const s_path = try solo_arena.allocTensor(&.{2}, .int32);
        const s_np = try solo_arena.allocTensor(&.{1}, .int32);
        const s_cr = try solo_arena.allocTensor(&.{3}, .int32);
        @memcpy(s_st_in.hostSlice(u16).?, st_after_r1_commit);
        @memcpy(s_pk.hostSlice(f32).?, r1_ref.pk_f32);
        @memcpy(s_pv.hostSlice(f32).?, r1_ref.pv_f32);
        @memcpy(s_pg.hostSlice(f32).?, r1_ref.pg);
        @memcpy(s_ci.hostSlice(u16).?, r1_ref.conv_in);
        s_path.hostSlice(i32).?[0] = 0;
        s_path.hostSlice(i32).?[1] = 1;
        s_np.hostSlice(i32).?[0] = 1;
        const cr1 = computeSoloConvRows(1, s_path.hostSlice(i32).?[0..1]);
        @memcpy(s_cr.hostSlice(i32).?, &cr1);
        var cbf = try ctx.beginCommandBuffer(false);
        var encf = try cbf.beginCompute();
        _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &encf, .{
            .state_in = s_st_in,
            .pk = s_pk,
            .pv = s_pv,
            .pg = s_pg,
            .path = s_path,
            .n_path = s_np,
            .conv_in = s_ci,
            .conv_rows = s_cr,
            .state_out = s_st_out,
            .conv_out = s_co_out,
        });
        encf.end();
        _ = try cbf.commitAndWait();
        try expectSliceBitsEq(u16, st_io.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], s_st_out.hostSlice(u16).?, "chain.p5.final_state");
        try expectSliceBitsEq(u16, final_conv.hostSlice(u16).?[p * CONV_ELEMS .. (p + 1) * CONV_ELEMS], s_co_out.hostSlice(u16).?, "chain.p5.final_conv");
    }

    // Place 7: Round 0 (2 rows, acc 2) -> Round 1 (4 rows, acc 4)
    {
        try solo_arena.reset();
        const p: usize = 7;
        const dummy_pk = try gpa.alloc(u16, tl * HK * DK);
        defer gpa.free(dummy_pk);
        const dummy_pv = try gpa.alloc(u16, tl * HV * DV);
        defer gpa.free(dummy_pv);
        const dummy_pg = try gpa.alloc(f32, tl * HV * 2);
        defer gpa.free(dummy_pg);
        const lin_path = [_]i32{ 0, 1, 2, 3 };
        var r0_ref = try runSoloVerifyReference(
            gpa,
            &ctx,
            &solo_arena,
            st_init.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
            dummy_pk,
            dummy_pv,
            dummy_pg,
            init_conv0[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM],
            tl,
            0,
            &lin_path,
            r0_qkvz.hostSlice(u16).?[7 * QKVZ_STRIDE .. 9 * QKVZ_STRIDE],
            QKVZ_STRIDE,
            r0_xin.hostSlice(u16).?[7 * K_DIM .. 9 * K_DIM],
            r0_qkvz.hostSlice(u16).?[7 * QKVZ_STRIDE .. 9 * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            2,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer r0_ref.deinit(gpa);
        try expectSliceBitsEq(u16, r0_xrot.hostSlice(u16).?[7 * ROW_DIM .. 9 * ROW_DIM], r0_ref.x_rot, "chain.p7.r0.x_rot");

        const st_after_r0 = try gpa.dupe(u16, r0_ref.committed_state.hostSlice(u16).?);
        defer gpa.free(st_after_r0);
        try solo_arena.reset();
        var r1_ref = try runSoloVerifyReferenceEx(
            gpa,
            &ctx,
            &solo_arena,
            st_after_r0,
            null,
            null,
            r0_ref.pk_f32,
            r0_ref.pv_f32,
            r0_ref.pg,
            r0_ref.conv_in,
            2,
            2,
            &lin_path,
            r1_qkvz.hostSlice(u16).?[0 .. 4 * QKVZ_STRIDE],
            QKVZ_STRIDE,
            r1_xin.hostSlice(u16).?[0 .. 4 * K_DIM],
            r1_qkvz.hostSlice(u16).?[0 .. 4 * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            4,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer r1_ref.deinit(gpa);
        try expectSliceBitsEq(i8, r1_xq.hostSlice(i8).?[0 .. 4 * ROW_DIM], r1_ref.xq, "chain.p7.r1.xq");
        for (0..FWHT_BLKS) |blk| {
            try expectSliceBitsEq(f32, r1_xs.hostSlice(f32).?[blk * r1_m .. blk * r1_m + 4], r1_ref.xs[blk * 4 .. (blk + 1) * 4], "chain.p7.r1.xs");
        }

        const st_after_r1_commit = try gpa.dupe(u16, r1_ref.committed_state.hostSlice(u16).?);
        defer gpa.free(st_after_r1_commit);
        try solo_arena.reset();
        const s_st_in = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_st_out = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_co_out = try solo_arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_pk = try solo_arena.allocTensor(&.{ 4, @intCast(HK), @intCast(DK) }, .float32);
        const s_pv = try solo_arena.allocTensor(&.{ 4, @intCast(HV), @intCast(DV) }, .float32);
        const s_pg = try solo_arena.allocTensor(&.{ 4, @intCast(HV), 2 }, .float32);
        const s_ci = try solo_arena.allocTensor(&.{ 1, 7, @intCast(C_DIM) }, .bfloat16);
        const s_path = try solo_arena.allocTensor(&.{4}, .int32);
        const s_np = try solo_arena.allocTensor(&.{1}, .int32);
        const s_cr = try solo_arena.allocTensor(&.{3}, .int32);
        @memcpy(s_st_in.hostSlice(u16).?, st_after_r1_commit);
        @memcpy(s_pk.hostSlice(f32).?, r1_ref.pk_f32);
        @memcpy(s_pv.hostSlice(f32).?, r1_ref.pv_f32);
        @memcpy(s_pg.hostSlice(f32).?, r1_ref.pg);
        @memcpy(s_ci.hostSlice(u16).?, r1_ref.conv_in);
        for (0..4) |t| s_path.hostSlice(i32).?[t] = @intCast(t);
        s_np.hostSlice(i32).?[0] = 4;
        const cr4 = computeSoloConvRows(4, s_path.hostSlice(i32).?[0..4]);
        @memcpy(s_cr.hostSlice(i32).?, &cr4);
        var cbf = try ctx.beginCommandBuffer(false);
        var encf = try cbf.beginCompute();
        _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &encf, .{
            .state_in = s_st_in,
            .pk = s_pk,
            .pv = s_pv,
            .pg = s_pg,
            .path = s_path,
            .n_path = s_np,
            .conv_in = s_ci,
            .conv_rows = s_cr,
            .state_out = s_st_out,
            .conv_out = s_co_out,
        });
        encf.end();
        _ = try cbf.commitAndWait();
        try expectSliceBitsEq(u16, st_io.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], s_st_out.hostSlice(u16).?, "chain.p7.final_state");
        try expectSliceBitsEq(u16, final_conv.hostSlice(u16).?[p * CONV_ELEMS .. (p + 1) * CONV_ELEMS], s_co_out.hostSlice(u16).?, "chain.p7.final_conv");
    }

    // Place 1: Round 0 (3 rows) -> standalone PR 1 commit (acc 2)
    {
        try solo_arena.reset();
        const p: usize = 1;
        const dummy_pk = try gpa.alloc(u16, tl * HK * DK);
        defer gpa.free(dummy_pk);
        const dummy_pv = try gpa.alloc(u16, tl * HV * DV);
        defer gpa.free(dummy_pv);
        const dummy_pg = try gpa.alloc(f32, tl * HV * 2);
        defer gpa.free(dummy_pg);
        const lin_path = [_]i32{ 0, 1, 2, 3 };
        var r0_ref = try runSoloVerifyReference(
            gpa,
            &ctx,
            &solo_arena,
            st_init.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
            dummy_pk,
            dummy_pv,
            dummy_pg,
            init_conv0[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM],
            tl,
            0,
            &lin_path,
            r0_qkvz.hostSlice(u16).?[4 * QKVZ_STRIDE .. 7 * QKVZ_STRIDE],
            QKVZ_STRIDE,
            r0_xin.hostSlice(u16).?[4 * K_DIM .. 7 * K_DIM],
            r0_qkvz.hostSlice(u16).?[4 * QKVZ_STRIDE .. 7 * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            3,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer r0_ref.deinit(gpa);
        try expectSliceBitsEq(u16, r0_xrot.hostSlice(u16).?[4 * ROW_DIM .. 7 * ROW_DIM], r0_ref.x_rot, "chain.p1.r0.x_rot");

        const st_after_r0 = try gpa.dupe(u16, r0_ref.committed_state.hostSlice(u16).?);
        defer gpa.free(st_after_r0);
        try solo_arena.reset();
        const s_st_in = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_st_out = try solo_arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_co_out = try solo_arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_pk = try solo_arena.allocTensor(&.{ 3, @intCast(HK), @intCast(DK) }, .float32);
        const s_pv = try solo_arena.allocTensor(&.{ 3, @intCast(HV), @intCast(DV) }, .float32);
        const s_pg = try solo_arena.allocTensor(&.{ 3, @intCast(HV), 2 }, .float32);
        const s_ci = try solo_arena.allocTensor(&.{ 1, 6, @intCast(C_DIM) }, .bfloat16);
        const s_path = try solo_arena.allocTensor(&.{3}, .int32);
        const s_np = try solo_arena.allocTensor(&.{1}, .int32);
        const s_cr = try solo_arena.allocTensor(&.{3}, .int32);
        @memcpy(s_st_in.hostSlice(u16).?, st_after_r0);
        @memcpy(s_pk.hostSlice(f32).?, r0_ref.pk_f32);
        @memcpy(s_pv.hostSlice(f32).?, r0_ref.pv_f32);
        @memcpy(s_pg.hostSlice(f32).?, r0_ref.pg);
        @memcpy(s_ci.hostSlice(u16).?, r0_ref.conv_in);
        for (0..3) |t| s_path.hostSlice(i32).?[t] = @intCast(t);
        s_np.hostSlice(i32).?[0] = 2;
        const cr2 = computeSoloConvRows(2, s_path.hostSlice(i32).?[0..2]);
        @memcpy(s_cr.hostSlice(i32).?, &cr2);
        var cbf = try ctx.beginCommandBuffer(false);
        var encf = try cbf.beginCompute();
        _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &encf, .{
            .state_in = s_st_in,
            .pk = s_pk,
            .pv = s_pv,
            .pg = s_pg,
            .path = s_path,
            .n_path = s_np,
            .conv_in = s_ci,
            .conv_rows = s_cr,
            .state_out = s_st_out,
            .conv_out = s_co_out,
        });
        encf.end();
        _ = try cbf.commitAndWait();
        try expectSliceBitsEq(u16, st_io.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], s_st_out.hostSlice(u16).?, "chain.p1.final_state");
        try expectSliceBitsEq(u16, final_conv.hostSlice(u16).?[p * CONV_ELEMS .. (p + 1) * CONV_ELEMS], s_co_out.hostSlice(u16).?, "chain.p1.final_conv");
    }
}

test "gpu-gdn-lazy-verify-parity: neighbor invariance & NaN isolation across Rot and QuantI8" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    const places: usize = 3;
    const tl: usize = 4;
    const m_tot: usize = 9;
    const requests = [_]req_table.Request{
        .{ .place = 2, .row0 = 0, .rows = 3, .pos = 1 },
        .{ .place = 0, .row0 = 3, .rows = 4, .pos = 2 }, // poisoned request
        .{ .place = 1, .row0 = 7, .rows = 2, .pos = 3 },
    };

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(QKVZ_STRIDE) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const prev_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const prev_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const prev_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const prev_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const prev_acc = try arena.allocTensor(&.{@intCast(places)}, .int32);
    const prev_path = try arena.allocTensor(&.{ @intCast(places), @intCast(tl) }, .int32);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ 3, @intCast(req_table.WORDS) }, .uint32);

    const st_clean = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const cur_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const cur_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const cur_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const cur_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const xrot_clean = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
    const xq_clean = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
    const xs_clean = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

    const st_nan = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const xrot_nan = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
    const xq_nan = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
    const xs_nan = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

    fillBf16Rand(qkvz.hostSlice(u16).?, 5001, 0.5);
    fillBf16Rand(x_in.hostSlice(u16).?, 5002, 0.4);
    fillBf16Rand(w_ab.hostSlice(u16).?, 5003, 0.25);
    fillBf16Rand(state_in.hostSlice(u16).?, 5004, 0.3);
    fillBf16Rand(prev_pk.hostSlice(u16).?, 5005, 0.4);
    fillBf16Rand(prev_pv.hostSlice(u16).?, 5006, 0.4);
    fillF32Range(prev_pg.hostSlice(f32).?, 5007, 0.2, 0.85);
    fillBf16Rand(prev_ci.hostSlice(u16).?, 5008, 0.5);
    fillBf16Rand(conv_w.hostSlice(u16).?, 5009, 0.5);
    fillBf16Range(a_log.hostSlice(u16).?, 5010, -0.8, 0.4);
    fillBf16Range(dt_bias.hostSlice(u16).?, 5011, -0.8, 0.8);
    q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    fillBf16Range(norm_w.hostSlice(u16).?, 5012, 0.5, 1.5);
    try req_table.write(rt_t, &requests);
    for (0..places) |p| {
        prev_acc.hostSlice(i32).?[p] = 2;
        for (0..tl) |t| prev_path.hostSlice(i32).?[p * tl + t] = @intCast(t);
    }

    // Clean run
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_clean,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .x_rot = xrot_clean,
            .requests = &requests,
            .verify_shape = .linear,
        });
        _ = try gdn.encodeLazyVerifyPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_clean,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .xq = xq_clean,
            .xs = xs_clean,
            .requests = &requests,
            .verify_shape = .linear,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Poison request 1 (place 0, row 3..6) with qNaN in z_buf (block 0) and prev_pk!
    qkvz.hostSlice(u16).?[3 * QKVZ_STRIDE + gdn.graphs.SUPPORTED_Z_OFF + 7] = 0x7FC0;
    prev_pk.hostSlice(u16).?[0 * tl * HK * DK + 3] = 0x7FC0;

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_nan,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .x_rot = xrot_nan,
            .requests = &requests,
            .verify_shape = .linear,
        });
        _ = try gdn.encodeLazyVerifyPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_nan,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .xq = xq_nan,
            .xs = xs_nan,
            .requests = &requests,
            .verify_shape = .linear,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Poisoned request 1 (row 3, block 0) MUST propagate NaN in both x_rot and xs!
    try std.testing.expect(std.math.isNan(xs_nan.hostSlice(f32).?[0 * m_tot + 3]));
    try std.testing.expect(std.math.isNan(harness.bf16BitsToF32(xrot_nan.hostSlice(u16).?[3 * ROW_DIM + 0])));

    // Clean neighbors (requests 0 & 2: places 2 & 1, rows 0..2 & 7..8) MUST be 100% bit-identical!
    for ([_]usize{ 0, 2 }) |bi| {
        const r = requests[bi];
        const p: usize = r.place;
        const r0: usize = r.row0;
        const rows: usize = r.rows;
        try expectSliceBitsEq(u16, st_nan.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], st_clean.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], "nan_iso.state");
        try expectSliceBitsEq(u16, xrot_nan.hostSlice(u16).?[r0 * ROW_DIM .. (r0 + rows) * ROW_DIM], xrot_clean.hostSlice(u16).?[r0 * ROW_DIM .. (r0 + rows) * ROW_DIM], "nan_iso.x_rot");
        try expectSliceBitsEq(i8, xq_nan.hostSlice(i8).?[r0 * ROW_DIM .. (r0 + rows) * ROW_DIM], xq_clean.hostSlice(i8).?[r0 * ROW_DIM .. (r0 + rows) * ROW_DIM], "nan_iso.xq");
        for (0..FWHT_BLKS) |blk| {
            try expectSliceBitsEq(f32, xs_nan.hostSlice(f32).?[blk * m_tot + r0 .. blk * m_tot + r0 + rows], xs_clean.hostSlice(f32).?[blk * m_tot + r0 .. blk * m_tot + r0 + rows], "nan_iso.xs");
        }
    }
}

test "gpu-gdn-lazy-verify-parity: live GPU kernel-source mutants caught (RED proof)" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    const tl: usize = 4;
    const requests = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 2, .pos = 1 }};
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ 2, @intCast(QKVZ_STRIDE) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ 2, @intCast(K_DIM) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const prev_pk = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const prev_pv = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const prev_pg = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HV), 2 }, .float32);
    const prev_ci = try arena.allocTensor(&.{ 1, @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const prev_acc = try arena.allocTensor(&.{1}, .int32);
    const prev_path = try arena.allocTensor(&.{ 1, @intCast(tl) }, .int32);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ 1, @intCast(req_table.WORDS) }, .uint32);

    const st_good = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const st_mut = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const cur_pk = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const cur_pv = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const cur_pg = try arena.allocTensor(&.{ 1, @intCast(tl), @intCast(HV), 2 }, .float32);
    const cur_ci = try arena.allocTensor(&.{ 1, @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const xq_good = try arena.allocTensor(&.{ 2, @intCast(ROW_DIM) }, .int8);
    const xs_good = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), 2 }, .float32);
    const xq_mut = try arena.allocTensor(&.{ 2, @intCast(ROW_DIM) }, .int8);
    const xs_mut = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), 2 }, .float32);

    fillBf16Rand(qkvz.hostSlice(u16).?, 6001, 0.5);
    fillBf16Rand(x_in.hostSlice(u16).?, 6002, 0.4);
    fillBf16Rand(w_ab.hostSlice(u16).?, 6003, 0.25);
    fillBf16Rand(state_in.hostSlice(u16).?, 6004, 0.3);
    fillBf16Rand(prev_pk.hostSlice(u16).?, 6005, 0.4);
    fillBf16Rand(prev_pv.hostSlice(u16).?, 6006, 0.4);
    fillF32Range(prev_pg.hostSlice(f32).?, 6007, 0.2, 0.85);
    fillBf16Rand(prev_ci.hostSlice(u16).?, 6008, 0.5);
    fillBf16Rand(conv_w.hostSlice(u16).?, 6009, 0.5);
    fillBf16Range(a_log.hostSlice(u16).?, 6010, -0.8, 0.4);
    fillBf16Range(dt_bias.hostSlice(u16).?, 6011, -0.8, 0.8);
    q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    fillBf16Range(norm_w.hostSlice(u16).?, 6012, 0.5, 1.5);
    try req_table.write(rt_t, &requests);
    prev_acc.hostSlice(i32).?[0] = 2;
    for (0..tl) |t| prev_path.hostSlice(i32).?[t] = @intCast(t);

    // Plant qNaN in row 1 block 0 z_buf so mutant 2 (NaN swallow) is also caught on the same run.
    qkvz.hostSlice(u16).?[1 * QKVZ_STRIDE + gdn.graphs.SUPPORTED_Z_OFF + 3] = 0x7FC0;

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeLazyVerifyPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_conv_in = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .state_out = st_good,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_conv_in = cur_ci,
            .xq = xq_good,
            .xs = xs_good,
            .requests = &requests,
            .verify_shape = .linear,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expect(std.math.isNan(xs_good.hostSlice(f32).?[0 * 2 + 1]));

    const bundle = gdn.lazyVerifyPoolQuantBundle(.tl4);
    const root = gdn.lazy_verify_graphs.graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16.single;
    const p: gdn.lazy_verify_graphs.LazyVerifyPoolQuantParams = .{
        .m_tot = 2,
        .prev_tl_cap = @intCast(tl),
        .flags = 0,
        .k_dim = @intCast(K_DIM),
        .qs_stride = @intCast(QKVZ_STRIDE),
        .z_off = @intCast(gdn.graphs.SUPPORTED_Z_OFF),
        .z_stride = @intCast(QKVZ_STRIDE),
        .eps_bits = @bitCast(@as(f32, 1e-6)),
        .floor_s_bits = @bitCast(gdn.lazy_verify_dispatch.DEFAULT_QUANT_SCALE_FLOOR),
    };

    const patches = [_]harness.MutantPatch{
        .{
            .name = "lazy_skip_replay",
            .site_class = .bounds,
            .needle = "for (uint pt = 0u; pt < prev_L; ++pt) {",
            .replacement = "for (uint pt = 0u; pt < 0u; ++pt) {",
        },
        .{
            .name = "lazy_nan_swallow",
            .site_class = .quantization,
            .needle = "const float sv = qs_floor_scale_f32(raw_sv, floor_s);",
            .replacement = "const float sv = metal::fmax(raw_sv, floor_s);",
        },
    };

    for (patches, 0..) |patch, idx| {
        const mut_pso = try harness.compileMutatedMslWithCache(
            gpa,
            ctx.dev,
            &ctx.pipelines,
            bundle.fn_name_z,
            bundle.msl_source.?,
            bundle.math_mode,
            &.none,
            patch,
        );
        const facts: qs.op_contract.Facts(gdn.lazy_verify_dispatch.LazyVerifyPoolQuantArg) = .init(.{
            .qkv = qkvz.facts(),
            .x_in = x_in.facts(),
            .w_ab = w_ab.facts(),
            .state_in = state_in.facts(),
            .prev_pk = prev_pk.facts(),
            .prev_pv = prev_pv.facts(),
            .prev_pg = prev_pg.facts(),
            .prev_conv_in = prev_ci.facts(),
            .prev_acc = prev_acc.facts(),
            .prev_path = prev_path.facts(),
            .conv_w = conv_w.facts(),
            .a_log = a_log.facts(),
            .dt_bias = dt_bias.facts(),
            .q_scale = q_scale.facts(),
            .k_scale = k_scale.facts(),
            .z_buf = qkvz.facts(),
            .norm_w = norm_w.facts(),
            .req_table = rt_t.facts(),
            .state_out = st_mut.facts(),
            .cur_pk = cur_pk.facts(),
            .cur_pv = cur_pv.facts(),
            .cur_pg = cur_pg.facts(),
            .cur_conv_in = cur_ci.facts(),
            .xq = xq_mut.facts(),
            .xs = xs_mut.facts(),
        });
        const mv = try qs.op_contract.validate(&gdn.lazy_verify_dispatch.LAZY_VERIFY_POOL_QUANT_CONTRACT, .metal, &facts, .{
            .requests = &requests,
            .verify_shape = .linear,
        });
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(mv.ticket(), mut_pso);
        try enc.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "qkv"));
        try enc.setTensorReadOnly(x_in, comptime gdn.common.bufSlot(root, "x_in"));
        try enc.setTensorReadOnly(w_ab, comptime gdn.common.bufSlot(root, "w_ab"));
        try enc.setTensorReadOnly(state_in, comptime gdn.common.bufSlot(root, "state_in"));
        try enc.setTensorReadOnly(prev_pk, comptime gdn.common.bufSlot(root, "prev_pk"));
        try enc.setTensorReadOnly(prev_pv, comptime gdn.common.bufSlot(root, "prev_pv"));
        try enc.setTensorReadOnly(prev_pg, comptime gdn.common.bufSlot(root, "prev_pg"));
        try enc.setTensorReadOnly(prev_ci, comptime gdn.common.bufSlot(root, "prev_conv_in"));
        try enc.setTensorReadOnly(prev_acc, comptime gdn.common.bufSlot(root, "prev_acc"));
        try enc.setTensorReadOnly(prev_path, comptime gdn.common.bufSlot(root, "prev_path"));
        try enc.setTensorReadOnly(conv_w, comptime gdn.common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(a_log, comptime gdn.common.bufSlot(root, "a_log"));
        try enc.setTensorReadOnly(dt_bias, comptime gdn.common.bufSlot(root, "dt_bias"));
        try enc.setTensorReadOnly(q_scale, comptime gdn.common.bufSlot(root, "q_scale"));
        try enc.setTensorReadOnly(k_scale, comptime gdn.common.bufSlot(root, "k_scale"));
        try enc.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "z_buf"));
        try enc.setTensorReadOnly(norm_w, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc.setTensorReadOnly(rt_t, comptime gdn.common.bufSlot(root, "req_table"));
        try enc.setTensor(st_mut, comptime gdn.common.bufSlot(root, "state_out"));
        try enc.setTensor(cur_pk, comptime gdn.common.bufSlot(root, "cur_pk"));
        try enc.setTensor(cur_pv, comptime gdn.common.bufSlot(root, "cur_pv"));
        try enc.setTensor(cur_pg, comptime gdn.common.bufSlot(root, "cur_pg"));
        try enc.setTensor(cur_ci, comptime gdn.common.bufSlot(root, "cur_conv_in"));
        try enc.setTensor(xq_mut, comptime gdn.common.bufSlot(root, "xq"));
        try enc.setTensor(xs_mut, comptime gdn.common.bufSlot(root, "xs"));
        try enc.setValue(gdn.lazy_verify_graphs.LazyVerifyPoolQuantParams, &p, comptime gdn.common.paramsSlot(root));
        try enc.launchThreadgroups(mv.ticket(), .{ 1, @intCast(HV / 2), 1 }, .{ 32, 8, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        if (idx == 0) {
            // Skipping lazy replay MUST differ on committed state!
            try std.testing.expect(!std.mem.eql(u16, st_mut.hostSlice(u16).?, st_good.hostSlice(u16).?));
        } else {
            // Swallowing NaN MUST produce non-NaN scale where good produced NaN!
            try std.testing.expect(!std.math.isNan(xs_mut.hostSlice(f32).?[0 * 2 + 1]));
        }
    }
}

test "gpu-gdn-lazy-verify-parity: A/B dot cancelling-sum and bf16 midpoint parity for TL=2,3,4 vs encodeStepSplit4VerifyLinear" {
    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    // Host self-check: verify the 2 midpoint patterns genuinely distinguish the 128-leaf balanced
    // binary tree from cross-half cancellation and linear left-to-right accumulation after bf16 cast.
    const SubChunkSum = struct {
        fn tree128(leaves: *const [128]f32) f32 {
            var cur = leaves.*;
            var n: usize = 128;
            while (n > 1) : (n /= 2) {
                for (0..n / 2) |i| cur[i] = cur[2 * i] + cur[2 * i + 1];
            }
            return cur[0];
        }
        fn linear128(leaves: *const [128]f32) f32 {
            var acc: f32 = 0.0;
            for (leaves.*) |v| acc += v;
            return acc;
        }
        fn crossHalf128(leaves: *const [128]f32) f32 {
            var acc: f32 = 0.0;
            for (0..64) |i| acc += leaves[i] + leaves[i + 64];
            return acc;
        }
    };
    const pow2_m8: f32 = @as(f32, 1.0) / 256.0;
    const pow2_m12: f32 = @as(f32, 1.0) / 4096.0;
    {
        // Pattern A: balanced tree rounds (4096 + 1 + 2^-8 + 2^-12) - 4096 to exact midpoint 1+2^-8 -> bf16 0x3F80;
        // cross-half cancels 4096-4096 first -> 1+2^-8+2^-12 -> bf16 0x3F81.
        var p_a: [128]f32 = @splat(0.0);
        p_a[0] = 4096.0;
        p_a[32] = 1.0;
        p_a[33] = pow2_m8;
        p_a[34] = pow2_m12;
        p_a[64] = -4096.0;
        const tree_a = harness.f32ToBf16Bits(SubChunkSum.tree128(&p_a));
        const cross_a = harness.f32ToBf16Bits(SubChunkSum.crossHalf128(&p_a));
        try std.testing.expectEqual(@as(u16, 0x3F80), tree_a);
        try std.testing.expectEqual(@as(u16, 0x3F81), cross_a);

        // Pattern B: balanced tree sums 2^-12 + 2^-12 = 2^-11 inside quadrant 1 before +4096 -> bf16 0x3F81;
        // linear left-to-right absorbs each 2^-12 into 4097+2^-8 -> bf16 0x3F80.
        var p_b = p_a;
        p_b[35] = pow2_m12;
        const tree_b = harness.f32ToBf16Bits(SubChunkSum.tree128(&p_b));
        const lin_b = harness.f32ToBf16Bits(SubChunkSum.linear128(&p_b));
        try std.testing.expectEqual(@as(u16, 0x3F81), tree_b);
        try std.testing.expectEqual(@as(u16, 0x3F80), lin_b);
    }

    // 4 requests covering TL=2 (N_K_SG=4, twice for patterns A & B), TL=3 (N_K_SG=2), TL=4 (N_K_SG=2).
    const places: usize = 5;
    const tl: usize = 4;
    const m_tot: usize = 11;
    const requests = [_]req_table.Request{
        .{ .place = 4, .row0 = 0, .rows = 2, .pos = 10 }, // TL=2: exact cancel + Pattern A
        .{ .place = 1, .row0 = 2, .rows = 2, .pos = 20 }, // TL=2: Pattern A + Pattern B
        .{ .place = 3, .row0 = 4, .rows = 3, .pos = 30 }, // TL=3: exact cancel + Pattern A + Pattern B
        .{ .place = 0, .row0 = 7, .rows = 4, .pos = 40 }, // TL=4: exact cancel + Pattern A + Pattern B + intra-quadrant cancel
    };

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(QKVZ_STRIDE) }, .bfloat16);
    const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
    const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
    const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const state_out = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const prev_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const prev_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const prev_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const prev_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const prev_acc = try arena.allocTensor(&.{@intCast(places)}, .int32);
    const prev_path = try arena.allocTensor(&.{ @intCast(places), @intCast(tl) }, .int32);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ @intCast(requests.len), @intCast(req_table.WORDS) }, .uint32);

    const cur_pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
    const cur_pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
    const cur_pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl), @intCast(HV), 2 }, .float32);
    const cur_ci = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
    const x_rot = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
    const xq = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
    const xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

    fillBf16Rand(qkvz.hostSlice(u16).?, 7101, 0.5);
    fillBf16Rand(state_in.hostSlice(u16).?, 7102, 0.3);
    fillBf16Rand(prev_pk.hostSlice(u16).?, 7103, 0.4);
    fillBf16Rand(prev_pv.hostSlice(u16).?, 7104, 0.4);
    fillF32Range(prev_pg.hostSlice(f32).?, 7105, 0.2, 0.85);
    fillBf16Rand(prev_ci.hostSlice(u16).?, 7106, 0.5);
    fillBf16Rand(conv_w.hostSlice(u16).?, 7107, 0.5);
    fillBf16Range(a_log.hostSlice(u16).?, 7108, -0.8, 0.4);
    fillBf16Range(dt_bias.hostSlice(u16).?, 7109, -0.8, 0.8);
    q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    fillBf16Range(norm_w.hostSlice(u16).?, 7110, 0.5, 1.5);
    @memset(prev_acc.hostSlice(i32).?, 0);
    @memset(prev_path.hostSlice(i32).?, 0);

    // Half-symmetric `w_ab`: `w_ab[1024 + k, col] == w_ab[k, col]` across all 64 (a, b) columns.
    // Element `k % 16 == 0` of every sub-chunk is exact ±1.0 so midpoint rows place exact leaf values
    // into any sub-chunk `c` while odd/even heads and a/b columns exercise opposite signs; `k % 16 != 0`
    // holds varied random bf16 values exercised by the full-width cancelling rows.
    const w_s = w_ab.hostSlice(u16).?;
    fillBf16Rand(w_s[0 .. 1024 * 2 * HV], 7111, 0.75);
    for (0..64) |c| {
        const k = c * 16;
        for (0..2 * HV) |col| {
            const sign: f32 = if ((col & 1) == 0) 1.0 else -1.0;
            w_s[k * 2 * HV + col] = harness.f32ToBf16Bits(sign);
        }
    }
    @memcpy(w_s[1024 * 2 * HV .. 2048 * 2 * HV], w_s[0 .. 1024 * 2 * HV]);

    const x_s = x_in.hostSlice(u16).?;
    @memset(x_s, 0);
    const fillExactCancel = struct {
        fn run(row: []u16, seed: u64) void {
            fillBf16Rand(row[0..1024], seed, 256.0);
            row[0] = harness.f32ToBf16Bits(4096.0);
            for (0..1024) |k| row[1024 + k] = row[k] ^ 0x8000;
        }
    }.run;
    const fillMidpoint = struct {
        fn run(row: []u16, extra_m12: bool) void {
            @memset(row, 0);
            row[0 * 16] = harness.f32ToBf16Bits(4096.0);
            row[32 * 16] = harness.f32ToBf16Bits(1.0);
            row[33 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 256.0);
            row[34 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 4096.0);
            if (extra_m12) row[35 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 4096.0);
            row[64 * 16] = harness.f32ToBf16Bits(-4096.0);
        }
    }.run;
    const fillIntraQuadMidpoint = struct {
        fn run(row: []u16) void {
            @memset(row, 0);
            // Exercises intra-quadrant xor 1,2,4,8 tree alongside cross-half cancellation.
            row[0 * 16] = harness.f32ToBf16Bits(4096.0);
            row[1 * 16] = harness.f32ToBf16Bits(-4096.0);
            row[8 * 16] = harness.f32ToBf16Bits(4096.0);
            row[16 * 16] = harness.f32ToBf16Bits(1.0);
            row[17 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 256.0);
            row[18 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 4096.0);
            row[19 * 16] = harness.f32ToBf16Bits(@as(f32, 1.0) / 4096.0);
            row[24 * 16] = harness.f32ToBf16Bits(-4096.0);
        }
    }.run;

    // req 0 (rows 0..2, TL=2)
    fillExactCancel(x_s[0 * K_DIM .. 1 * K_DIM], 7201);
    fillMidpoint(x_s[1 * K_DIM .. 2 * K_DIM], false);
    // req 1 (rows 2..4, TL=2)
    fillMidpoint(x_s[2 * K_DIM .. 3 * K_DIM], false);
    fillMidpoint(x_s[3 * K_DIM .. 4 * K_DIM], true);
    // req 2 (rows 4..7, TL=3)
    fillExactCancel(x_s[4 * K_DIM .. 5 * K_DIM], 7202);
    fillMidpoint(x_s[5 * K_DIM .. 6 * K_DIM], false);
    fillMidpoint(x_s[6 * K_DIM .. 7 * K_DIM], true);
    // req 3 (rows 7..11, TL=4)
    fillExactCancel(x_s[7 * K_DIM .. 8 * K_DIM], 7203);
    fillMidpoint(x_s[8 * K_DIM .. 9 * K_DIM], false);
    fillMidpoint(x_s[9 * K_DIM .. 10 * K_DIM], true);
    fillIntraQuadMidpoint(x_s[10 * K_DIM .. 11 * K_DIM]);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try gdn.encodeLazyVerifyPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = qkvz,
        .x_in = x_in,
        .w_ab = w_ab,
        .state_in = state_in,
        .prev_pk = prev_pk,
        .prev_pv = prev_pv,
        .prev_pg = prev_pg,
        .prev_conv_in = prev_ci,
        .prev_acc = prev_acc,
        .prev_path = prev_path,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .z_buf = qkvz,
        .norm_w = norm_w,
        .req_table = rt_t,
        .state_out = state_out,
        .cur_pk = cur_pk,
        .cur_pv = cur_pv,
        .cur_pg = cur_pg,
        .cur_conv_in = cur_ci,
        .x_rot = x_rot,
        .requests = &requests,
        .verify_shape = .linear,
    });
    enc.memoryBarrierBuffers();
    _ = try gdn.encodeLazyVerifyPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
        .qkv = qkvz,
        .x_in = x_in,
        .w_ab = w_ab,
        .state_in = state_in,
        .prev_pk = prev_pk,
        .prev_pv = prev_pv,
        .prev_pg = prev_pg,
        .prev_conv_in = prev_ci,
        .prev_acc = prev_acc,
        .prev_path = prev_path,
        .conv_w = conv_w,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .z_buf = qkvz,
        .norm_w = norm_w,
        .req_table = rt_t,
        .state_out = state_out,
        .cur_pk = cur_pk,
        .cur_pv = cur_pv,
        .cur_pg = cur_pg,
        .cur_conv_in = cur_ci,
        .xq = xq,
        .xs = xs,
        .requests = &requests,
        .verify_shape = .linear,
    });
    enc.end();
    _ = try cb.commitAndWait();

    // Verify Pattern A (req 1 row 0) and Pattern B (req 1 row 1) actually produce distinct gate values
    // in `cur_pg` (proving the 1-ULP bf16 rounding flip changes both `g` and `beta`).
    const p1_pg = cur_pg.hostSlice(f32).?[1 * tl * HV * 2 .. 1 * tl * HV * 2 + 2 * HV * 2];
    try std.testing.expect(@as(u32, @bitCast(p1_pg[0])) != @as(u32, @bitCast(p1_pg[HV * 2 + 0])));
    try std.testing.expect(@as(u32, @bitCast(p1_pg[1])) != @as(u32, @bitCast(p1_pg[HV * 2 + 1])));

    var solo_arena = try ctx.createArena(64 * 1024 * 1024);
    defer solo_arena.deinit();
    for (requests) |r| {
        const p: usize = r.place;
        const row0: usize = r.row0;
        const rows: usize = r.rows;
        try solo_arena.reset();
        var ref = try runSoloVerifyReference(
            gpa,
            &ctx,
            &solo_arena,
            state_in.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS],
            prev_pk.hostSlice(u16).?[p * tl * HK * DK .. (p + 1) * tl * HK * DK],
            prev_pv.hostSlice(u16).?[p * tl * HV * DV .. (p + 1) * tl * HV * DV],
            prev_pg.hostSlice(f32).?[p * tl * HV * 2 .. (p + 1) * tl * HV * 2],
            prev_ci.hostSlice(u16).?[p * (3 + tl) * C_DIM .. (p + 1) * (3 + tl) * C_DIM],
            tl,
            0,
            prev_path.hostSlice(i32).?[p * tl .. (p + 1) * tl],
            qkvz.hostSlice(u16).?[row0 * QKVZ_STRIDE .. (row0 + rows) * QKVZ_STRIDE],
            QKVZ_STRIDE,
            x_in.hostSlice(u16).?[row0 * K_DIM .. (row0 + rows) * K_DIM],
            qkvz.hostSlice(u16).?[row0 * QKVZ_STRIDE .. (row0 + rows) * QKVZ_STRIDE],
            gdn.graphs.SUPPORTED_Z_OFF,
            QKVZ_STRIDE,
            rows,
            w_ab,
            conv_w,
            a_log,
            dt_bias,
            q_scale,
            k_scale,
            norm_w,
        );
        defer ref.deinit(gpa);

        try expectSliceBitsEq(f32, cur_pg.hostSlice(f32).?[p * tl * HV * 2 .. p * tl * HV * 2 + rows * HV * 2], ref.pg, "ab_cancel.cur_pg");
        try expectSliceBitsEq(u16, cur_pk.hostSlice(u16).?[p * tl * HK * DK .. p * tl * HK * DK + rows * HK * DK], ref.pk_bf16, "ab_cancel.cur_pk");
        try expectSliceBitsEq(u16, cur_pv.hostSlice(u16).?[p * tl * HV * DV .. p * tl * HV * DV + rows * HV * DV], ref.pv_bf16, "ab_cancel.cur_pv");
        try expectSliceBitsEq(u16, state_out.hostSlice(u16).?[p * STATE_ELEMS .. (p + 1) * STATE_ELEMS], ref.committed_state.hostSlice(u16).?, "ab_cancel.state_out");
        try expectSliceBitsEq(u16, x_rot.hostSlice(u16).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.x_rot, "ab_cancel.x_rot");
        try expectSliceBitsEq(i8, xq.hostSlice(i8).?[row0 * ROW_DIM .. (row0 + rows) * ROW_DIM], ref.xq, "ab_cancel.xq");
        for (0..FWHT_BLKS) |blk| {
            try expectSliceBitsEq(f32, xs.hostSlice(f32).?[blk * m_tot + row0 .. blk * m_tot + row0 + rows], ref.xs[blk * rows .. (blk + 1) * rows], "ab_cancel.xs");
        }
    }
}

// ============================================================================
// PairedGate for Box M5 Ultra (runs only under `gpu-gdn-lazy-verify-paired:`)
// ============================================================================

const RaceShape = struct {
    label: []const u8,
    n_requests: usize,
    tl: usize,
};

const RACES = [_]RaceShape{
    .{ .label = "lazy_v1_1", .n_requests = 1, .tl = 4 },
    .{ .label = "lazy_v1_16", .n_requests = 16, .tl = 4 },
    .{ .label = "lazy_v1_64", .n_requests = 64, .tl = 4 },
    .{ .label = "lazy_v1_256", .n_requests = 256, .tl = 4 },
};

const LazyV1SpeedArm = struct {
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    shape: RaceShape,
    requests: []req_table.Request,
    qkvz: qs.Tensor,
    x_in: qs.Tensor,
    w_ab: qs.Tensor,
    state_in: qs.Tensor,
    state_out: qs.Tensor,
    prev_pk: qs.Tensor,
    prev_pv: qs.Tensor,
    prev_pg: qs.Tensor,
    prev_ci: qs.Tensor,
    prev_acc: qs.Tensor,
    prev_path: qs.Tensor,
    v1_row_map: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    norm_w: qs.Tensor,
    rt_t: qs.Tensor,
    cur_pk: qs.Tensor,
    cur_pv: qs.Tensor,
    cur_pg: qs.Tensor,
    cur_ci: qs.Tensor,
    xq: qs.Tensor,
    xs: qs.Tensor,
    v1_gen_a: ?qmlx.custom_kernel.GeneratedKernel = null,
    v1_pso_a: ?qs.Pipeline = null,
    v1_gen_b: ?qmlx.custom_kernel.GeneratedKernel = null,
    v1_pso_b: ?qs.Pipeline = null,

    fn init(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: RaceShape) !@This() {
        const n = s.n_requests;
        const tl = s.tl;
        const m_tot = n * tl;
        const requests = try allocator.alloc(req_table.Request, n);
        errdefer allocator.free(requests);
        for (0..n) |i| {
            requests[i] = .{ .place = @intCast(i), .row0 = @intCast(i * tl), .rows = @intCast(tl), .pos = @intCast(i) };
        }
        const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(QKVZ_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(K_DIM) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const prev_pk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const prev_pv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const prev_pg = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), 2 }, .float32);
        const prev_ci = try arena.allocTensor(&.{ @intCast(n), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const prev_acc = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const prev_path = try arena.allocTensor(&.{ @intCast(n), @intCast(tl) }, .int32);
        const v1_row_map = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(n), @intCast(req_table.WORDS) }, .uint32);
        const cur_pk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const cur_pv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const cur_pg = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), 2 }, .float32);
        const cur_ci = try arena.allocTensor(&.{ @intCast(n), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const xq = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
        const xs = try arena.allocTensor(&.{ @intCast(FWHT_BLKS), @intCast(m_tot) }, .float32);

        fillBf16Rand(qkvz.hostSlice(u16).?, 9001, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 9002, 0.4);
        fillBf16Rand(w_ab.hostSlice(u16).?, 9003, 0.25);
        fillBf16Rand(state_in.hostSlice(u16).?, 9004, 0.3);
        fillBf16Rand(prev_pk.hostSlice(u16).?, 9005, 0.4);
        fillBf16Rand(prev_pv.hostSlice(u16).?, 9006, 0.4);
        fillF32Range(prev_pg.hostSlice(f32).?, 9007, 0.2, 0.85);
        fillBf16Rand(prev_ci.hostSlice(u16).?, 9008, 0.5);
        fillBf16Rand(conv_w.hostSlice(u16).?, 9009, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 9010, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 9011, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 9012, 0.5, 1.5);
        try req_table.write(rt_t, requests);
        for (0..n) |i| {
            prev_acc.hostSlice(i32).?[i] = @intCast((i % tl) + 1); // 1..4 cycling
            v1_row_map.hostSlice(i32).?[i] = @intCast(i);
            for (0..tl) |t| prev_path.hostSlice(i32).?[i * tl + t] = @intCast(t);
        }

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .shape = s,
            .requests = requests,
            .qkvz = qkvz,
            .x_in = x_in,
            .w_ab = w_ab,
            .state_in = state_in,
            .state_out = state_out,
            .prev_pk = prev_pk,
            .prev_pv = prev_pv,
            .prev_pg = prev_pg,
            .prev_ci = prev_ci,
            .prev_acc = prev_acc,
            .prev_path = prev_path,
            .v1_row_map = v1_row_map,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .norm_w = norm_w,
            .rt_t = rt_t,
            .cur_pk = cur_pk,
            .cur_pv = cur_pv,
            .cur_pg = cur_pg,
            .cur_ci = cur_ci,
            .xq = xq,
            .xs = xs,
        };
    }

    fn deinit(a: *@This()) void {
        if (a.v1_gen_a) |*g| g.deinit(a.allocator);
        if (a.v1_gen_b) |*g| g.deinit(a.allocator);
        a.allocator.free(a.requests);
    }

    fn compileV1(a: *@This(), comptime tag: []const u8) !struct { gen: qmlx.custom_kernel.GeneratedKernel, pso: qs.Pipeline } {
        const desc: qmlx.custom_kernel.KernelDesc = .{
            .name = "tnx_gdn_verify_1disp_lazy_commit_i8_row_map_v2_" ++ tag,
            .input_names = &.{
                "qkv",            "x_in",    "w_ab",    "state_in",
                "prev_pk",        "prev_pv", "prev_pg", "prev_conv_in",
                "prev_path_lens", "conv_w",  "A_log",   "dt_bias",
                "q_scale",        "k_scale", "norm_w",  "row_map",
            },
            .output_names = &.{ "out_q", "out_s", "pk", "pv", "pg", "conv_in", "committed_state" },
            .source = v1_epilogue_src,
            .header = sign_lut.SIGN_LUT_HEADER ++
                "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n#define OUT_I8 1\n#define LAZY_COMMIT 1\n#define ROW_MAP 1\n#define EPI11_V2 1\n",
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        };
        const eps_bits: u32 = @bitCast(@as(f32, 1e-6));
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "NT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "PrevPT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OutPT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = @intCast(HK) } },
            .{ .name = "HV", .value = .{ .int = @intCast(HV) } },
            .{ .name = "DK", .value = .{ .int = @intCast(DK) } },
            .{ .name = "DV", .value = .{ .int = @intCast(DV) } },
            .{ .name = "C", .value = .{ .int = @intCast(C_DIM) } },
            .{ .name = "TL", .value = .{ .int = @intCast(a.shape.tl) } },
            .{ .name = "QS", .value = .{ .int = @intCast(QKVZ_STRIDE) } },
            .{ .name = "LINEAR", .value = .{ .int = 1 } },
            .{ .name = "Z_OFF", .value = .{ .int = @intCast(C_DIM) } },
            .{ .name = "Z_STRIDE", .value = .{ .int = @intCast(QKVZ_STRIDE) } },
            .{ .name = "EPS_BITS", .value = .{ .int = @as(i32, @bitCast(eps_bits)) } },
            .{ .name = "K", .value = .{ .int = @intCast(K_DIM) } },
            .{ .name = "TG_SG", .value = .{ .int = 8 } },
            .{ .name = "DV_SLICE", .value = .{ .int = 4 } },
        };
        const qs0 = try a.q_scale.reshape(&.{});
        const ks0 = try a.k_scale.reshape(&.{});
        const ins = [_]qs.Tensor{
            a.qkvz,     a.x_in,    a.w_ab,    a.state_in,
            a.prev_pk,  a.prev_pv, a.prev_pg, a.prev_ci,
            a.prev_acc, a.conv_w,  a.a_log,   a.dt_bias,
            qs0,        ks0,       a.norm_w,  a.v1_row_map,
        };
        const outs = [_]qs.Tensor{ a.xq, a.xs, a.cur_pk, a.cur_pv, a.cur_pg, a.cur_ci, a.state_out };
        var gen = try qmlx.custom_kernel.generateSource(a.allocator, desc, &ins, &outs, &targs);
        errdefer gen.deinit(a.allocator);
        const pso = try harness.compileRuntimeMsl(a.ctx, gen.source, gen.fn_name_z, .mlx_safe);
        return .{ .gen = gen, .pso = pso };
    }

    fn makeOldA(a: *@This()) anyerror!void {
        const res = try a.compileV1("a");
        a.v1_gen_a = res.gen;
        a.v1_pso_a = res.pso;
    }

    fn makeOldB(a: *@This()) anyerror!void {
        const res = try a.compileV1("b");
        a.v1_gen_b = res.gen;
        a.v1_pso_b = res.pso;
    }

    fn makeNew(a: *@This()) anyerror!void {
        _ = try gdn.prewarmLazyVerifyPoolQuantFc(a.ctx.dev, &a.ctx.pipelines, .{ .bucket = .tl4 });
    }

    fn runV1(a: *@This(), gen: *const qmlx.custom_kernel.GeneratedKernel, pso: qs.Pipeline, batch: usize) !void {
        const qs0 = try a.q_scale.reshape(&.{});
        const ks0 = try a.k_scale.reshape(&.{});
        const ins = [_]qs.Tensor{
            a.qkvz,     a.x_in,    a.w_ab,    a.state_in,
            a.prev_pk,  a.prev_pv, a.prev_pg, a.prev_ci,
            a.prev_acc, a.conv_w,  a.a_log,   a.dt_bias,
            qs0,        ks0,       a.norm_w,  a.v1_row_map,
        };
        const outs = [_]qs.Tensor{ a.xq, a.xs, a.cur_pk, a.cur_pv, a.cur_pg, a.cur_ci, a.state_out };
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            try qmlx.custom_kernel.dispatchPsoRw(
                a.ctx.dev,
                &a.ctx.pipelines,
                &enc,
                pso,
                gen.shape_infos,
                &ins,
                &outs,
                .{ 32, @intCast(8 * (HV / 2)), @intCast(a.shape.n_requests) },
                .{ 32, 8, 1 },
                null,
            );
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(a: *@This(), batch: usize) anyerror!void {
        return a.runV1(&a.v1_gen_a.?, a.v1_pso_a.?, batch);
    }

    fn runOldB(a: *@This(), batch: usize) anyerror!void {
        return a.runV1(&a.v1_gen_b.?, a.v1_pso_b.?, batch);
    }

    fn runNew(a: *@This(), batch: usize) anyerror!void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |i| {
            if (i > 0) enc.memoryBarrierBuffers();
            _ = try gdn.encodeLazyVerifyPoolQuantFc(a.ctx.dev, &a.ctx.pipelines, &enc, .{
                .qkv = a.qkvz,
                .x_in = a.x_in,
                .w_ab = a.w_ab,
                .state_in = a.state_in,
                .prev_pk = a.prev_pk,
                .prev_pv = a.prev_pv,
                .prev_pg = a.prev_pg,
                .prev_conv_in = a.prev_ci,
                .prev_acc = a.prev_acc,
                .prev_path = a.prev_path,
                .conv_w = a.conv_w,
                .a_log = a.a_log,
                .dt_bias = a.dt_bias,
                .q_scale = a.q_scale,
                .k_scale = a.k_scale,
                .z_buf = a.qkvz,
                .norm_w = a.norm_w,
                .req_table = a.rt_t,
                .state_out = a.state_out,
                .cur_pk = a.cur_pk,
                .cur_pv = a.cur_pv,
                .cur_pg = a.cur_pg,
                .cur_conv_in = a.cur_ci,
                .xq = a.xq,
                .xs = a.xs,
                .requests = a.requests,
                .verify_shape = .linear,
                .linear_prev_path = true,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-gdn-lazy-verify-paired: pooled lazy verify vs verbatim v1 EPI_MODE 11 (EPI11_V2)" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024 * 1024);
    defer arena.deinit();

    const s = try harness.pairedCase(RaceShape, &RACES);
    var arm = try LazyV1SpeedArm.init(gpa, &ctx, &arena, s);
    defer arm.deinit();

    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 10_000_000.0, .max_noise_retries = 0 };
    var gate: mb.PairedGate = .{};
    try gate.build(&arm, &.{
        .{ .name = "v1", .make = LazyV1SpeedArm.makeOldA },
        .{ .name = "copy", .make = LazyV1SpeedArm.makeOldB },
        .{ .name = "v2", .make = LazyV1SpeedArm.makeNew },
    });
    _ = try gate.time(gpa, .control, s.label, &arm, LazyV1SpeedArm.runOldA, LazyV1SpeedArm.runOldB, &.{}, cfg);
    _ = try gate.time(gpa, .pair, s.label, &arm, LazyV1SpeedArm.runOldA, LazyV1SpeedArm.runNew, &.{}, cfg);
    try gate.finish(1, "gdn_lazy_verify_pr2");
    try harness.doneSpeedGate();
    speed_done = true;
}
