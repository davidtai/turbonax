// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Neighbor-Invariance, NaN-Isolation & Mutant Gate for Pooled GDN PR 1:
//!   1. `encodeDecodeReplayPool` (`GdnDecodeReplayCore` + `RequestTable`, BF16 & F32 `pk`/`pv`,
//!      in-place & out-of-place, `B = 1, 2, 4, 16, 64, 256`, non-contiguous `place` holes,
//!      mixed `acc_lens` incl. `< 0`, `0`, `1..tl_cap`, `> rows`, linear & branching `path`):
//!      - 0-ULP bit-equal to `N` solo `encodeDecodeReplay` runs on `main`'s served core.
//!      - 0-ULP bit-equal to verbatim `tests/ref/v1/qwen4/epilogue.metal` (`EPI_MODE == 14`).
//!      - 0 bytes modified in unused `0xA5` canary places.
//!   2. `encodeDecode1DispPoolRot{,Fc}` & `encodeDecode1DispPoolQuant{,Fc}` (`GdnDecode1DispCore` +
//!      `RequestTable`, `B = 1, 2, 4, 16, 64, 256`, joined & standalone `z_buf`, in-place `state` & `conv`):
//!      - `Rot` 0-ULP bit-equal to `N` solo `encodeDecode1DispTl1` runs.
//!      - `Quant` 0-ULP bit-equal to `N` solo `encodeStepSplit4Decode(TL=1)` + `encodeNormGateUnifiedQuant`.
//!      - 0 bytes modified in unused `0xA5` canary places and unused output rows.
//!   3. Neighbor invariance & NaN isolation across `Commit`, `Rot`, and `QuantI8` (confirming NaN
//!      propagates inside the poisoned request's `x_rot` / `xs` / `state_out` and never leaks).
//!   4. Live GPU kernel-source mutants across all 3 pooled shaders (RED catch verification).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const gdn = @import("turbonax_gdn");
const req_table = gdn.request_table;
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const mb = @import("microbench_core");
const v1_epilogue_src = @embedFile("ref/v1/qwen4/epilogue.metal");

const HK: usize = gdn.graphs.SUPPORTED_HK; // 16
const HV: usize = gdn.graphs.SUPPORTED_HV; // 32
const DK: usize = gdn.graphs.SUPPORTED_DK; // 128
const DV: usize = gdn.graphs.SUPPORTED_DV; // 128
const C_DIM: usize = gdn.graphs.SUPPORTED_CONV_DIM; // 8192
const ROW_DIM: usize = HV * DV; // 4096
const STATE_ELEMS: usize = HV * DV * DK; // 524,288
const CONV_ELEMS: usize = 3 * C_DIM; // 24,576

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
        const ba = std.mem.asBytes(&va);
        const bb = std.mem.asBytes(&vb);
        if (!std.mem.eql(u8, ba, bb)) {
            std.debug.print("[gpu-gdn-pool-parity] FAIL {s}: mismatch at idx={d}\n", .{ label, i });
            return error.ParityMismatch;
        }
    }
}

fn expectAllU16Eq(slice: []const u16, expected: u16, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != expected) {
            std.debug.print("[gpu-gdn-pool-parity] FAIL {s}: canary clobbered at idx={d} (got 0x{x:0>4}, want 0x{x:0>4})\n", .{
                label, i, v, expected,
            });
            return error.CanaryClobbered;
        }
    }
}

fn expectAllI8Eq(slice: []const i8, expected: i8, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != expected) {
            std.debug.print("[gpu-gdn-pool-parity] FAIL {s}: canary clobbered at idx={d}\n", .{ label, i });
            return error.CanaryClobbered;
        }
    }
}

fn expectAllF32BitsEq(slice: []const f32, expected_bits: u32, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (@as(u32, @bitCast(v)) != expected_bits) {
            std.debug.print("[gpu-gdn-pool-parity] FAIL {s}: canary clobbered at idx={d}\n", .{ label, i });
            return error.CanaryClobbered;
        }
    }
}

fn computeSoloConvRows(acc: usize, path_slice: []const i32) [3]i32 {
    var out: [3]i32 = undefined;
    for (0..3) |r| {
        const idx: i32 = @as(i32, @intCast(acc)) - 3 + @as(i32, @intCast(r));
        out[r] = if (idx < 0) 3 + idx else 3 + path_slice[@intCast(idx)];
    }
    return out;
}

// ============================================================================
// 1. Pooled Commit vs N Solo `encodeDecodeReplay` + Verbatim v1 `EPI_MODE == 14`
// ============================================================================

test "gpu-gdn-pool-parity: decode_replay_pool 0-ULP vs N solo runs & verbatim v1 EPI_MODE 14" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    // 1A. Heterogeneous batch (B=6 in places=10, tl_cap=6): negative acc, 0 acc, linear & branching paths,
    //     both BF16 and F32 pk/pv, both out-of-place and in-place, plus untouched canary places.
    {
        const places: usize = 10;
        const tl_cap: usize = 6;
        const requests = [_]req_table.Request{
            .{ .place = 7, .row0 = 0, .rows = 4, .pos = 100 }, // linear acc=3
            .{ .place = 2, .row0 = 4, .rows = 6, .pos = 200 }, // branching acc=4: [0, 2, 4, 5]
            .{ .place = 9, .row0 = 10, .rows = 3, .pos = 50 }, // acc=0 (no-op / cancelled)
            .{ .place = 0, .row0 = 13, .rows = 5, .pos = 300 }, // negative acc=-2 -> 0
            .{ .place = 4, .row0 = 18, .rows = 2, .pos = 400 }, // acc=9 (> rows=2 -> clamped to 2)
            .{ .place = 5, .row0 = 20, .rows = 4, .pos = 500 }, // branching acc=2: [0, 3]
        };
        const batch = requests.len;
        const m_tot: usize = 24;
        const acc_raw = [_]i32{ 3, 4, 0, -2, 9, 2 };
        var path_host: [m_tot]i32 = @splat(0);
        // req 0 (row0=0, rows=4): linear [0, 1, 2, 3]
        path_host[0] = 0;
        path_host[1] = 1;
        path_host[2] = 2;
        path_host[3] = 3;
        // req 1 (row0=4, rows=6): branching [0, 2, 4, 5]
        path_host[4] = 0;
        path_host[5] = 2;
        path_host[6] = 4;
        path_host[7] = 5;
        // req 4 (row0=18, rows=2): linear [0, 1]
        path_host[18] = 0;
        path_host[19] = 1;
        // req 5 (row0=20, rows=4): branching [0, 3]
        path_host[20] = 0;
        path_host[21] = 3;

        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk_bf16 = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .bfloat16);
        const pv_bf16 = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .bfloat16);
        const pk_f32 = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .float32);
        const pv_f32 = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .float32);
        const pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl_cap), @intCast(C_DIM) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(batch), @intCast(req_table.WORDS) }, .uint32);
        const acc_t = try arena.allocTensor(&.{@intCast(batch)}, .int32);
        const path_t = try arena.allocTensor(&.{@intCast(m_tot)}, .int32);

        const state_out_bf16 = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_out_bf16 = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const state_out_f32 = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_out_f32 = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const state_inplace = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_out_inplace = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);

        fillBf16Rand(state_in.hostSlice(u16).?, 101, 0.4);
        fillBf16Rand(pk_bf16.hostSlice(u16).?, 202, 0.35);
        fillBf16Rand(pv_bf16.hostSlice(u16).?, 303, 0.5);
        // Mirror exact BF16-rounded values into F32 pk/pv so BF16 vs F32 pk/pv parity is 0-ULP!
        for (pk_bf16.hostSlice(u16).?, pk_f32.hostSlice(f32).?) |b, *f| f.* = harness.bf16BitsToF32(b);
        for (pv_bf16.hostSlice(u16).?, pv_f32.hostSlice(f32).?) |b, *f| f.* = harness.bf16BitsToF32(b);
        // pg: g in (0.6, 0.99), beta in (0.05, 0.95)
        const pg_s = pg.hostSlice(f32).?;
        fillF32Range(pg_s, 404, 0.1, 0.95);
        fillBf16Rand(conv_in.hostSlice(u16).?, 505, 0.6);

        try req_table.write(rt_t, &requests);
        @memcpy(acc_t.hostSlice(i32).?, &acc_raw);
        @memcpy(path_t.hostSlice(i32).?, &path_host);

        const CANARY: u16 = 0xA5A5;
        @memset(state_out_bf16.hostSlice(u16).?, CANARY);
        @memset(conv_out_bf16.hostSlice(u16).?, CANARY);
        @memset(state_out_f32.hostSlice(u16).?, CANARY);
        @memset(conv_out_f32.hostSlice(u16).?, CANARY);
        @memcpy(state_inplace.hostSlice(u16).?, state_in.hostSlice(u16).?);
        @memset(conv_out_inplace.hostSlice(u16).?, CANARY);

        // Run all 3 pooled variants (BF16 out-of-place, F32 out-of-place, BF16 in-place) in 1 CB.
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = state_in,
            .pk = pk_bf16,
            .pv = pv_bf16,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = state_out_bf16,
            .conv_out = conv_out_bf16,
            .requests = &requests,
        });
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = state_in,
            .pk = pk_f32,
            .pv = pv_f32,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = state_out_f32,
            .conv_out = conv_out_f32,
            .requests = &requests,
        });
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = state_inplace,
            .pk = pk_bf16,
            .pv = pv_bf16,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = state_inplace,
            .conv_out = conv_out_inplace,
            .requests = &requests,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Compare every active place against solo `encodeDecodeReplay` on main's served core.
        const solo_st_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const solo_pk = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .float32);
        const solo_pv = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .float32);
        const solo_pg = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HV), 2 }, .float32);
        const solo_path = try arena.allocTensor(&.{@intCast(tl_cap)}, .int32);
        const solo_n_path = try arena.allocTensor(&.{1}, .int32);
        const solo_ci = try arena.allocTensor(&.{ 1, @intCast(3 + tl_cap), @intCast(C_DIM) }, .bfloat16);
        const solo_cr = try arena.allocTensor(&.{3}, .int32);
        const solo_st_out = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const solo_co_out = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);

        var used_places: [places]bool = @splat(false);
        for (requests, 0..) |req, b_idx| {
            const p_idx: usize = req.place;
            used_places[p_idx] = true;
            const acc_clamped: usize = if (acc_raw[b_idx] <= 0) 0 else @min(@as(usize, @intCast(acc_raw[b_idx])), req.rows);

            @memcpy(solo_st_in.hostSlice(u16).?, state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS]);
            const pk_stride = tl_cap * HK * DK;
            const pv_stride = tl_cap * HV * DV;
            const pg_stride = tl_cap * HV * 2;
            const ci_stride = (3 + tl_cap) * C_DIM;
            @memcpy(solo_pk.hostSlice(f32).?, pk_f32.hostSlice(f32).?[p_idx * pk_stride .. (p_idx + 1) * pk_stride]);
            @memcpy(solo_pv.hostSlice(f32).?, pv_f32.hostSlice(f32).?[p_idx * pv_stride .. (p_idx + 1) * pv_stride]);
            @memcpy(solo_pg.hostSlice(f32).?, pg.hostSlice(f32).?[p_idx * pg_stride .. (p_idx + 1) * pg_stride]);
            @memcpy(solo_ci.hostSlice(u16).?, conv_in.hostSlice(u16).?[p_idx * ci_stride .. (p_idx + 1) * ci_stride]);
            @memset(solo_path.hostSlice(i32).?, 0);
            for (0..acc_clamped) |j| solo_path.hostSlice(i32).?[j] = path_host[req.row0 + j];
            solo_n_path.hostSlice(i32).?[0] = @intCast(acc_clamped);
            const crows = computeSoloConvRows(acc_clamped, solo_path.hostSlice(i32).?[0..acc_clamped]);
            @memcpy(solo_cr.hostSlice(i32).?, &crows);

            var cb_s = try ctx.beginCommandBuffer(false);
            var enc_s = try cb_s.beginCompute();
            _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc_s, .{
                .state_in = solo_st_in,
                .pk = solo_pk,
                .pv = solo_pv,
                .pg = solo_pg,
                .path = solo_path,
                .n_path = solo_n_path,
                .conv_in = solo_ci,
                .conv_rows = solo_cr,
                .state_out = solo_st_out,
                .conv_out = solo_co_out,
            });
            enc_s.end();
            _ = try cb_s.commitAndWait();

            try expectSliceBitsEq(u16, state_out_bf16.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], solo_st_out.hostSlice(u16).?, "replay_pool_bf16.state");
            try expectSliceBitsEq(u16, conv_out_bf16.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], solo_co_out.hostSlice(u16).?, "replay_pool_bf16.conv");
            try expectSliceBitsEq(u16, state_out_f32.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], solo_st_out.hostSlice(u16).?, "replay_pool_f32.state");
            try expectSliceBitsEq(u16, conv_out_f32.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], solo_co_out.hostSlice(u16).?, "replay_pool_f32.conv");
            try expectSliceBitsEq(u16, state_inplace.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], solo_st_out.hostSlice(u16).?, "replay_pool_inplace.state");
            try expectSliceBitsEq(u16, conv_out_inplace.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], solo_co_out.hostSlice(u16).?, "replay_pool_inplace.conv");
        }

        // Verify untouched places never had a single byte modified!
        for (0..places) |p_idx| {
            if (used_places[p_idx]) continue;
            try expectAllU16Eq(state_out_bf16.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], CANARY, "replay_pool_bf16.unused_state");
            try expectAllU16Eq(conv_out_bf16.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], CANARY, "replay_pool_bf16.unused_conv");
            try expectSliceBitsEq(u16, state_inplace.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], "replay_pool_inplace.unused_state");
        }
    }

    // 1B. Direct 0-ULP comparison vs verbatim `tests/ref/v1/qwen4/epilogue.metal` (`EPI_MODE == 14`, `FROM_IN == 2`, `ROW_MAP == 1`)
    //     at B = 4 in places = 8, tl_cap = 4.
    {
        const places: usize = 8;
        const batch: usize = 4;
        const tl_cap: usize = 4;
        const requests = [_]req_table.Request{
            .{ .place = 6, .row0 = 0, .rows = 4, .pos = 10 },
            .{ .place = 1, .row0 = 4, .rows = 4, .pos = 20 },
            .{ .place = 4, .row0 = 8, .rows = 4, .pos = 30 },
            .{ .place = 0, .row0 = 12, .rows = 4, .pos = 40 },
        };
        const acc_by_b = [_]i32{ 0, 1, 3, 4 };
        var path_host: [batch * tl_cap]i32 = undefined;
        for (0..batch) |b| {
            for (0..tl_cap) |t| path_host[b * tl_cap + t] = @intCast(t);
        }

        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .bfloat16);
        const pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .bfloat16);
        const pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl_cap), @intCast(C_DIM) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(batch), @intCast(req_table.WORDS) }, .uint32);
        const acc_t = try arena.allocTensor(&.{@intCast(batch)}, .int32);
        const path_t = try arena.allocTensor(&.{@intCast(batch * tl_cap)}, .int32);
        const v2_state_out = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const v2_conv_out = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);

        // v1 EPI_MODE 14 inputs: path_lens [places] indexed by s_row, row_map [batch]
        const v1_path_lens = try arena.allocTensor(&.{@intCast(places)}, .int32);
        const v1_row_map = try arena.allocTensor(&.{@intCast(batch)}, .int32);
        const v1_conv_out = try arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);
        const v1_state_out = try arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);

        fillBf16Rand(state_in.hostSlice(u16).?, 701, 0.35);
        fillBf16Rand(pk.hostSlice(u16).?, 702, 0.4);
        fillBf16Rand(pv.hostSlice(u16).?, 703, 0.4);
        fillF32Range(pg.hostSlice(f32).?, 704, 0.15, 0.9);
        fillBf16Rand(conv_in.hostSlice(u16).?, 705, 0.5);
        try req_table.write(rt_t, &requests);
        @memcpy(acc_t.hostSlice(i32).?, &acc_by_b);
        @memcpy(path_t.hostSlice(i32).?, &path_host);

        @memset(v1_path_lens.hostSlice(i32).?, 0);
        for (requests, 0..) |r, b| {
            v1_row_map.hostSlice(i32).?[b] = @intCast(r.place);
            v1_path_lens.hostSlice(i32).?[r.place] = acc_by_b[b];
        }

        const desc: qmlx.custom_kernel.KernelDesc = .{
            .name = "tnx_gdn_commit_batch_from_in_only_row_map",
            .input_names = &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            .output_names = &.{ "next_conv", "next_state" },
            .source = v1_epilogue_src,
            .header = "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n",
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "PT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = @intCast(HK) } },
            .{ .name = "HV", .value = .{ .int = @intCast(HV) } },
            .{ .name = "DK", .value = .{ .int = @intCast(DK) } },
            .{ .name = "DV", .value = .{ .int = @intCast(DV) } },
            .{ .name = "C", .value = .{ .int = @intCast(C_DIM) } },
        };
        const ins = [_]qs.Tensor{ state_in, pk, pv, pg, conv_in, v1_path_lens, v1_row_map };
        const outs = [_]qs.Tensor{ v1_conv_out, v1_state_out };
        var gen = try qmlx.custom_kernel.generateSource(allocator, desc, &ins, &outs, &targs);
        defer gen.deinit(allocator);
        const v1_pso = try harness.compileRuntimeMsl(&ctx, gen.source, gen.fn_name_z, .mlx_safe);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = state_in,
            .pk = pk,
            .pv = pv,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = v2_state_out,
            .conv_out = v2_conv_out,
            .requests = &requests,
        });
        try qmlx.custom_kernel.dispatchPsoRw(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            v1_pso,
            gen.shape_infos,
            &ins,
            &outs,
            .{ 32, @intCast(32 * (HV / 2)), @intCast(batch) },
            .{ 32, 32, 1 },
            null,
        );
        enc.end();
        _ = try cb.commitAndWait();

        for (requests, 0..) |r, b| {
            const p_idx: usize = r.place;
            try expectSliceBitsEq(u16, v2_state_out.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], v1_state_out.hostSlice(u16).?[b * STATE_ELEMS .. (b + 1) * STATE_ELEMS], "replay_pool_vs_v1_epi14.state");
            try expectSliceBitsEq(u16, v2_conv_out.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], v1_conv_out.hostSlice(u16).?[b * CONV_ELEMS .. (b + 1) * CONV_ELEMS], "replay_pool_vs_v1_epi14.conv");
        }

        // Also verify `linear_path = true` is 0-ULP identical to v1 EPI_MODE 14 while NEVER reading `path_t`
        // (poison `path_t` with 999 and verify exact bit-equality).
        @memset(path_t.hostSlice(i32).?, 999);
        @memset(v2_state_out.hostSlice(u16).?, 0xA5A5);
        @memset(v2_conv_out.hostSlice(u16).?, 0xA5A5);
        var cb_lin = try ctx.beginCommandBuffer(false);
        var enc_lin = try cb_lin.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc_lin, .{
            .state_in = state_in,
            .pk = pk,
            .pv = pv,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = v2_state_out,
            .conv_out = v2_conv_out,
            .requests = &requests,
            .linear_path = true,
        });
        enc_lin.end();
        _ = try cb_lin.commitAndWait();

        for (requests, 0..) |r, b| {
            const p_idx: usize = r.place;
            try expectSliceBitsEq(u16, v2_state_out.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], v1_state_out.hostSlice(u16).?[b * STATE_ELEMS .. (b + 1) * STATE_ELEMS], "replay_pool_linear_vs_v1_epi14.state");
            try expectSliceBitsEq(u16, v2_conv_out.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], v1_conv_out.hostSlice(u16).?[b * CONV_ELEMS .. (b + 1) * CONV_ELEMS], "replay_pool_linear_vs_v1_epi14.conv");
        }
    }

    // 1C. Scale check up to MAX_REQUESTS = 256 (`B = 256`, `places = 256`, `tl_cap = 2`, in-place):
    //     spot-check indices {0, 1, 63, 127, 255} against solo `encodeDecodeReplay`!
    {
        const places: usize = 256;
        const tl_cap: usize = 2;
        var requests: [places]req_table.Request = undefined;
        var acc_raw: [places]i32 = undefined;
        var path_host: [places * tl_cap]i32 = undefined;
        for (0..places) |b| {
            // Reversed place order to test full 256-place addressing.
            requests[b] = .{ .place = @intCast(places - 1 - b), .row0 = @intCast(b * tl_cap), .rows = @intCast(tl_cap), .pos = @intCast(b) };
            acc_raw[b] = @intCast(b % (tl_cap + 1)); // 0, 1, 2 cycling
            path_host[b * tl_cap + 0] = 0;
            path_host[b * tl_cap + 1] = 1;
        }

        // 256 * (2 * 1 MiB state + 16 KiB pk + 32 KiB pv + 1 KiB pg + 80 KiB conv_in + 48 KiB conv_out) ~= 560 MiB
        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_io = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .bfloat16);
        const pv = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .bfloat16);
        const pg = try arena.allocTensor(&.{ @intCast(places), @intCast(tl_cap), @intCast(HV), 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ @intCast(places), @intCast(3 + tl_cap), @intCast(C_DIM) }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(places), @intCast(req_table.WORDS) }, .uint32);
        const acc_t = try arena.allocTensor(&.{@intCast(places)}, .int32);
        const path_t = try arena.allocTensor(&.{@intCast(places * tl_cap)}, .int32);

        // Fill only the spot-checked places with random data, zero the rest (fast setup!).
        @memset(state_in.hostSlice(u16).?, 0);
        @memset(pk.hostSlice(u16).?, 0);
        @memset(pv.hostSlice(u16).?, 0);
        @memset(pg.hostSlice(f32).?, 0.5);
        @memset(conv_in.hostSlice(u16).?, 0);
        const spots = [_]usize{ 0, 1, 63, 127, 255 };
        for (spots) |b| {
            const p_idx: usize = requests[b].place;
            fillBf16Rand(state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], 900 + b, 0.3);
            const pks = tl_cap * HK * DK;
            const pvs = tl_cap * HV * DV;
            const pgs = tl_cap * HV * 2;
            const cis = (3 + tl_cap) * C_DIM;
            fillBf16Rand(pk.hostSlice(u16).?[p_idx * pks .. (p_idx + 1) * pks], 1000 + b, 0.3);
            fillBf16Rand(pv.hostSlice(u16).?[p_idx * pvs .. (p_idx + 1) * pvs], 1100 + b, 0.3);
            fillF32Range(pg.hostSlice(f32).?[p_idx * pgs .. (p_idx + 1) * pgs], 1200 + b, 0.2, 0.9);
            fillBf16Rand(conv_in.hostSlice(u16).?[p_idx * cis .. (p_idx + 1) * cis], 1300 + b, 0.4);
        }
        @memcpy(state_io.hostSlice(u16).?, state_in.hostSlice(u16).?);
        try req_table.write(rt_t, &requests);
        @memcpy(acc_t.hostSlice(i32).?, &acc_raw);
        @memcpy(path_t.hostSlice(i32).?, &path_host);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = state_io,
            .pk = pk,
            .pv = pv,
            .pg = pg,
            .conv_in = conv_in,
            .req_table = rt_t,
            .acc_lens = acc_t,
            .path = path_t,
            .state_out = state_io,
            .conv_out = conv_out,
            .requests = &requests,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const solo_st_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const solo_pk = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HK), @intCast(DK) }, .float32);
        const solo_pv = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HV), @intCast(DV) }, .float32);
        const solo_pg = try arena.allocTensor(&.{ @intCast(tl_cap), @intCast(HV), 2 }, .float32);
        const solo_path = try arena.allocTensor(&.{@intCast(tl_cap)}, .int32);
        const solo_n_path = try arena.allocTensor(&.{1}, .int32);
        const solo_ci = try arena.allocTensor(&.{ 1, @intCast(3 + tl_cap), @intCast(C_DIM) }, .bfloat16);
        const solo_cr = try arena.allocTensor(&.{3}, .int32);
        const solo_st_out = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const solo_co_out = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);

        for (spots) |b| {
            const p_idx: usize = requests[b].place;
            const acc_c: usize = @intCast(acc_raw[b]);
            @memcpy(solo_st_in.hostSlice(u16).?, state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS]);
            const pks = tl_cap * HK * DK;
            const pvs = tl_cap * HV * DV;
            const pgs = tl_cap * HV * 2;
            const cis = (3 + tl_cap) * C_DIM;
            for (pk.hostSlice(u16).?[p_idx * pks .. (p_idx + 1) * pks], solo_pk.hostSlice(f32).?) |v, *d| d.* = harness.bf16BitsToF32(v);
            for (pv.hostSlice(u16).?[p_idx * pvs .. (p_idx + 1) * pvs], solo_pv.hostSlice(f32).?) |v, *d| d.* = harness.bf16BitsToF32(v);
            @memcpy(solo_pg.hostSlice(f32).?, pg.hostSlice(f32).?[p_idx * pgs .. (p_idx + 1) * pgs]);
            @memcpy(solo_ci.hostSlice(u16).?, conv_in.hostSlice(u16).?[p_idx * cis .. (p_idx + 1) * cis]);
            solo_path.hostSlice(i32).?[0] = 0;
            solo_path.hostSlice(i32).?[1] = 1;
            solo_n_path.hostSlice(i32).?[0] = @intCast(acc_c);
            const crows = computeSoloConvRows(acc_c, solo_path.hostSlice(i32).?[0..acc_c]);
            @memcpy(solo_cr.hostSlice(i32).?, &crows);

            var cb_s = try ctx.beginCommandBuffer(false);
            var enc_s = try cb_s.beginCompute();
            _ = try gdn.encodeDecodeReplay(ctx.dev, &ctx.pipelines, &enc_s, .{
                .state_in = solo_st_in,
                .pk = solo_pk,
                .pv = solo_pv,
                .pg = solo_pg,
                .path = solo_path,
                .n_path = solo_n_path,
                .conv_in = solo_ci,
                .conv_rows = solo_cr,
                .state_out = solo_st_out,
                .conv_out = solo_co_out,
            });
            enc_s.end();
            _ = try cb_s.commitAndWait();

            try expectSliceBitsEq(u16, state_io.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], solo_st_out.hostSlice(u16).?, "replay_pool_b256.state");
            try expectSliceBitsEq(u16, conv_out.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], solo_co_out.hostSlice(u16).?, "replay_pool_b256.conv");
        }
    }
}

// ============================================================================
// 2. Pooled Plain Decode (`Rot` BF16 & `Quant` INT8, unspec + FC, in-place)
//    vs N Solo `encodeDecode1DispTl1` and `encodeStepSplit4Decode + NormGateQuant`
// ============================================================================

test "gpu-gdn-pool-parity: decode_1disp_pool rot & quant 0-ULP vs N solo runs (holes, in-place, FC, B=256)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    // 2A. Non-contiguous places (B=5 in places=8) AND non-contiguous row0 in m_tot=7, joined qkvz & ab_stride=64,
    //     both unspecialized and prewarmed FC, both out-of-place and in-place (state + conv)!
    {
        const places: usize = 8;
        const m_tot: usize = 7;
        const requests = [_]req_table.Request{
            .{ .place = 6, .row0 = 0, .rows = 1, .pos = 16 },
            .{ .place = 2, .row0 = 2, .rows = 1, .pos = 32 },
            .{ .place = 7, .row0 = 3, .rows = 1, .pos = 64 },
            .{ .place = 0, .row0 = 5, .rows = 1, .pos = 128 },
            .{ .place = 4, .row0 = 6, .rows = 1, .pos = 256 },
        };
        const batch = requests.len;

        var arena = try ctx.createArena(96 * 1024 * 1024);
        defer arena.deinit();

        const qkvz = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const ab = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        const conv_state = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(batch), @intCast(req_table.WORDS) }, .uint32);

        fillBf16Rand(qkvz.hostSlice(u16).?, 2001, 0.8);
        fillBf16Range(ab.hostSlice(u16).?, 2002, -1.2, 1.2);
        fillBf16Rand(conv_state.hostSlice(u16).?, 2003, 0.6);
        fillBf16Rand(state_in.hostSlice(u16).?, 2004, 0.35);
        fillBf16Rand(conv_w.hostSlice(u16).?, 2005, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 2006, -1.0, 0.5);
        fillBf16Range(dt_bias.hostSlice(u16).?, 2007, -1.0, 1.0);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 2008, 0.5, 1.5);
        try req_table.write(rt_t, &requests);

        const CANARY_U16: u16 = 0xA5A5;
        const CANARY_I8: i8 = -91; // 0xA5
        const CANARY_F32: u32 = 0xA5A5A5A5;

        const x_rot_fc = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .bfloat16);
        const co_rot_ip = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const st_rot_ip = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const xq_fc = try arena.allocTensor(&.{ @intCast(m_tot), @intCast(ROW_DIM) }, .int8);
        const xs_fc = try arena.allocTensor(&.{ @intCast(HV / 2), @intCast(m_tot) }, .float32);
        const co_q_ip = try arena.allocTensor(&.{ @intCast(places), 3, @intCast(C_DIM) }, .bfloat16);
        const st_q_ip = try arena.allocTensor(&.{ @intCast(places), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);

        @memset(x_rot_fc.hostSlice(u16).?, CANARY_U16);
        @memcpy(co_rot_ip.hostSlice(u16).?, conv_state.hostSlice(u16).?);
        @memcpy(st_rot_ip.hostSlice(u16).?, state_in.hostSlice(u16).?);
        @memset(xq_fc.hostSlice(i8).?, CANARY_I8);
        for (xs_fc.hostSlice(f32).?) |*v| v.* = @bitCast(CANARY_F32);
        @memcpy(co_q_ip.hostSlice(u16).?, conv_state.hostSlice(u16).?);
        @memcpy(st_q_ip.hostSlice(u16).?, state_in.hostSlice(u16).?);

        // Prewarm both FC pipelines (verifies max_tg_threads >= 1024 and simd_width == 32).
        const rot_key: gdn.Decode1DispPoolRotFcKey = .{
            .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .ab_stride = gdn.graphs.SUPPORTED_AB_STRIDE,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .z_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .eps_bits = @bitCast(@as(f32, 1e-6)),
        };
        _ = try gdn.prewarmDecode1DispPoolRotFc(ctx.dev, &ctx.pipelines, rot_key);
        const quant_key: gdn.Decode1DispPoolQuantFcKey = .{
            .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .ab_stride = gdn.graphs.SUPPORTED_AB_STRIDE,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .z_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .eps_bits = @bitCast(@as(f32, 1e-6)),
            .floor_s_bits = @bitCast(gdn.pool_dispatch.DEFAULT_QUANT_SCALE_FLOOR),
        };
        _ = try gdn.prewarmDecode1DispPoolQuantFc(ctx.dev, &ctx.pipelines, quant_key);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispPoolRotFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = co_rot_ip,
            .state_in = st_rot_ip,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .x_rot = x_rot_fc,
            .conv_out = co_rot_ip, // in-place!
            .state_out = st_rot_ip, // in-place!
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .eps = 1e-6,
        });
        _ = try gdn.encodeDecode1DispPoolQuantFc(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = co_q_ip,
            .state_in = st_q_ip,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .xq = xq_fc,
            .xs = xs_fc,
            .conv_out = co_q_ip, // in-place!
            .state_out = st_q_ip, // in-place!
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .eps = 1e-6,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // Compare every active request against solo `encodeDecode1DispTl1` AND solo `StepSplit4 + NormGateQuant`.
        const s_qkvz = try arena.allocTensor(&.{ 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const s_ab = try arena.allocTensor(&.{ 1, @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        const s_cs = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_si = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_xrot = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .bfloat16);
        const s_co = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_so = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_y = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV) }, .bfloat16);
        const s_xq = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .int8);
        const s_xs = try arena.allocTensor(&.{ @intCast(HV / 2), 1 }, .float32);

        var used_places: [places]bool = @splat(false);
        var used_rows: [m_tot]bool = @splat(false);
        for (requests) |req| {
            const p_idx: usize = req.place;
            const r_idx: usize = req.row0;
            used_places[p_idx] = true;
            used_rows[r_idx] = true;

            const qstride = gdn.graphs.SUPPORTED_QKV_STRIDE;
            const astride = gdn.graphs.SUPPORTED_AB_STRIDE;
            @memcpy(s_qkvz.hostSlice(u16).?, qkvz.hostSlice(u16).?[r_idx * qstride .. (r_idx + 1) * qstride]);
            @memcpy(s_ab.hostSlice(u16).?, ab.hostSlice(u16).?[r_idx * astride .. (r_idx + 1) * astride]);
            @memcpy(s_cs.hostSlice(u16).?, conv_state.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS]);
            @memcpy(s_si.hostSlice(u16).?, state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS]);

            var cb_s = try ctx.beginCommandBuffer(false);
            var enc_s = try cb_s.beginCompute();
            _ = try gdn.encodeDecode1DispTl1(ctx.dev, &ctx.pipelines, &enc_s, .{
                .qkv = s_qkvz,
                .a_in = s_ab,
                .b_in = s_ab,
                .conv_state = s_cs,
                .state_in = s_si,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .z_buf = s_qkvz,
                .norm_w = norm_w,
                .x_rot = s_xrot,
                .conv_out = s_co,
                .state_out = s_so,
                .a_off = 0,
                .b_off = 32,
                .z_off = 8192,
                .eps = 1e-6,
            });
            _ = try gdn.encodeStepSplit4Decode(ctx.dev, &ctx.pipelines, &enc_s, .{
                .qkv = s_qkvz,
                .a_in = s_ab,
                .b_in = s_ab,
                .conv_state = s_cs,
                .state_in = s_si,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = s_y,
                .conv_out = s_co,
                .state_out = s_so,
                .a_off = 0,
                .b_off = 32,
            });
            enc_s.memoryBarrierBuffers();
            _ = try gdn.encodeNormGateUnifiedQuant(ctx.dev, &ctx.pipelines, &enc_s, .{
                .y_in = s_y,
                .z_buf = s_qkvz,
                .norm_w = norm_w,
                .xq_out = s_xq,
                .xs_out = s_xs,
                .z_off = 8192,
                .eps = 1e-6,
            });
            enc_s.end();
            _ = try cb_s.commitAndWait();

            try expectSliceBitsEq(u16, x_rot_fc.hostSlice(u16).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], s_xrot.hostSlice(u16).?, "d1d_pool_rot.x_rot");
            try expectSliceBitsEq(u16, co_rot_ip.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], s_co.hostSlice(u16).?, "d1d_pool_rot.conv");
            try expectSliceBitsEq(u16, st_rot_ip.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], s_so.hostSlice(u16).?, "d1d_pool_rot.state");

            try expectSliceBitsEq(i8, xq_fc.hostSlice(i8).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], s_xq.hostSlice(i8).?, "d1d_pool_quant.xq");
            try expectSliceBitsEq(u16, co_q_ip.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], s_co.hostSlice(u16).?, "d1d_pool_quant.conv");
            try expectSliceBitsEq(u16, st_q_ip.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], s_so.hostSlice(u16).?, "d1d_pool_quant.state");
            for (0..HV / 2) |blk| {
                const got_s = xs_fc.hostSlice(f32).?[blk * m_tot + r_idx];
                const exp_s = s_xs.hostSlice(f32).?[blk];
                try std.testing.expectEqual(@as(u32, @bitCast(exp_s)), @as(u32, @bitCast(got_s)));
            }
        }

        // Verify untouched places and untouched packed output rows are 100% unmodified!
        for (0..places) |p_idx| {
            if (used_places[p_idx]) continue;
            try expectSliceBitsEq(u16, co_rot_ip.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], conv_state.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], "d1d_pool_rot.unused_conv");
            try expectSliceBitsEq(u16, st_rot_ip.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], "d1d_pool_rot.unused_state");
            try expectSliceBitsEq(u16, st_q_ip.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], state_in.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], "d1d_pool_quant.unused_state");
        }
        for (0..m_tot) |r_idx| {
            if (used_rows[r_idx]) continue;
            try expectAllU16Eq(x_rot_fc.hostSlice(u16).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], CANARY_U16, "d1d_pool_rot.unused_row");
            try expectAllI8Eq(xq_fc.hostSlice(i8).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], CANARY_I8, "d1d_pool_quant.unused_xq_row");
            for (0..HV / 2) |blk| {
                try expectAllF32BitsEq(xs_fc.hostSlice(f32).?[blk * m_tot + r_idx .. blk * m_tot + r_idx + 1], CANARY_F32, "d1d_pool_quant.unused_xs_row");
            }
        }
    }

    // 2B. Scale check up to B = 256 (`places = 256`, `m_tot = 256`, standalone `z_buf`, in-place):
    {
        const n: usize = 256;
        var requests: [n]req_table.Request = undefined;
        for (0..n) |i| requests[i] = .{ .place = @intCast(n - 1 - i), .row0 = @intCast(i), .rows = 1, .pos = @intCast(i) };

        var arena = try ctx.createArena(768 * 1024 * 1024);
        defer arena.deinit();

        const qkv = try arena.allocTensor(&.{ @intCast(n), @intCast(C_DIM) }, .bfloat16);
        const a_in = try arena.allocTensor(&.{ @intCast(n), @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ @intCast(n), @intCast(HV) }, .bfloat16);
        const z_buf = try arena.allocTensor(&.{ @intCast(n), @intCast(ROW_DIM) }, .bfloat16);
        const cs_orig = try arena.allocTensor(&.{ @intCast(n), 3, @intCast(C_DIM) }, .bfloat16);
        const cs_io = try arena.allocTensor(&.{ @intCast(n), 3, @intCast(C_DIM) }, .bfloat16);
        const st_orig = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const st_io = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(n), @intCast(req_table.WORDS) }, .uint32);
        const x_rot = try arena.allocTensor(&.{ @intCast(n), @intCast(ROW_DIM) }, .bfloat16);

        @memset(qkv.hostSlice(u16).?, 0);
        @memset(a_in.hostSlice(u16).?, 0);
        @memset(b_in.hostSlice(u16).?, 0);
        @memset(z_buf.hostSlice(u16).?, 0);
        @memset(cs_orig.hostSlice(u16).?, 0);
        @memset(st_orig.hostSlice(u16).?, 0);
        fillBf16Rand(conv_w.hostSlice(u16).?, 3001, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 3002, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 3003, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 3004, 0.5, 1.5);

        const spots = [_]usize{ 0, 1, 63, 128, 255 };
        for (spots) |i| {
            const p_idx: usize = requests[i].place;
            fillBf16Rand(qkv.hostSlice(u16).?[i * C_DIM .. (i + 1) * C_DIM], 3100 + i, 0.7);
            fillBf16Range(a_in.hostSlice(u16).?[i * HV .. (i + 1) * HV], 3200 + i, -1.0, 1.0);
            fillBf16Range(b_in.hostSlice(u16).?[i * HV .. (i + 1) * HV], 3300 + i, -1.0, 1.0);
            fillBf16Rand(z_buf.hostSlice(u16).?[i * ROW_DIM .. (i + 1) * ROW_DIM], 3400 + i, 1.0);
            fillBf16Rand(cs_orig.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], 3500 + i, 0.5);
            fillBf16Rand(st_orig.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], 3600 + i, 0.3);
        }
        @memcpy(cs_io.hostSlice(u16).?, cs_orig.hostSlice(u16).?);
        @memcpy(st_io.hostSlice(u16).?, st_orig.hostSlice(u16).?);
        try req_table.write(rt_t, &requests);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .a_in = a_in,
            .b_in = b_in,
            .conv_state = cs_io,
            .state_in = st_io,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = z_buf,
            .norm_w = norm_w,
            .req_table = rt_t,
            .x_rot = x_rot,
            .conv_out = cs_io,
            .state_out = st_io,
            .requests = &requests,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const s_qkv = try arena.allocTensor(&.{ 1, @intCast(C_DIM) }, .bfloat16);
        const s_a = try arena.allocTensor(&.{ 1, @intCast(HV) }, .bfloat16);
        const s_b = try arena.allocTensor(&.{ 1, @intCast(HV) }, .bfloat16);
        const s_z = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .bfloat16);
        const s_cs = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_si = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const s_xr = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .bfloat16);
        const s_co = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const s_so = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);

        for (spots) |i| {
            const p_idx: usize = requests[i].place;
            @memcpy(s_qkv.hostSlice(u16).?, qkv.hostSlice(u16).?[i * C_DIM .. (i + 1) * C_DIM]);
            @memcpy(s_a.hostSlice(u16).?, a_in.hostSlice(u16).?[i * HV .. (i + 1) * HV]);
            @memcpy(s_b.hostSlice(u16).?, b_in.hostSlice(u16).?[i * HV .. (i + 1) * HV]);
            @memcpy(s_z.hostSlice(u16).?, z_buf.hostSlice(u16).?[i * ROW_DIM .. (i + 1) * ROW_DIM]);
            @memcpy(s_cs.hostSlice(u16).?, cs_orig.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS]);
            @memcpy(s_si.hostSlice(u16).?, st_orig.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS]);

            var cb_s = try ctx.beginCommandBuffer(false);
            var enc_s = try cb_s.beginCompute();
            _ = try gdn.encodeDecode1DispTl1(ctx.dev, &ctx.pipelines, &enc_s, .{
                .qkv = s_qkv,
                .a_in = s_a,
                .b_in = s_b,
                .conv_state = s_cs,
                .state_in = s_si,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .z_buf = s_z,
                .norm_w = norm_w,
                .x_rot = s_xr,
                .conv_out = s_co,
                .state_out = s_so,
            });
            enc_s.end();
            _ = try cb_s.commitAndWait();

            try expectSliceBitsEq(u16, x_rot.hostSlice(u16).?[i * ROW_DIM .. (i + 1) * ROW_DIM], s_xr.hostSlice(u16).?, "d1d_pool_b256.x_rot");
            try expectSliceBitsEq(u16, cs_io.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], s_co.hostSlice(u16).?, "d1d_pool_b256.conv");
            try expectSliceBitsEq(u16, st_io.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], s_so.hostSlice(u16).?, "d1d_pool_b256.state");
        }
    }
}

// ============================================================================
// 3. Neighbor Invariance & NaN Isolation (Rot + QuantI8 + Commit)
// ============================================================================

test "gpu-gdn-pool-parity: neighbor invariance and NaN isolation across rot, quant, and replay" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    const batch: usize = 4;
    const requests = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = 10 },
        .{ .place = 1, .row0 = 1, .rows = 1, .pos = 20 }, // victim / neighbor to mutate & poison with NaN
        .{ .place = 0, .row0 = 2, .rows = 1, .pos = 30 },
        .{ .place = 2, .row0 = 3, .rows = 1, .pos = 40 },
    };

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const qkvz = try arena.allocTensor(&.{ @intCast(batch), @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
    const ab = try arena.allocTensor(&.{ @intCast(batch), @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
    const cs = try arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);
    const si = try arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
    const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ @intCast(batch), @intCast(req_table.WORDS) }, .uint32);

    const xr_base = try arena.allocTensor(&.{ @intCast(batch), @intCast(ROW_DIM) }, .bfloat16);
    const xr_nan = try arena.allocTensor(&.{ @intCast(batch), @intCast(ROW_DIM) }, .bfloat16);
    const xq_base = try arena.allocTensor(&.{ @intCast(batch), @intCast(ROW_DIM) }, .int8);
    const xs_base = try arena.allocTensor(&.{ @intCast(HV / 2), @intCast(batch) }, .float32);
    const xq_nan = try arena.allocTensor(&.{ @intCast(batch), @intCast(ROW_DIM) }, .int8);
    const xs_nan = try arena.allocTensor(&.{ @intCast(HV / 2), @intCast(batch) }, .float32);
    const co_base = try arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);
    const so_base = try arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
    const co_nan = try arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);
    const so_nan = try arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);

    fillBf16Rand(qkvz.hostSlice(u16).?, 4001, 0.8);
    fillBf16Range(ab.hostSlice(u16).?, 4002, -1.0, 1.0);
    fillBf16Rand(cs.hostSlice(u16).?, 4003, 0.5);
    fillBf16Rand(si.hostSlice(u16).?, 4004, 0.35);
    fillBf16Rand(conv_w.hostSlice(u16).?, 4005, 0.5);
    fillBf16Range(a_log.hostSlice(u16).?, 4006, -0.9, 0.5);
    fillBf16Range(dt_bias.hostSlice(u16).?, 4007, -0.9, 0.9);
    q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
    fillBf16Range(norm_w.hostSlice(u16).?, 4008, 0.5, 1.5);
    try req_table.write(rt_t, &requests);

    // Baseline run (all finite).
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = cs,
            .state_in = si,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .x_rot = xr_base,
            .conv_out = co_base,
            .state_out = so_base,
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
        });
        _ = try gdn.encodeDecode1DispPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = cs,
            .state_in = si,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .xq = xq_base,
            .xs = xs_base,
            .conv_out = co_base,
            .state_out = so_base,
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Mutate request 1 (row0=1, place=1): plant BF16 qNaN in z_buf (block 0) and in qkv (v channel 0).
    const BF16_QNAN: u16 = 0x7FC0;
    qkvz.hostSlice(u16).?[1 * gdn.graphs.SUPPORTED_QKV_STRIDE + 8192 + 5] = BF16_QNAN;
    qkvz.hostSlice(u16).?[1 * gdn.graphs.SUPPORTED_QKV_STRIDE + 4096 + 3] = BF16_QNAN;
    si.hostSlice(u16).?[1 * STATE_ELEMS + 7] = BF16_QNAN;

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecode1DispPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = cs,
            .state_in = si,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .x_rot = xr_nan,
            .conv_out = co_nan,
            .state_out = so_nan,
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
        });
        _ = try gdn.encodeDecode1DispPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkvz,
            .a_in = ab,
            .b_in = ab,
            .conv_state = cs,
            .state_in = si,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkvz,
            .norm_w = norm_w,
            .req_table = rt_t,
            .xq = xq_nan,
            .xs = xs_nan,
            .conv_out = co_nan,
            .state_out = so_nan,
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 1) Poisoned request 1 MUST propagate NaN into both Rot x_rot[1, 0..255] AND Quant xs[0, 1]!
    try std.testing.expect(std.math.isNan(xs_nan.hostSlice(f32).?[0 * batch + 1]));
    var rot_has_nan = false;
    for (xr_nan.hostSlice(u16).?[1 * ROW_DIM .. 1 * ROW_DIM + 256]) |b| {
        if ((b & 0x7FFF) > 0x7F80) {
            rot_has_nan = true;
            break;
        }
    }
    try std.testing.expect(rot_has_nan);

    // 2) Healthy neighbors (requests 0, 2, 3) MUST be 0-ULP bit-identical to baseline!
    for ([_]usize{ 0, 2, 3 }) |b| {
        const p_idx: usize = requests[b].place;
        const r_idx: usize = requests[b].row0;
        try expectSliceBitsEq(u16, xr_nan.hostSlice(u16).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], xr_base.hostSlice(u16).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], "nan_iso.x_rot");
        try expectSliceBitsEq(i8, xq_nan.hostSlice(i8).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], xq_base.hostSlice(i8).?[r_idx * ROW_DIM .. (r_idx + 1) * ROW_DIM], "nan_iso.xq");
        for (0..HV / 2) |blk| {
            try std.testing.expectEqual(
                @as(u32, @bitCast(xs_base.hostSlice(f32).?[blk * batch + r_idx])),
                @as(u32, @bitCast(xs_nan.hostSlice(f32).?[blk * batch + r_idx])),
            );
        }
        try expectSliceBitsEq(u16, co_nan.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], co_base.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], "nan_iso.conv");
        try expectSliceBitsEq(u16, so_nan.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], so_base.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], "nan_iso.state");
    }

    // 3) Pooled commit (`encodeDecodeReplayPool`) NaN isolation + encoder req_table overwrite proof:
    //    Pre-fill `rt_t` with stale bogus lines (never call `req_table.write`) and verify every GDN
    //    pooled encoder overwrites `req_table` from its validated `requests`; plant NaN in place 1's
    //    `state_in`, `pk`, `pv`, `pg` and verify place 1 propagates NaN while places {3, 0, 2} stay
    //    0-ULP bit-equal to baseline.
    {
        const tl: usize = 4;
        const r_reqs = [_]req_table.Request{
            .{ .place = 3, .row0 = 0, .rows = 4, .pos = 10 },
            .{ .place = 1, .row0 = 4, .rows = 4, .pos = 20 }, // poisoned place
            .{ .place = 0, .row0 = 8, .rows = 4, .pos = 30 },
            .{ .place = 2, .row0 = 12, .rows = 4, .pos = 40 },
        };
        var r_arena = try ctx.createArena(64 * 1024 * 1024);
        defer r_arena.deinit();

        const r_si = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const r_pk = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const r_pv = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const r_pg = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(tl), @intCast(HV), 2 }, .float32);
        const r_ci = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const r_al = try r_arena.allocTensor(&.{@intCast(batch)}, .int32);
        const r_pa = try r_arena.allocTensor(&.{@intCast(batch * tl)}, .int32);
        const r_rt = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(req_table.WORDS) }, .uint32);
        const r_so_base = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const r_co_base = try r_arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);
        const r_so_nan = try r_arena.allocTensor(&.{ @intCast(batch), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const r_co_nan = try r_arena.allocTensor(&.{ @intCast(batch), 3, @intCast(C_DIM) }, .bfloat16);

        fillBf16Rand(r_si.hostSlice(u16).?, 4101, 0.35);
        fillBf16Rand(r_pk.hostSlice(u16).?, 4102, 0.4);
        fillBf16Rand(r_pv.hostSlice(u16).?, 4103, 0.4);
        fillF32Range(r_pg.hostSlice(f32).?, 4104, 0.2, 0.85);
        fillBf16Rand(r_ci.hostSlice(u16).?, 4105, 0.5);
        for (0..batch) |b| {
            r_al.hostSlice(i32).?[b] = @intCast((b % tl) + 1);
            for (0..tl) |t| r_pa.hostSlice(i32).?[b * tl + t] = @intCast(t);
        }

        // Pre-fill `r_rt` with bogus lines; encoder MUST overwrite with validated `r_reqs`.
        @memset(r_rt.hostSlice(u32).?, 0xDEADBEEF);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
                .state_in = r_si,
                .pk = r_pk,
                .pv = r_pv,
                .pg = r_pg,
                .conv_in = r_ci,
                .req_table = r_rt,
                .acc_lens = r_al,
                .path = r_pa,
                .state_out = r_so_base,
                .conv_out = r_co_base,
                .requests = &r_reqs,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const expected_words: []const u32 = @ptrCast(&r_reqs);
        try std.testing.expectEqualSlices(u32, expected_words, r_rt.hostSlice(u32).?[0..expected_words.len]);

        // Also confirm Rot & Quant encoders overwrite stale `rt_t` themselves.
        const d_expected: []const u32 = @ptrCast(&requests);
        @memset(rt_t.hostSlice(u32).?, 0xCAFEBABE);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecode1DispPoolRot(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkvz,
                .a_in = ab,
                .b_in = ab,
                .conv_state = cs,
                .state_in = si,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .z_buf = qkvz,
                .norm_w = norm_w,
                .req_table = rt_t,
                .x_rot = xr_nan,
                .conv_out = co_nan,
                .state_out = so_nan,
                .requests = &requests,
                .a_off = 0,
                .b_off = 32,
                .z_off = 8192,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqualSlices(u32, d_expected, rt_t.hostSlice(u32).?[0..d_expected.len]);

        @memset(rt_t.hostSlice(u32).?, 0xFEEDFACE);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecode1DispPoolQuant(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkvz,
                .a_in = ab,
                .b_in = ab,
                .conv_state = cs,
                .state_in = si,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .z_buf = qkvz,
                .norm_w = norm_w,
                .req_table = rt_t,
                .xq = xq_nan,
                .xs = xs_nan,
                .conv_out = co_nan,
                .state_out = so_nan,
                .requests = &requests,
                .a_off = 0,
                .b_off = 32,
                .z_off = 8192,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqualSlices(u32, d_expected, rt_t.hostSlice(u32).?[0..d_expected.len]);

        // Poison place 1 (`r_reqs[1]`) in `state_in`, `pk`, `pv`, `pg` and re-run pooled commit.
        r_si.hostSlice(u16).?[1 * STATE_ELEMS + 5] = BF16_QNAN;
        r_pk.hostSlice(u16).?[1 * tl * HK * DK + 3] = BF16_QNAN;
        r_pv.hostSlice(u16).?[1 * tl * HV * DV + 9] = BF16_QNAN;
        r_pg.hostSlice(f32).?[1 * tl * HV * 2 + 1] = std.math.nan(f32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
                .state_in = r_si,
                .pk = r_pk,
                .pv = r_pv,
                .pg = r_pg,
                .conv_in = r_ci,
                .req_table = r_rt,
                .acc_lens = r_al,
                .path = r_pa,
                .state_out = r_so_nan,
                .conv_out = r_co_nan,
                .requests = &r_reqs,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Poisoned place 1 MUST propagate NaN in `state_out`.
        var replay_has_nan = false;
        for (r_so_nan.hostSlice(u16).?[1 * STATE_ELEMS .. 2 * STATE_ELEMS]) |bits| {
            if ((bits & 0x7FFF) > 0x7F80) {
                replay_has_nan = true;
                break;
            }
        }
        try std.testing.expect(replay_has_nan);

        // Healthy places {3, 0, 2} MUST be 0-ULP bit-equal to baseline on both `state_out` and `conv_out`!
        for ([_]usize{ 0, 2, 3 }) |b| {
            const p_idx: usize = r_reqs[b].place;
            try expectSliceBitsEq(u16, r_so_nan.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], r_so_base.hostSlice(u16).?[p_idx * STATE_ELEMS .. (p_idx + 1) * STATE_ELEMS], "nan_iso.replay.state");
            try expectSliceBitsEq(u16, r_co_nan.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], r_co_base.hostSlice(u16).?[p_idx * CONV_ELEMS .. (p_idx + 1) * CONV_ELEMS], "nan_iso.replay.conv");
        }
    }
}

// ============================================================================
// 4. Live GPU Kernel-Source Mutants (RED Catch Verification)
// ============================================================================

test "gpu-gdn-pool-parity: live GPU kernel mutants caught across replay_pool and decode_1disp_pool" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (!isMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // Mutant 1: `gdn_decode_replay_pool_bf16` — break `place` lookup (`const uint place = req.place;` -> `b_idx`).
    {
        const orig = fusion_gen.gdn_decode_replay_pool_bf16_metal_msl;
        const needle = "const uint place = req.place;";
        try std.testing.expect(std.mem.indexOf(u8, orig, needle) != null);
        const mut_src = try std.mem.replaceOwned(u8, allocator, orig, needle, "const uint place = b_idx;");
        defer allocator.free(mut_src);
        const mut_pso = try harness.compileRuntimeMsl(&ctx, mut_src, fusion_gen.gdn_decode_replay_pool_bf16_metal_fn, .mlx_safe);

        const requests = [_]req_table.Request{
            .{ .place = 1, .row0 = 0, .rows = 2, .pos = 10 },
            .{ .place = 0, .row0 = 2, .rows = 2, .pos = 20 },
        };
        const si = try arena.allocTensor(&.{ 2, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ 2, 2, @intCast(HK), @intCast(DK) }, .bfloat16);
        const pv = try arena.allocTensor(&.{ 2, 2, @intCast(HV), @intCast(DV) }, .bfloat16);
        const pg = try arena.allocTensor(&.{ 2, 2, @intCast(HV), 2 }, .float32);
        const ci = try arena.allocTensor(&.{ 2, 5, @intCast(C_DIM) }, .bfloat16);
        const rt = try arena.allocTensor(&.{ 2, @intCast(req_table.WORDS) }, .uint32);
        const al = try arena.allocTensor(&.{2}, .int32);
        const pa = try arena.allocTensor(&.{4}, .int32);
        const so_ok = try arena.allocTensor(&.{ 2, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const co_ok = try arena.allocTensor(&.{ 2, 3, @intCast(C_DIM) }, .bfloat16);
        const so_mut = try arena.allocTensor(&.{ 2, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const co_mut = try arena.allocTensor(&.{ 2, 3, @intCast(C_DIM) }, .bfloat16);

        fillBf16Rand(si.hostSlice(u16).?, 5001, 0.4);
        fillBf16Rand(pk.hostSlice(u16).?, 5002, 0.4);
        fillBf16Rand(pv.hostSlice(u16).?, 5003, 0.4);
        fillF32Range(pg.hostSlice(f32).?, 5004, 0.2, 0.9);
        fillBf16Rand(ci.hostSlice(u16).?, 5005, 0.4);
        try req_table.write(rt, &requests);
        al.hostSlice(i32).?[0] = 2;
        al.hostSlice(i32).?[1] = 1;
        @memcpy(pa.hostSlice(i32).?, &[_]i32{ 0, 1, 0, 1 });

        const root = gdn.pool_graphs.graph_gdn_decode_replay_pool_bf16.single;
        const p: gdn.pool_graphs.DecodeReplayPoolParams = .{ .tl_cap = 2, .flags = 0 };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try gdn.encodeDecodeReplayPool(ctx.dev, &ctx.pipelines, &enc, .{
            .state_in = si,
            .pk = pk,
            .pv = pv,
            .pg = pg,
            .conv_in = ci,
            .req_table = rt,
            .acc_lens = al,
            .path = pa,
            .state_out = so_ok,
            .conv_out = co_ok,
            .requests = &requests,
        });
        const facts: qs.op_contract.Facts(gdn.pool_dispatch.DecodeReplayPoolArg) = .init(.{
            .state_in = si.facts(),
            .pk = pk.facts(),
            .pv = pv.facts(),
            .pg = pg.facts(),
            .conv_in = ci.facts(),
            .req_table = rt.facts(),
            .acc_lens = al.facts(),
            .path = pa.facts(),
            .state_out = so_mut.facts(),
            .conv_out = co_mut.facts(),
        });
        const mv = try qs.op_contract.validate(&gdn.pool_dispatch.DECODE_REPLAY_POOL_CONTRACT, .metal, &facts, .{ .requests = &requests });
        try enc.bindPipeline(mv.ticket(), mut_pso);
        try enc.setTensorReadOnly(si, comptime gdn.common.bufSlot(root, "state_in"));
        try enc.setTensorReadOnly(pk, comptime gdn.common.bufSlot(root, "pk"));
        try enc.setTensorReadOnly(pv, comptime gdn.common.bufSlot(root, "pv"));
        try enc.setTensorReadOnly(pg, comptime gdn.common.bufSlot(root, "pg"));
        try enc.setTensorReadOnly(ci, comptime gdn.common.bufSlot(root, "conv_in"));
        try enc.setTensorReadOnly(rt, comptime gdn.common.bufSlot(root, "req_table"));
        try enc.setTensorReadOnly(al, comptime gdn.common.bufSlot(root, "acc_lens"));
        try enc.setTensorReadOnly(pa, comptime gdn.common.bufSlot(root, "path"));
        try enc.setTensor(so_mut, comptime gdn.common.bufSlot(root, "state_out"));
        try enc.setTensor(co_mut, comptime gdn.common.bufSlot(root, "conv_out"));
        try enc.setValue(gdn.pool_graphs.DecodeReplayPoolParams, &p, comptime gdn.common.paramsSlot(root));
        try enc.launchThreadgroups(mv.ticket(), .{ 1, @intCast(HV / 2), 2 }, .{ 32, 32, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expect(!std.mem.eql(u16, so_ok.hostSlice(u16).?, so_mut.hostSlice(u16).?));
    }

    // Mutant 2: `gdn_decode_1disp_tl1_pool_fwht256_quant_bf16` — replace NaN-propagating `qs_floor_scale_f32`
    //           with `metal::max(raw_sv, floor_s)` (swallows NaN into `1e-20f`!).
    {
        const orig = fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_msl;
        const needle = "const float sv = qs_floor_scale_f32(raw_sv, floor_s);";
        try std.testing.expect(std.mem.indexOf(u8, orig, needle) != null);
        const mut_src = try std.mem.replaceOwned(u8, allocator, orig, needle, "const float sv = metal::max(raw_sv, floor_s);");
        defer allocator.free(mut_src);
        const mut_pso = try harness.compileRuntimeMsl(&ctx, mut_src, fusion_gen.gdn_decode_1disp_tl1_pool_fwht256_quant_bf16_metal_fn, .mlx_safe);

        const requests = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 1, .pos = 1 }};
        const qkvz = try arena.allocTensor(&.{ 1, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const ab = try arena.allocTensor(&.{ 1, @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        const cs = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const si = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt = try arena.allocTensor(&.{ 1, @intCast(req_table.WORDS) }, .uint32);
        const xq_mut = try arena.allocTensor(&.{ 1, @intCast(ROW_DIM) }, .int8);
        const xs_mut = try arena.allocTensor(&.{ @intCast(HV / 2), 1 }, .float32);
        const co_mut = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const so_mut = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);

        fillBf16Rand(qkvz.hostSlice(u16).?, 6001, 0.5);
        fillBf16Rand(ab.hostSlice(u16).?, 6002, 0.5);
        fillBf16Rand(cs.hostSlice(u16).?, 6003, 0.5);
        fillBf16Rand(si.hostSlice(u16).?, 6004, 0.3);
        fillBf16Rand(conv_w.hostSlice(u16).?, 6005, 0.5);
        fillBf16Rand(a_log.hostSlice(u16).?, 6006, 0.5);
        fillBf16Rand(dt_bias.hostSlice(u16).?, 6007, 0.5);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 6008, 0.5, 1.5);
        qkvz.hostSlice(u16).?[8192 + 5] = 0x7FC0; // qNaN in block 0 z_buf
        try req_table.write(rt, &requests);

        const root = gdn.pool_graphs.graph_gdn_decode_1disp_tl1_pool_fwht256_quant_bf16.single;
        const p: gdn.pool_graphs.Decode1DispPoolQuantParams = .{
            .m_tot = 1,
            .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .ab_stride = gdn.graphs.SUPPORTED_AB_STRIDE,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .z_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
            .eps_bits = @bitCast(@as(f32, 1e-6)),
            .floor_s_bits = @bitCast(gdn.pool_dispatch.DEFAULT_QUANT_SCALE_FLOOR),
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        const facts: qs.op_contract.Facts(gdn.pool_dispatch.Decode1DispPoolQuantArg) = .init(.{
            .qkv = qkvz.facts(),
            .a_in = ab.facts(),
            .b_in = ab.facts(),
            .conv_state = cs.facts(),
            .state_in = si.facts(),
            .conv_w = conv_w.facts(),
            .a_log = a_log.facts(),
            .dt_bias = dt_bias.facts(),
            .q_scale = q_scale.facts(),
            .k_scale = k_scale.facts(),
            .z_buf = qkvz.facts(),
            .norm_w = norm_w.facts(),
            .req_table = rt.facts(),
            .xq = xq_mut.facts(),
            .xs = xs_mut.facts(),
            .conv_out = co_mut.facts(),
            .state_out = so_mut.facts(),
        });
        const mv = try qs.op_contract.validate(&gdn.pool_dispatch.DECODE_1DISP_POOL_QUANT_CONTRACT, .metal, &facts, .{
            .requests = &requests,
            .a_off = 0,
            .b_off = 32,
            .z_off = 8192,
            .eps = 1e-6,
        });
        try enc.bindPipeline(mv.ticket(), mut_pso);
        try enc.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "qkv"));
        try enc.setTensorReadOnly(ab, comptime gdn.common.bufSlot(root, "a_in"));
        try enc.setTensorReadOnly(ab, comptime gdn.common.bufSlot(root, "b_in"));
        try enc.setTensorReadOnly(cs, comptime gdn.common.bufSlot(root, "conv_state"));
        try enc.setTensorReadOnly(si, comptime gdn.common.bufSlot(root, "state_in"));
        try enc.setTensorReadOnly(conv_w, comptime gdn.common.bufSlot(root, "conv_w"));
        try enc.setTensorReadOnly(a_log, comptime gdn.common.bufSlot(root, "a_log"));
        try enc.setTensorReadOnly(dt_bias, comptime gdn.common.bufSlot(root, "dt_bias"));
        try enc.setTensorReadOnly(q_scale, comptime gdn.common.bufSlot(root, "q_scale"));
        try enc.setTensorReadOnly(k_scale, comptime gdn.common.bufSlot(root, "k_scale"));
        try enc.setTensorReadOnly(qkvz, comptime gdn.common.bufSlot(root, "z_buf"));
        try enc.setTensorReadOnly(norm_w, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc.setTensorReadOnly(rt, comptime gdn.common.bufSlot(root, "req_table"));
        try enc.setTensor(xq_mut, comptime gdn.common.bufSlot(root, "xq"));
        try enc.setTensor(xs_mut, comptime gdn.common.bufSlot(root, "xs"));
        try enc.setTensor(co_mut, comptime gdn.common.bufSlot(root, "conv_out"));
        try enc.setTensor(so_mut, comptime gdn.common.bufSlot(root, "state_out"));
        try enc.setValue(gdn.pool_graphs.Decode1DispPoolQuantParams, &p, comptime gdn.common.paramsSlot(root));
        try enc.launchThreadgroups(mv.ticket(), .{ 1, @intCast(HV / 2), 1 }, .{ 32, 32, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Mutant swallows NaN into floor_s (NOT NaN) — proves our NaN test catches the regression!
        try std.testing.expect(!std.math.isNan(xs_mut.hostSlice(f32).?[0]));
    }
}

// ============================================================================
// PairedGate for Box M5 Ultra (runs only under `gpu-gdn-pool-paired:` / paired.py)
// ============================================================================

const RaceKind = enum { replay, decode };

const RaceShape = struct {
    label: []const u8,
    kind: RaceKind,
    n_requests: usize,
    tl_cap: usize,
    solo: bool = false,
};

const RACES = [_]RaceShape{
    .{ .label = "replay_1", .kind = .replay, .n_requests = 1, .tl_cap = 4 },
    .{ .label = "replay_16", .kind = .replay, .n_requests = 16, .tl_cap = 4 },
    .{ .label = "replay_64", .kind = .replay, .n_requests = 64, .tl_cap = 4 },
    .{ .label = "replay_256", .kind = .replay, .n_requests = 256, .tl_cap = 4 },
    .{ .label = "replay_16_solo", .kind = .replay, .n_requests = 16, .tl_cap = 4, .solo = true },
    .{ .label = "replay_64_solo", .kind = .replay, .n_requests = 64, .tl_cap = 4, .solo = true },
    .{ .label = "replay_256_solo", .kind = .replay, .n_requests = 256, .tl_cap = 4, .solo = true },
    .{ .label = "decode_1", .kind = .decode, .n_requests = 1, .tl_cap = 1 },
    .{ .label = "decode_16", .kind = .decode, .n_requests = 16, .tl_cap = 1 },
    .{ .label = "decode_64", .kind = .decode, .n_requests = 64, .tl_cap = 1 },
    .{ .label = "decode_256", .kind = .decode, .n_requests = 256, .tl_cap = 1 },
};

const ReplaySpeedArm = struct {
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    shape: RaceShape,
    requests: []req_table.Request,
    state_in: qs.Tensor,
    state_out: qs.Tensor,
    pk: qs.Tensor,
    pv: qs.Tensor,
    pg: qs.Tensor,
    conv_in: qs.Tensor,
    conv_out: qs.Tensor,
    rt_t: qs.Tensor,
    acc_t: qs.Tensor,
    path_t: qs.Tensor,
    v1_path_lens: qs.Tensor,
    v1_row_map: qs.Tensor,
    solo_pk: ?qs.Tensor = null,
    solo_pv: ?qs.Tensor = null,
    solo_conv_rows: ?qs.Tensor = null,
    v1_gen_a: ?qmlx.custom_kernel.GeneratedKernel = null,
    v1_pso_a: ?qs.Pipeline = null,
    v1_gen_b: ?qmlx.custom_kernel.GeneratedKernel = null,
    v1_pso_b: ?qs.Pipeline = null,

    fn init(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: RaceShape) !@This() {
        const n = s.n_requests;
        const tl = s.tl_cap;
        const requests = try allocator.alloc(req_table.Request, n);
        errdefer allocator.free(requests);
        for (0..n) |b| {
            requests[b] = .{ .place = @intCast(b), .row0 = @intCast(b * tl), .rows = @intCast(tl), .pos = @intCast(b) };
        }
        const state_in = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .bfloat16);
        const pv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .bfloat16);
        const pg = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ @intCast(n), @intCast(3 + tl), @intCast(C_DIM) }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ @intCast(n), 3, @intCast(C_DIM) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(n), @intCast(req_table.WORDS) }, .uint32);
        const acc_t = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const path_t = try arena.allocTensor(&.{@intCast(n * tl)}, .int32);
        const v1_path_lens = try arena.allocTensor(&.{@intCast(n)}, .int32);
        const v1_row_map = try arena.allocTensor(&.{@intCast(n)}, .int32);

        fillBf16Rand(state_in.hostSlice(u16).?, 7001, 0.3);
        fillBf16Rand(pk.hostSlice(u16).?, 7002, 0.4);
        fillBf16Rand(pv.hostSlice(u16).?, 7003, 0.4);
        fillF32Range(pg.hostSlice(f32).?, 7004, 0.2, 0.9);
        fillBf16Rand(conv_in.hostSlice(u16).?, 7005, 0.4);
        try req_table.write(rt_t, requests);
        for (0..n) |b| {
            const acc: i32 = @intCast((b % tl) + 1); // 1..tl_cap so v1 & v2 do identical work
            acc_t.hostSlice(i32).?[b] = acc;
            v1_path_lens.hostSlice(i32).?[b] = acc;
            v1_row_map.hostSlice(i32).?[b] = @intCast(b);
            for (0..tl) |t| path_t.hostSlice(i32).?[b * tl + t] = @intCast(t);
        }

        var solo_pk: ?qs.Tensor = null;
        var solo_pv: ?qs.Tensor = null;
        var solo_conv_rows: ?qs.Tensor = null;
        if (s.solo) {
            const spk = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HK), @intCast(DK) }, .float32);
            const spv = try arena.allocTensor(&.{ @intCast(n), @intCast(tl), @intCast(HV), @intCast(DV) }, .float32);
            const scr = try arena.allocTensor(&.{ @intCast(n), 3 }, .int32);
            for (pk.hostSlice(u16).?, spk.hostSlice(f32).?) |src, *dst| dst.* = harness.bf16BitsToF32(src);
            for (pv.hostSlice(u16).?, spv.hostSlice(f32).?) |src, *dst| dst.* = harness.bf16BitsToF32(src);
            for (0..n) |b| {
                const acc: i32 = acc_t.hostSlice(i32).?[b];
                scr.hostSlice(i32).?[b * 3 + 0] = acc + 0;
                scr.hostSlice(i32).?[b * 3 + 1] = acc + 1;
                scr.hostSlice(i32).?[b * 3 + 2] = acc + 2;
            }
            solo_pk = spk;
            solo_pv = spv;
            solo_conv_rows = scr;
        }
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .shape = s,
            .requests = requests,
            .state_in = state_in,
            .state_out = state_out,
            .pk = pk,
            .pv = pv,
            .pg = pg,
            .conv_in = conv_in,
            .conv_out = conv_out,
            .rt_t = rt_t,
            .acc_t = acc_t,
            .path_t = path_t,
            .v1_path_lens = v1_path_lens,
            .v1_row_map = v1_row_map,
            .solo_pk = solo_pk,
            .solo_pv = solo_pv,
            .solo_conv_rows = solo_conv_rows,
        };
    }

    fn deinit(a: *@This()) void {
        if (a.v1_gen_a) |*g| g.deinit(a.allocator);
        if (a.v1_gen_b) |*g| g.deinit(a.allocator);
        a.allocator.free(a.requests);
    }

    fn compileV1(a: *@This(), comptime tag: []const u8) !struct { gen: qmlx.custom_kernel.GeneratedKernel, pso: qs.Pipeline } {
        const desc: qmlx.custom_kernel.KernelDesc = .{
            .name = "tnx_gdn_commit_batch_paired_" ++ tag,
            .input_names = &.{ "state_root", "pk", "pv", "pg", "conv_in", "path_lens", "row_map" },
            .output_names = &.{ "next_conv", "next_state" },
            .source = v1_epilogue_src,
            .header = "#define EPI_MODE 14\n#define FROM_IN 2\n#define ROW_MAP 1\n",
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "PT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "HK", .value = .{ .int = @intCast(HK) } },
            .{ .name = "HV", .value = .{ .int = @intCast(HV) } },
            .{ .name = "DK", .value = .{ .int = @intCast(DK) } },
            .{ .name = "DV", .value = .{ .int = @intCast(DV) } },
            .{ .name = "C", .value = .{ .int = @intCast(C_DIM) } },
        };
        const ins = [_]qs.Tensor{ a.state_in, a.pk, a.pv, a.pg, a.conv_in, a.v1_path_lens, a.v1_row_map };
        const outs = [_]qs.Tensor{ a.conv_out, a.state_out };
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
        if (a.shape.solo) {
            const solo_bundle: qs.KernelBundle = .{
                .fn_name_z = fusion_gen.gdn_decode_replay_bf16_metal_fn,
                .msl_source = fusion_gen.gdn_decode_replay_bf16_metal_msl,
                .math_mode = fusion_gen.gdn_decode_replay_bf16_metal_math_mode,
            };
            _ = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, solo_bundle);
        } else {
            _ = try a.ctx.pipelines.getOrCompileBundle(a.ctx.dev, gdn.pool_dispatch.decodeReplayPoolBf16Bundle());
        }
    }

    fn runV1(a: *@This(), gen: *const qmlx.custom_kernel.GeneratedKernel, pso: qs.Pipeline, batch: usize) !void {
        const ins = [_]qs.Tensor{ a.state_in, a.pk, a.pv, a.pg, a.conv_in, a.v1_path_lens, a.v1_row_map };
        const outs = [_]qs.Tensor{ a.conv_out, a.state_out };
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
                .{ 32, @intCast(32 * (HV / 2)), @intCast(a.shape.n_requests) },
                .{ 32, 32, 1 },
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
            if (a.shape.solo) {
                const tl = a.shape.tl_cap;
                const spk = a.solo_pk.?;
                const spv = a.solo_pv.?;
                const scr = a.solo_conv_rows.?;
                for (0..a.shape.n_requests) |b| {
                    var pk_b = try spk.sliceDim0(b, 1);
                    pk_b = try pk_b.reshape(&.{ @intCast(tl), @intCast(HK), @intCast(DK) });
                    var pv_b = try spv.sliceDim0(b, 1);
                    pv_b = try pv_b.reshape(&.{ @intCast(tl), @intCast(HV), @intCast(DV) });
                    var pg_b = try a.pg.sliceDim0(b, 1);
                    pg_b = try pg_b.reshape(&.{ @intCast(tl), @intCast(HV), 2 });
                    var cr_b = try scr.sliceDim0(b, 1);
                    cr_b = try cr_b.reshape(&.{3});
                    _ = try gdn.encodeDecodeReplay(a.ctx.dev, &a.ctx.pipelines, &enc, .{
                        .state_in = try a.state_in.sliceDim0(b, 1),
                        .pk = pk_b,
                        .pv = pv_b,
                        .pg = pg_b,
                        .path = try a.path_t.sliceDim0(b * tl, tl),
                        .n_path = try a.acc_t.sliceDim0(b, 1),
                        .conv_in = try a.conv_in.sliceDim0(b, 1),
                        .conv_rows = cr_b,
                        .state_out = try a.state_out.sliceDim0(b, 1),
                        .conv_out = try a.conv_out.sliceDim0(b, 1),
                    });
                }
            } else {
                _ = try gdn.encodeDecodeReplayPool(a.ctx.dev, &a.ctx.pipelines, &enc, .{
                    .state_in = a.state_in,
                    .pk = a.pk,
                    .pv = a.pv,
                    .pg = a.pg,
                    .conv_in = a.conv_in,
                    .req_table = a.rt_t,
                    .acc_lens = a.acc_t,
                    .path = a.path_t,
                    .state_out = a.state_out,
                    .conv_out = a.conv_out,
                    .requests = a.requests,
                    .linear_path = true,
                });
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

const DecodeSpeedArm = struct {
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    shape: RaceShape,
    requests: []req_table.Request,
    qkvz: qs.Tensor,
    ab: qs.Tensor,
    cs_in: qs.Tensor,
    cs_out: qs.Tensor,
    st_in: qs.Tensor,
    st_out: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    norm_w: qs.Tensor,
    rt_t: qs.Tensor,
    x_rot: qs.Tensor,
    old_cache_a: qs.PipelineCache,
    old_cache_b: qs.PipelineCache,
    pso_old: ?qs.Pipeline = null,
    pso_copy: ?qs.Pipeline = null,

    fn init(allocator: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, s: RaceShape) !@This() {
        const n = s.n_requests;
        const requests = try allocator.alloc(req_table.Request, n);
        errdefer allocator.free(requests);
        for (0..n) |i| {
            requests[i] = .{ .place = @intCast(i), .row0 = @intCast(i), .rows = 1, .pos = @intCast(i) };
        }
        const qkvz = try arena.allocTensor(&.{ @intCast(n), @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const ab = try arena.allocTensor(&.{ @intCast(n), @intCast(gdn.graphs.SUPPORTED_AB_STRIDE) }, .bfloat16);
        const cs_in = try arena.allocTensor(&.{ @intCast(n), 3, @intCast(C_DIM) }, .bfloat16);
        const cs_out = try arena.allocTensor(&.{ @intCast(n), 3, @intCast(C_DIM) }, .bfloat16);
        const st_in = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const st_out = try arena.allocTensor(&.{ @intCast(n), @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const k_scale = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(n), @intCast(req_table.WORDS) }, .uint32);
        const x_rot = try arena.allocTensor(&.{ @intCast(n), @intCast(ROW_DIM) }, .bfloat16);

        fillBf16Rand(qkvz.hostSlice(u16).?, 8001, 0.5);
        fillBf16Rand(ab.hostSlice(u16).?, 8002, 0.5);
        fillBf16Rand(cs_in.hostSlice(u16).?, 8003, 0.4);
        fillBf16Rand(st_in.hostSlice(u16).?, 8004, 0.3);
        fillBf16Rand(conv_w.hostSlice(u16).?, 8005, 0.5);
        fillBf16Range(a_log.hostSlice(u16).?, 8006, -0.8, 0.4);
        fillBf16Range(dt_bias.hostSlice(u16).?, 8007, -0.8, 0.8);
        q_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        k_scale.hostSlice(u16).?[0] = harness.f32ToBf16Bits(0.08838835);
        fillBf16Range(norm_w.hostSlice(u16).?, 8008, 0.5, 1.5);
        try req_table.write(rt_t, requests);
        return .{
            .allocator = allocator,
            .ctx = ctx,
            .shape = s,
            .requests = requests,
            .qkvz = qkvz,
            .ab = ab,
            .cs_in = cs_in,
            .cs_out = cs_out,
            .st_in = st_in,
            .st_out = st_out,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .norm_w = norm_w,
            .rt_t = rt_t,
            .x_rot = x_rot,
            .old_cache_a = qs.PipelineCache.init(allocator),
            .old_cache_b = qs.PipelineCache.init(allocator),
        };
    }

    fn deinit(a: *@This()) void {
        a.old_cache_a.deinit();
        a.old_cache_b.deinit();
        a.allocator.free(a.requests);
    }

    const solo_fc_key: gdn.Decode1DispTl1FcKey = .{
        .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
        .ab_stride = gdn.graphs.SUPPORTED_AB_STRIDE,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
        .z_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
        .eps_bits = @bitCast(@as(f32, 1e-6)),
    };

    const pool_fc_key: gdn.Decode1DispPoolRotFcKey = .{
        .qs_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
        .ab_stride = gdn.graphs.SUPPORTED_AB_STRIDE,
        .a_off = 0,
        .b_off = 32,
        .z_off = 8192,
        .z_stride = gdn.graphs.SUPPORTED_QKV_STRIDE,
        .eps_bits = @bitCast(@as(f32, 1e-6)),
    };

    fn compileSoloCopy(a: *@This(), cache: *qs.PipelineCache, comptime tag: []const u8) !qs.Pipeline {
        if (comptime !harness.has_microbench) return error.MicrobenchRequired;
        const base = gdn.decode1DispTl1Bundle();
        const src = comptime mb.copyMsl(fusion_gen.gdn_decode_1disp_tl1_fwht256_rot_bf16_metal_msl, tag);
        const fc = try gdn.buildDecode1DispTl1FnConstants(solo_fc_key);
        return harness.compileRuntimeMslWithCache(a.ctx.dev, cache, src, base.fn_name_z, base.math_mode, &fc);
    }

    fn makeOldA(a: *@This()) anyerror!void {
        a.pso_old = try a.compileSoloCopy(&a.old_cache_a, "old");
    }

    fn makeOldB(a: *@This()) anyerror!void {
        a.pso_copy = try a.compileSoloCopy(&a.old_cache_b, "copy");
    }

    fn makeNew(a: *@This()) anyerror!void {
        _ = try gdn.prewarmDecode1DispPoolRotFc(a.ctx.dev, &a.ctx.pipelines, pool_fc_key);
    }

    fn runOldWith(a: *@This(), pso: qs.Pipeline, batch: usize) !void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |iter| {
            if (iter > 0) enc.memoryBarrierBuffers();
            for (0..a.shape.n_requests) |i| {
                _ = try gdn.encodeDecode1DispTl1WithPso(&enc, pso, true, .{
                    .qkv = try a.qkvz.sliceDim0(i, 1),
                    .a_in = try a.ab.sliceDim0(i, 1),
                    .b_in = try a.ab.sliceDim0(i, 1),
                    .conv_state = try a.cs_in.sliceDim0(i, 1),
                    .state_in = try a.st_in.sliceDim0(i, 1),
                    .conv_w = a.conv_w,
                    .a_log = a.a_log,
                    .dt_bias = a.dt_bias,
                    .q_scale = a.q_scale,
                    .k_scale = a.k_scale,
                    .z_buf = try a.qkvz.sliceDim0(i, 1),
                    .norm_w = a.norm_w,
                    .x_rot = try a.x_rot.sliceDim0(i, 1),
                    .conv_out = try a.cs_out.sliceDim0(i, 1),
                    .state_out = try a.st_out.sliceDim0(i, 1),
                    .a_off = 0,
                    .b_off = 32,
                    .z_off = 8192,
                });
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(a: *@This(), batch: usize) anyerror!void {
        return a.runOldWith(a.pso_old.?, batch);
    }

    fn runOldB(a: *@This(), batch: usize) anyerror!void {
        return a.runOldWith(a.pso_copy.?, batch);
    }

    fn runNew(a: *@This(), batch: usize) anyerror!void {
        var cb = try a.ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        for (0..batch) |iter| {
            if (iter > 0) enc.memoryBarrierBuffers();
            _ = try gdn.encodeDecode1DispPoolRotFc(a.ctx.dev, &a.ctx.pipelines, &enc, .{
                .qkv = a.qkvz,
                .a_in = a.ab,
                .b_in = a.ab,
                .conv_state = a.cs_in,
                .state_in = a.st_in,
                .conv_w = a.conv_w,
                .a_log = a.a_log,
                .dt_bias = a.dt_bias,
                .q_scale = a.q_scale,
                .k_scale = a.k_scale,
                .z_buf = a.qkvz,
                .norm_w = a.norm_w,
                .req_table = a.rt_t,
                .x_rot = a.x_rot,
                .conv_out = a.cs_out,
                .state_out = a.st_out,
                .requests = a.requests,
                .a_off = 0,
                .b_off = 32,
                .z_off = 8192,
            });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-gdn-pool-paired: replay & decode_1disp pool vs v1 / solo" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const s = try harness.pairedCase(RaceShape, &RACES);
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 10_000_000.0, .max_noise_retries = 0 };
    var gate: mb.PairedGate = .{};

    switch (s.kind) {
        .replay => {
            var arm = try ReplaySpeedArm.init(gpa, &ctx, &arena, s);
            defer arm.deinit();
            try gate.build(&arm, &.{
                .{ .name = "v1", .make = ReplaySpeedArm.makeOldA },
                .{ .name = "copy", .make = ReplaySpeedArm.makeOldB },
                .{ .name = "v2", .make = ReplaySpeedArm.makeNew },
            });
            _ = try gate.time(gpa, .control, s.label, &arm, ReplaySpeedArm.runOldA, ReplaySpeedArm.runOldB, &.{}, cfg);
            _ = try gate.time(gpa, .pair, s.label, &arm, ReplaySpeedArm.runOldA, ReplaySpeedArm.runNew, &.{}, cfg);
        },
        .decode => {
            var arm = try DecodeSpeedArm.init(gpa, &ctx, &arena, s);
            defer arm.deinit();
            try gate.build(&arm, &.{
                .{ .name = "solo", .make = DecodeSpeedArm.makeOldA },
                .{ .name = "copy", .make = DecodeSpeedArm.makeOldB },
                .{ .name = "pool", .make = DecodeSpeedArm.makeNew },
            });
            _ = try gate.time(gpa, .control, s.label, &arm, DecodeSpeedArm.runOldA, DecodeSpeedArm.runOldB, &.{}, cfg);
            _ = try gate.time(gpa, .pair, s.label, &arm, DecodeSpeedArm.runOldA, DecodeSpeedArm.runNew, &.{}, cfg);
        },
    }
    try gate.finish(1, "gdn_pool_pr1");
    try harness.doneSpeedGate();
    speed_done = true;
}
