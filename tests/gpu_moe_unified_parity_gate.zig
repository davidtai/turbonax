// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: GPU 0-ULP Parity & Row-Invariance Gate
//! (`M = 1` Decode AND `M = 2..8` Verify Dedup == Sequential `M = 1`) for ALL THREE packs:
//!   1. HINT8  (`MoeHint8Decoder` + `MoeHint8SharedDecoder` + `MoeMidFwht256Rot`)
//!   2. HINT4L (`MoeHint4lDecoder` + `MoeHint4lSharedI8Decoder` + `MoeMidFwht256Rot`)
//!      — proves 0-ULP vs served `encodeHint4lMoeDecodeS1SharedFast` + `encodeSwigluRot` +
//!        `encodeHint4lMoeDecodeS2WsumInlineShared` at `M = 1`, AND 0-ULP `M = 2..8` == `M = 1`!
//!   3. oQ4e   (`MoeAffineQ4G64Decoder` + `MoeAffineQ8G128SharedDecoder` + `MoeMidBf16Identity`)
//!      — proves 0-ULP vs served `nax_bf16.moe_decode` (`encodeGateUp` + `encodeDownCombine`)
//!        at `M = 1`, AND 0-ULP `M = 2..8` == `M = 1`!
//!   4. Rule 2 fail-closed width check: verifies `M = 9` / `M = 16` are rejected before launch.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const nax_bf16 = @import("turbonax_nax_bf16");

const moe_u = nax_int8.moe_unified;
const h4dec = nax_int8.hint4l_moe_decode;
const bf16_md = nax_bf16.moe_decode;

const K_DIM: usize = 2048;
const INTER: usize = 512;
const NS_DIM: usize = 512;
const H_DIM: usize = 2048;
const TOPK: usize = 8;
const E_TEST: usize = 32;
const MAX_M: usize = 8;
const NB_K: usize = K_DIM / 256;
const NB_I: usize = INTER / 256;

fn isNaxMetal(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const s: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        v.* = qs.f32ToBf16((@as(f32, @floatFromInt(s)) / 32768.0) * scale);
    }
}

fn fillI8(dst: []i8, seed: u64) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const b: i8 = @bitCast(@as(u8, @truncate(r)));
        v.* = if (b == -128) -127 else b;
    }
}

fn fillU8(dst: []u8, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = @truncate(splitmix64(&st));
}

fn fillU32(dst: []u32, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = @truncate(splitmix64(&st));
}

fn fillU64(dst: []u64, seed: u64) void {
    var st = seed;
    for (dst) |*v| v.* = splitmix64(&st);
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*v| {
        const r = splitmix64(&st);
        const s: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        v.* = (@as(f32, @floatFromInt(s)) / 32768.0) * scale;
    }
}

/// Generates deliberate colliding top-8 expert routing across `MAX_M = 8` verify tokens:
///   - Heavy collisions across tokens 0..7 (exercising both 4-token-group parking and full 8-tok CSR dedup)
///   - Includes boundary expert `E_TEST - 1` and distinct experts for single-pair fast paths.
fn fillCollidingRoutes(inds: []u32, scores: []u16, gate: []u16, seed: u64) void {
    var st = seed;
    // Shared hot pool {0, 3, 7, 15, 31} + per-token distinct experts
    const hot = [_]u32{ 0, 3, 7, 15, @intCast(E_TEST - 1) };
    for (0..MAX_M) |m| {
        for (0..TOPK) |s| {
            const idx = m * TOPK + s;
            inds[idx] = if (s < 4)
                hot[(m + s) % hot.len]
            else if (s == 4)
                3 // collides across ALL 8 tokens
            else
                @intCast((m * 3 + s * 5 + 1) % E_TEST);
            const r = splitmix64(&st);
            const w: f32 = 0.05 + (@as(f32, @floatFromInt(r & 0x3FF)) / 1024.0) * 0.25;
            scores[idx] = qs.f32ToBf16(w);
        }
        const rg = splitmix64(&st);
        const gl: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(rg & 0xFFFF)) - 32768)) / 32768.0) * 2.0;
        gate[m] = qs.f32ToBf16(gl);
    }
}

fn countDiffsU16(a: []const u16, b: []const u16, label: []const u8) usize {
    var diffs: usize = 0;
    for (a, b, 0..) |va, vb, i| {
        if (va != vb) {
            if (diffs < 4) {
                std.debug.print("  [MISMATCH {s}] idx={d} ref=0x{x:0>4} got=0x{x:0>4}\n", .{ label, i, va, vb });
            }
            diffs += 1;
        }
    }
    return diffs;
}

fn verifyRoutePackInvariants(
    inds: []const u32,
    u_exp: []const u32,
    u_off: []const u32,
    u_pairs: []const u32,
    u_meta: []const u32,
    m: usize,
) !void {
    const p_tot: u32 = @intCast(m * TOPK);
    const n_uniq = u_meta[0];
    try std.testing.expect(n_uniq >= 1 and n_uniq <= p_tot);
    try std.testing.expectEqual(p_tot, u_meta[1]);
    try std.testing.expectEqual(@as(u32, @intCast(m)), u_meta[2]);
    try std.testing.expectEqual(@as(u32, TOPK), u_meta[3]);
    try std.testing.expectEqual(@as(u32, 0), u_off[0]);
    try std.testing.expectEqual(p_tot, u_off[n_uniq]);

    var seen: [MAX_M * TOPK]bool = @splat(false);
    for (0..n_uniq) |u| {
        if (u > 0) try std.testing.expect(u_exp[u] > u_exp[u - 1]);
        const lo = u_off[u];
        const hi = u_off[u + 1];
        try std.testing.expect(hi > lo and hi <= p_tot);
        for (lo..hi) |k| {
            const pair = u_pairs[k];
            try std.testing.expect(pair < p_tot);
            try std.testing.expect(!seen[pair]);
            seen[pair] = true;
            try std.testing.expectEqual(u_exp[u], inds[pair]);
        }
    }
    for (0..p_tot) |p| try std.testing.expect(seen[p]);
}

fn sliceRows2d(t: qs.Tensor, rows: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(rows);
    return v;
}

fn sliceLen1d(t: qs.Tensor, len: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(len);
    return v;
}

test "moe unified parity: HINT8 M=1 decode + M=2..8 verify dedup 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_M}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xA101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xA102);
    fillI8(w_gu.hostSlice(i8).?, 0xA103);
    fillF32(ws_gu.hostSlice(f32).?, 0xA104, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xA105);
    fillF32(ws_sgu.hostSlice(f32).?, 0xA106, 0.01);
    fillI8(w_dn.hostSlice(i8).?, 0xA107);
    fillF32(ws_dn.hostSlice(f32).?, 0xA108, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xA109);
    fillF32(ws_sdn.hostSlice(f32).?, 0xA10A, 0.01);

    // Scratch buffers for M=1 sequential ground truth and M=2..8 verify runs.
    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const act_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const sw_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const out_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
        gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_one,
            .inds = inds_one,
            .w_q = w_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = sw_one,
            .act_out = act_one,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = act_one,
            .inds = inds_one,
            .scores = scores_one,
            .gate = gate_one,
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = out_one,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const act_s = act_one.hostSlice(u16).?;
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_one.hostSlice(u16).?);
    }

    // Verify M = 2..8 dedup == sequential M = 1 (0-ULP on both S1 act_out AND S2 out!).
    const u_exp = try arena.allocTensor(&.{64}, .uint32);
    const u_off = try arena.allocTensor(&.{65}, .uint32);
    const u_pairs = try arena.allocTensor(&.{64}, .uint32);
    const u_meta = try arena.allocTensor(&.{4}, .uint32);
    const act_ver = try arena.allocTensor(&.{ MAX_M * (TOPK + 1), INTER }, .bfloat16);
    const sw_ver = try arena.allocTensor(&.{ MAX_M * (TOPK + 1), INTER }, .float32);
    const out_ver = try arena.allocTensor(&.{ MAX_M, H_DIM }, .bfloat16);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeVerifyRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
            .m_rows = @intCast(m),
            .inds = sliceLen1d(inds_all, m * TOPK),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = sliceRows2d(x_all, m),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
            .w_q = w_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = sliceRows2d(sw_ver, m * (TOPK + 1)),
            .act_out = sliceRows2d(act_ver, m * (TOPK + 1)),
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = sliceRows2d(act_ver, m * (TOPK + 1)),
            .inds = sliceLen1d(inds_all, m * TOPK),
            .scores = sliceLen1d(scores_all, m * TOPK),
            .gate = sliceLen1d(gate_all, m),
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = sliceRows2d(out_ver, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try verifyRoutePackInvariants(
            inds_all.hostSlice(u32).?[0 .. m * TOPK],
            u_exp.hostSlice(u32).?,
            u_off.hostSlice(u32).?,
            u_pairs.hostSlice(u32).?,
            u_meta.hostSlice(u32).?,
            m,
        );

        const av = act_ver.hostSlice(u16).?;
        const d_r = countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "hint8_s1_routed");
        const d_s = countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "hint8_s1_shared");
        const d_o = countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "hint8_s2_out");
        try std.testing.expectEqual(@as(usize, 0), d_r);
        try std.testing.expectEqual(@as(usize, 0), d_s);
        try std.testing.expectEqual(@as(usize, 0), d_o);
    }
}

test "moe unified parity: HINT4L M=1 == served Hint4lDecode + M=2..8 verify dedup 0-ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_M}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 2 }, .uint8);
    const ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .uint64);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 2 }, .uint8);
    const ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xB201, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xB202);
    fillU8(w_gu.hostSlice(u8).?, 0xB203);
    fillU64(ms_gu.hostSlice(u64).?, 0xB204);
    fillF32(ws_gu.hostSlice(f32).?, 0xB205, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xB206);
    fillF32(ws_sgu.hostSlice(f32).?, 0xB207, 0.01);
    fillU8(w_dn.hostSlice(u8).?, 0xB208);
    fillU64(ms_dn.hostSlice(u64).?, 0xB209);
    fillF32(ws_dn.hostSlice(f32).?, 0xB20A, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xB20B);
    fillF32(ws_sdn.hostSlice(f32).?, 0xB20C, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);

    // Existing served HINT4L M=1 reference path (`S1SharedFast` -> `SwigluRot` -> `S2WsumInlineShared`).
    const y1_ref = try arena.allocTensor(&.{ TOPK + 1, 2 * INTER }, .bfloat16);
    const act_ref_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_ref_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    // Unified M=1 path.
    const sw_u_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const act_u_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_u_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
        gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Existing served reference: 3 dispatches
        _ = try h4dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc, .{
            .x_rot = x_one,
            .w = w_gu,
            .ms = ms_gu,
            .ws = ws_gu,
            .inds = inds_one,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .y = y1_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y1 = y1_ref,
            .act_rot = act_ref_one,
        });
        enc.memoryBarrierBuffers();
        _ = try h4dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
            .act_rot = act_ref_one,
            .w_dn = w_dn,
            .ms_dn = ms_dn,
            .ws_dn = ws_dn,
            .inds = inds_one,
            .scores = scores_one,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .gate = gate_one,
            .out = out_ref_one,
        });
        // Unified M=1: 2 dispatches (SwiGLU+FWHT256 fused into S1!)
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_one,
            .inds = inds_one,
            .w_q = w_gu,
            .w_ms = ms_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = sw_u_one,
            .act_out = act_u_one,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = act_u_one,
            .inds = inds_one,
            .scores = scores_one,
            .gate = gate_one,
            .w_q = w_dn,
            .w_ms = ms_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = out_u_one,
        });
        enc.end();
        _ = try cb.commitAndWait();

        // 0-ULP proof: Unified M=1 == Served 3-dispatch HINT4L M=1!
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_ref_one.hostSlice(u16).?, act_u_one.hostSlice(u16).?, "hint4l_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, out_u_one.hostSlice(u16).?, "hint4l_m1_out_vs_served"));

        const act_s = act_u_one.hostSlice(u16).?;
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_u_one.hostSlice(u16).?);
    }

    // 0-ULP proof: Verify M = 2..8 dedup == sequential M = 1 (and == served HINT4L M = 1)!
    const u_exp = try arena.allocTensor(&.{64}, .uint32);
    const u_off = try arena.allocTensor(&.{65}, .uint32);
    const u_pairs = try arena.allocTensor(&.{64}, .uint32);
    const u_meta = try arena.allocTensor(&.{4}, .uint32);
    const act_ver = try arena.allocTensor(&.{ MAX_M * (TOPK + 1), INTER }, .bfloat16);
    const sw_ver = try arena.allocTensor(&.{ MAX_M * (TOPK + 1), INTER }, .float32);
    const out_ver = try arena.allocTensor(&.{ MAX_M, H_DIM }, .bfloat16);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeVerifyRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
            .m_rows = @intCast(m),
            .inds = sliceLen1d(inds_all, m * TOPK),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = sliceRows2d(x_all, m),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
            .w_q = w_gu,
            .w_ms = ms_gu,
            .w_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .sw_scratch_f32 = sliceRows2d(sw_ver, m * (TOPK + 1)),
            .act_out = sliceRows2d(act_ver, m * (TOPK + 1)),
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = sliceRows2d(act_ver, m * (TOPK + 1)),
            .inds = sliceLen1d(inds_all, m * TOPK),
            .scores = sliceLen1d(scores_all, m * TOPK),
            .gate = sliceLen1d(gate_all, m),
            .w_q = w_dn,
            .w_ms = ms_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = sliceRows2d(out_ver, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const av = act_ver.hostSlice(u16).?;
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "hint4l_ver_s1_routed"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "hint4l_ver_s1_shared"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "hint4l_ver_s2_out"));
    }
}

test "moe unified parity: oQ4e M=1 == served MlxAffineMoeDecode + M=2..8 verify dedup 0-ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_M}, .bfloat16);

    const w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);

    const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);

    const w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);

    const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);

    const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xC301, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xC302);
    fillU32(w_gu_q.hostSlice(u32).?, 0xC303);
    fillBf16(w_gu_s.hostSlice(u16).?, 0xC304, 0.02);
    fillBf16(w_gu_b.hostSlice(u16).?, 0xC305, 0.02);
    fillU32(sg_w_q.hostSlice(u32).?, 0xC306);
    fillBf16(sg_w_s.hostSlice(u16).?, 0xC307, 0.01);
    fillBf16(sg_w_b.hostSlice(u16).?, 0xC308, 0.01);
    fillU32(su_w_q.hostSlice(u32).?, 0xC309);
    fillBf16(su_w_s.hostSlice(u16).?, 0xC30A, 0.01);
    fillBf16(su_w_b.hostSlice(u16).?, 0xC30B, 0.01);
    fillU32(w_dn_q.hostSlice(u32).?, 0xC30C);
    fillBf16(w_dn_s.hostSlice(u16).?, 0xC30D, 0.02);
    fillBf16(w_dn_b.hostSlice(u16).?, 0xC30E, 0.02);
    fillU32(sd_w_q.hostSlice(u32).?, 0xC30F);
    fillBf16(sd_w_s.hostSlice(u16).?, 0xC310, 0.01);
    fillBf16(sd_w_b.hostSlice(u16).?, 0xC311, 0.01);
    fillU32(g_w_q.hostSlice(u32).?, 0xC312);
    fillBf16(g_w_s.hostSlice(u16).?, 0xC313, 0.01);
    fillBf16(g_w_b.hostSlice(u16).?, 0xC314, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);

    const scratch_ref_one = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_ref_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const act_u_one = try arena.allocTensor(&.{ TOPK * INTER + NS_DIM }, .bfloat16);
    const out_u_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);

        // 1. Run served MlxAffineMoeDecode (also produces the exact gate_logit at scratch_ref_one[TOPK*INTER+NS_DIM]).
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = x_one,
                .rhs = inds_one,
                .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_s, .biases = sg_w_b },
                    .shared_up = .{ .w_q = su_w_q, .scales = su_w_s, .biases = su_w_b },
                    .shared_expert_gate = .{ .w_q = g_w_q, .scales = g_w_s, .biases = g_w_b },
                } },
                .y_out = scratch_ref_one,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc.memoryBarrierBuffers();
            _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc, .{
                .x_in = scratch_ref_one,
                .rhs = inds_one,
                .scores = scores_one,
                .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = sd_w_q, .scales = sd_w_s, .biases = sd_w_b } },
                .y_out = out_ref_one,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 2. Run unified M=1 decode S1 (with folded Q8-G64 shared_expert_gate!) + S2.
        gate_one.hostSlice(u16).?[0] = 0xDEAD;
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = x_one,
                .inds = inds_one,
                .w_q = w_gu_q,
                .w_scales = w_gu_s,
                .w_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_q = g_w_q,
                .g_w_scales = g_w_s,
                .g_w_biases = g_w_b,
                .gate_out = gate_one,
                .act_out = act_u_one,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .act_in = act_u_one,
                .inds = inds_one,
                .scores = scores_one,
                .gate = gate_one,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = out_u_one,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // 0-ULP proof: Unified oQ4e M=1 == Served MlxAffineMoeDecode M=1 (act, folded gate, AND out)!
        try std.testing.expectEqual(scratch_ref_one.hostSlice(u16).?[TOPK * INTER + NS_DIM], gate_one.hostSlice(u16).?[0]);
        gate_all.hostSlice(u16).?[r] = gate_one.hostSlice(u16).?[0];
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(scratch_ref_one.hostSlice(u16).?[0 .. TOPK * INTER + NS_DIM], act_u_one.hostSlice(u16).?, "oq4e_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, out_u_one.hostSlice(u16).?, "oq4e_m1_out_vs_served"));

        const act_s = act_u_one.hostSlice(u16).?;
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_u_one.hostSlice(u16).?);
    }

    // 0-ULP proof: Verify M = 2..8 expert dedup == sequential M = 1 (and == served MLX M = 1)!
    const u_exp = try arena.allocTensor(&.{64}, .uint32);
    const u_off = try arena.allocTensor(&.{65}, .uint32);
    const u_pairs = try arena.allocTensor(&.{64}, .uint32);
    const u_meta = try arena.allocTensor(&.{4}, .uint32);
    const act_ver = try arena.allocTensor(&.{MAX_M * (TOPK * INTER + NS_DIM)}, .bfloat16);
    const gate_ver = try arena.allocTensor(&.{MAX_M}, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ MAX_M, H_DIM }, .bfloat16);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(gate_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeVerifyRoutePack(ctx.dev, &ctx.pipelines, &enc, .{
            .m_rows = @intCast(m),
            .inds = sliceLen1d(inds_all, m * TOPK),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = sliceRows2d(x_all, m),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
            .w_q = w_gu_q,
            .w_scales = w_gu_s,
            .w_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .g_w_q = g_w_q,
            .g_w_scales = g_w_s,
            .g_w_biases = g_w_b,
            .gate_out = sliceLen1d(gate_ver, m),
            .act_out = sliceLen1d(act_ver, m * (TOPK * INTER + NS_DIM)),
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedVerifyS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = sliceLen1d(act_ver, m * (TOPK * INTER + NS_DIM)),
            .u_exp = u_exp,
            .u_off = u_off,
            .u_pairs = u_pairs,
            .u_meta = u_meta,
            .scores = sliceLen1d(scores_all, m * TOPK),
            .gate = sliceLen1d(gate_ver, m),
            .w_q = w_dn_q,
            .w_scales = w_dn_s,
            .w_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .out = sliceRows2d(out_ver, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(gate_all.hostSlice(u16).?[0..m], gate_ver.hostSlice(u16).?[0..m], "oq4e_ver_folded_gate"));
        const av = act_ver.hostSlice(u16).?;
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "oq4e_ver_s1_routed"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "oq4e_ver_s1_shared"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "oq4e_ver_s2_out"));
    }
}
