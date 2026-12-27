// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: GPU 0-ULP Parity & Row-Invariance Gate
//! (`M = 1` Decode AND `M = 2..16` Single-Owner `encodeMoeUnifiedVerify` == Sequential `M = 1`)
//! for ALL THREE packs:
//!   1. HINT8  (`MoeHint8Decoder` + `MoeHint8SharedDecoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP `M = 2..8, 9, 12, 16` == `M = 1`, AND 0-ULP shared expert S1/S2 directly
//!        against `turbonax_nax_int8.encodeGemv` even under canceling sums (B1)!
//!   2. HINT4L (`MoeHint4lDecoder` + `MoeHint4lSharedI8Decoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP vs served `encodeHint4lMoeDecodeS1SharedFast` + `encodeSwigluRot` +
//!        `encodeHint4lMoeDecodeS2WsumInlineShared` at `M = 1`, AND 0-ULP `M = 2..8, 9, 12, 16` == `M = 1`!
//!   3. oQ4e   (`MoeAffineQ4G64Decoder` + `MoeAffineQ8G128SharedDecoder` + `Bf16IdentityEpilogue`)
//!      — proves 0-ULP vs served `nax_bf16.moe_decode` (`encodeGateUp` + `encodeDownCombine`)
//!        at `M = 1`, AND 0-ULP `M = 2..8, 9, 12, 16` == `M = 1`!
//!   4. Edge-case & safety gates (N5, N8):
//!      - `ns != inter` (`inter = 512, ns = 256`) across all 3 packs
//!      - Out-of-range expert IDs (`id >= E`, including `+Inf` / `NaN` scores and duplicate IDs)
//!      - Leading + trailing guard canaries around `sw_ver`, `u_exp`, `u_off`, `u_pairs`, `act_ver`, `out_ver`
//!      - Fail-closed refusal of `M = 0, 1, 17` on `encodeMoeUnifiedVerify` before any launch.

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
const MAX_SLICE_M: usize = 8;
const MAX_VERIFY_M: usize = 16;
const NB_K: usize = K_DIM / 256;
const NB_I: usize = INTER / 256;

const GUARD_U32: usize = 16; // 64 bytes (16B aligned)
const GUARD_F32: usize = 64; // 256 bytes (16B aligned)
const CANARY_U32: u32 = 0xA55A_C33C;
const CANARY_F32_BITS: u32 = 0x7E5A_A5E7;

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

/// Generates deliberate colliding top-8 expert routing across `m_max` verify tokens:
///   - Heavy collisions across tokens (exercising P24/P56 parking and full CSR dedup)
///   - Includes boundary expert `E_TEST - 1` and distinct experts for single-pair fast paths.
fn fillCollidingRoutes(inds: []u32, scores: []u16, gate: []u16, m_max: usize, seed: u64) void {
    var st = seed;
    const hot = [_]u32{ 0, 3, 7, 15, @intCast(E_TEST - 1) };
    for (0..m_max) |m| {
        for (0..TOPK) |s| {
            const idx = m * TOPK + s;
            inds[idx] = if (s < 4)
                hot[(m + s) % hot.len]
            else if (s == 4)
                3 // collides across ALL tokens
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

    var seen: [MAX_SLICE_M * TOPK]bool = @splat(false);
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

/// Guarded scratch set with leading AND trailing canaries around `u_exp`, `u_off`, `u_pairs`,
/// `u_meta`, and `sw_ver` (sized strictly for `<= 8`-row verify slices!).
const GuardedVerifyScratch = struct {
    u_exp_backing: qs.Tensor,
    u_off_backing: qs.Tensor,
    u_pairs_backing: qs.Tensor,
    u_meta_backing: qs.Tensor,
    sw_backing: qs.Tensor,
    u_exp: qs.Tensor,
    u_off: qs.Tensor,
    u_pairs: qs.Tensor,
    u_meta: qs.Tensor,
    sw_ver: qs.Tensor,
    sw_len: usize,

    fn init(arena: *qs.Arena, inter: usize, ns: usize) !GuardedVerifyScratch {
        const sw_len = MAX_SLICE_M * (TOPK * inter + ns);
        const u_exp_backing = try arena.allocTensor(&.{GUARD_U32 + 64 + GUARD_U32}, .uint32);
        const u_off_backing = try arena.allocTensor(&.{GUARD_U32 + 65 + GUARD_U32}, .uint32);
        const u_pairs_backing = try arena.allocTensor(&.{GUARD_U32 + 64 + GUARD_U32}, .uint32);
        const u_meta_backing = try arena.allocTensor(&.{GUARD_U32 + 4 + GUARD_U32}, .uint32);
        const sw_backing = try arena.allocTensor(&.{@intCast(GUARD_F32 + sw_len + GUARD_F32)}, .float32);

        return .{
            .u_exp_backing = u_exp_backing,
            .u_off_backing = u_off_backing,
            .u_pairs_backing = u_pairs_backing,
            .u_meta_backing = u_meta_backing,
            .sw_backing = sw_backing,
            .u_exp = try u_exp_backing.sliceDim0(GUARD_U32, 64),
            .u_off = try u_off_backing.sliceDim0(GUARD_U32, 65),
            .u_pairs = try u_pairs_backing.sliceDim0(GUARD_U32, 64),
            .u_meta = try u_meta_backing.sliceDim0(GUARD_U32, 4),
            .sw_ver = try sw_backing.sliceDim0(GUARD_F32, @intCast(sw_len)),
            .sw_len = sw_len,
        };
    }

    fn poison(self: GuardedVerifyScratch) void {
        @memset(self.u_exp_backing.hostSlice(u32).?, CANARY_U32);
        @memset(self.u_off_backing.hostSlice(u32).?, CANARY_U32);
        @memset(self.u_pairs_backing.hostSlice(u32).?, CANARY_U32);
        @memset(self.u_meta_backing.hostSlice(u32).?, CANARY_U32);
        const sw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        @memset(sw_u32, CANARY_F32_BITS);
    }

    fn assertCanariesUntouched(self: GuardedVerifyScratch, label: []const u8) !void {
        try expectGuardUntouchedU32(self.u_exp_backing.hostSlice(u32).?[0..GUARD_U32], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_exp_backing.hostSlice(u32).?[GUARD_U32 + 64 ..], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_off_backing.hostSlice(u32).?[0..GUARD_U32], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_off_backing.hostSlice(u32).?[GUARD_U32 + 65 ..], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_pairs_backing.hostSlice(u32).?[0..GUARD_U32], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_pairs_backing.hostSlice(u32).?[GUARD_U32 + 64 ..], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_meta_backing.hostSlice(u32).?[0..GUARD_U32], CANARY_U32, label);
        try expectGuardUntouchedU32(self.u_meta_backing.hostSlice(u32).?[GUARD_U32 + 4 ..], CANARY_U32, label);
        const sw_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        try expectGuardUntouchedU32(sw_u32[0..GUARD_F32], CANARY_F32_BITS, label);
        try expectGuardUntouchedU32(sw_u32[GUARD_F32 + self.sw_len ..], CANARY_F32_BITS, label);
    }
};

fn expectGuardUntouchedU16(slice: []const u16, sentinel: u16, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != sentinel) {
            std.debug.print("  [GUARD CORRUPT u16 {s}] idx={d} got=0x{x:0>4} expected=0x{x:0>4}\n", .{ label, i, v, sentinel });
            return error.TestExpectedEqual;
        }
    }
}

fn expectGuardUntouchedU32(slice: []const u32, sentinel: u32, label: []const u8) !void {
    for (slice, 0..) |v, i| {
        if (v != sentinel) {
            std.debug.print("  [GUARD CORRUPT u32 {s}] idx={d} got=0x{x:0>8} expected=0x{x:0>8}\n", .{ label, i, v, sentinel });
            return error.TestExpectedEqual;
        }
    }
}

test "moe unified parity: HINT8 M=1 decode + M=2..8,9,12,16 verify dedup 0-ULP + prewarm + fail-closed M" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // N6: Prewarm every HINT8 unified MoE pipeline (18 total) before execution.
    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .hint8, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 18), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);

    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    fillBf16(x_all.hostSlice(u16).?, 0xA101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xA102);
    fillI8(w_gu.hostSlice(i8).?, 0xA103);
    fillF32(ws_gu.hostSlice(f32).?, 0xA104, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xA105);
    fillF32(ws_sgu.hostSlice(f32).?, 0xA106, 0.01);
    fillI8(w_dn.hostSlice(i8).?, 0xA107);
    fillF32(ws_dn.hostSlice(f32).?, 0xA108, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xA109);
    fillF32(ws_sdn.hostSlice(f32).?, 0xA10A, 0.01);

    // Scratch buffers for M=1 sequential ground truth (0..15).
    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const act_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const sw_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const out_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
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

    // Verify M = 2..8, 9, 12, 16 reusing strictly 8-row guarded scratch!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_ver = try arena.allocTensor(&.{ MAX_SLICE_M * (TOPK * INTER + NS_DIM) }, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ MAX_VERIFY_M + 1, H_DIM }, .bfloat16);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch.
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = bad_m,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_all,
            .inds = inds_all,
            .scores = scores_all,
            .gate = gate_all,
            .u_exp = scratch.u_exp,
            .u_off = scratch.u_off,
            .u_pairs = scratch.u_pairs,
            .u_meta = scratch.u_meta,
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = act_ver,
            .out = out_ver,
        }));
        enc.end();
        _ = try cb.commitAndWait();
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |m| {
        scratch.poison();
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .gate = try gate_all.sliceDim0(0, m),
            .u_exp = scratch.u_exp,
            .u_off = scratch.u_off,
            .u_pairs = scratch.u_pairs,
            .u_meta = scratch.u_meta,
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = act_ver,
            .out = try out_ver.sliceDim0(0, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try scratch.assertCanariesUntouched("hint8_verify_scratch");
        if (m <= MAX_SLICE_M) {
            try verifyRoutePackInvariants(
                inds_all.hostSlice(u32).?[0 .. m * TOPK],
                scratch.u_exp.hostSlice(u32).?,
                scratch.u_off.hostSlice(u32).?,
                scratch.u_pairs.hostSlice(u32).?,
                scratch.u_meta.hostSlice(u32).?,
                m,
            );
            const av = act_ver.hostSlice(u16).?;
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "hint8_s1_routed"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "hint8_s1_shared"));
        }
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "hint8_s2_out"));
        try expectGuardUntouchedU16(out_ver.hostSlice(u16).?[m * H_DIM ..], 0xDEAD, "hint8_out_tail");
    }
}

test "moe unified parity: HINT8 shared expert 0-ULP vs encodeGemv under canceling sums (B1)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M_CANC: usize = 8;
    const x_all = try arena.allocTensor(&.{ M_CANC, K_DIM }, .bfloat16);
    const inds_oor = try arena.allocTensor(&.{M_CANC * TOPK}, .uint32);
    const scores_zero = try arena.allocTensor(&.{M_CANC * TOPK}, .bfloat16);
    const gate_zero = try arena.allocTensor(&.{M_CANC}, .bfloat16);

    const w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
    const w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    // Construct deliberate canceling-sum activations & weights: large +/- magnitudes that nearly
    // cancel across the 16 lanes / blocks so ANY reduction-order discrepancy produces non-zero ULPs!
    {
        var st: u64 = 0xB1_C41C_0001;
        const xs = x_all.hostSlice(u16).?;
        for (0..M_CANC) |m| {
            for (0..K_DIM) |k| {
                const base: f32 = if (((k >> 4) & 1) == 0) 64.0 else -64.0;
                const eps: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0xFF)) - 128)) / 128.0) * 0.25;
                xs[m * K_DIM + k] = qs.f32ToBf16(base + eps);
            }
        }
        const ws1 = w_sgu.hostSlice(i8).?;
        for (0..2 * NS_DIM) |r| {
            for (0..K_DIM) |k| {
                const sgn: i8 = if (((k >> 3) & 1) == 0) 120 else -120;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                ws1[r * K_DIM + k] = sgn + d;
            }
        }
        const ws2 = w_sdn.hostSlice(i8).?;
        for (0..H_DIM) |r| {
            for (0..NS_DIM) |k| {
                const sgn: i8 = if (((k >> 3) & 1) == 0) 115 else -115;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                ws2[r * NS_DIM + k] = sgn + d;
            }
        }
    }
    fillF32(ws_sgu.hostSlice(f32).?, 0xB1_0002, 0.02);
    fillF32(ws_sdn.hostSlice(f32).?, 0xB1_0003, 0.02);
    fillI8(w_gu.hostSlice(i8).?, 0xB1_0004);
    fillF32(ws_gu.hostSlice(f32).?, 0xB1_0005, 0.01);
    fillI8(w_dn.hostSlice(i8).?, 0xB1_0006);
    fillF32(ws_dn.hostSlice(f32).?, 0xB1_0007, 0.01);

    // Out-of-range routed IDs isolate the shared expert cleanly in S2 (`sigmoid(0.0) == 0.5` exact).
    @memset(inds_oor.hostSlice(u32).?, @intCast(E_TEST));
    @memset(scores_zero.hostSlice(u16).?, 0);
    @memset(gate_zero.hostSlice(u16).?, 0);

    // Reference: served `encodeGemv` (S1 gate+up) -> `encodeSwigluRot` -> `encodeGemv` (S2 down).
    const y1_ref = try arena.allocTensor(&.{ M_CANC, 2 * NS_DIM }, .bfloat16);
    const act_sh_ref = try arena.allocTensor(&.{ M_CANC, NS_DIM }, .bfloat16);
    const out_sh_ref = try arena.allocTensor(&.{ M_CANC, H_DIM }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_all,
            .w_q = w_sgu,
            .w_s = ws_sgu,
            .y_out = y1_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{
            .y1 = y1_ref,
            .act_rot = act_sh_ref,
        });
        enc.memoryBarrierBuffers();
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = act_sh_ref,
            .w_q = w_sdn,
            .w_s = ws_sdn,
            .y_out = out_sh_ref,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const expected_out = try std.testing.allocator.alloc(u16, M_CANC * H_DIM);
    defer std.testing.allocator.free(expected_out);
    for (out_sh_ref.hostSlice(u16).?, 0..) |bval, i| {
        expected_out[i] = qs.f32ToBf16(0.5 * qs.bf16ToF32(bval));
    }

    // Check M = 1 Decode S1 & S2 against `encodeGemv` at 0 ULP!
    const act_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const sw_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const out_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    for (0..M_CANC) |r| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .k_dim = K_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(r, 1),
            .inds = try inds_oor.sliceDim0(r * TOPK, TOPK),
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
            .inds = try inds_oor.sliceDim0(r * TOPK, TOPK),
            .scores = try scores_zero.sliceDim0(r * TOPK, TOPK),
            .gate = try gate_zero.sliceDim0(r, 1),
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = out_one,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[r * NS_DIM ..][0..NS_DIM],
            act_one.hostSlice(u16).?[TOPK * INTER ..][0..NS_DIM],
            "b1_hint8_m1_shared_s1_vs_gemv",
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[r * H_DIM ..][0..H_DIM],
            out_one.hostSlice(u16).?,
            "b1_hint8_m1_shared_s2_vs_gemv",
        ));
    }

    // Check M = 2, 4, 8 Verify S1 & S2 (including hoisted W_sdn!) against `encodeGemv` at 0 ULP!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_ver = try arena.allocTensor(&.{ MAX_SLICE_M * (TOPK * INTER + NS_DIM) }, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ M_CANC, H_DIM }, .bfloat16);
    for ([_]usize{ 2, 4, 8 }) |m| {
        scratch.poison();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_oor.sliceDim0(0, m * TOPK),
            .scores = try scores_zero.sliceDim0(0, m * TOPK),
            .gate = try gate_zero.sliceDim0(0, m),
            .u_exp = scratch.u_exp,
            .u_off = scratch.u_off,
            .u_pairs = scratch.u_pairs,
            .u_meta = scratch.u_meta,
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = act_ver,
            .out = try out_ver.sliceDim0(0, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try scratch.assertCanariesUntouched("b1_hint8_shared_scratch");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[0 .. m * NS_DIM],
            act_ver.hostSlice(u16).?[m * TOPK * INTER ..][0 .. m * NS_DIM],
            "b1_hint8_ver_shared_s1_vs_gemv",
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[0 .. m * H_DIM],
            out_ver.hostSlice(u16).?[0 .. m * H_DIM],
            "b1_hint8_ver_shared_s2_vs_gemv",
        ));
    }
}

test "moe unified parity: HINT4L M=1 == served Hint4lDecode + M=2..8,9,12,16 verify dedup 0-ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .hint4l, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 18), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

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
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xB202);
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

    const y1_ref = try arena.allocTensor(&.{ TOPK + 1, 2 * INTER }, .bfloat16);
    const act_ref_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_ref_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const sw_u_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const act_u_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_u_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
        gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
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

        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_ref_one.hostSlice(u16).?, act_u_one.hostSlice(u16).?, "hint4l_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, out_u_one.hostSlice(u16).?, "hint4l_m1_out_vs_served"));

        const act_s = act_u_one.hostSlice(u16).?;
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_u_one.hostSlice(u16).?);
    }

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_ver = try arena.allocTensor(&.{ MAX_SLICE_M * (TOPK * INTER + NS_DIM) }, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ MAX_VERIFY_M + 1, H_DIM }, .bfloat16);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |m| {
        scratch.poison();
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .gate = try gate_all.sliceDim0(0, m),
            .u_exp = scratch.u_exp,
            .u_off = scratch.u_off,
            .u_pairs = scratch.u_pairs,
            .u_meta = scratch.u_meta,
            .w_gu_q = w_gu,
            .w_gu_ms = ms_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_ms = ms_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = act_ver,
            .out = try out_ver.sliceDim0(0, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try scratch.assertCanariesUntouched("hint4l_verify_scratch");
        if (m <= MAX_SLICE_M) {
            const av = act_ver.hostSlice(u16).?;
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "hint4l_ver_s1_routed"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "hint4l_ver_s1_shared"));
        }
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "hint4l_ver_s2_out"));
        try expectGuardUntouchedU16(out_ver.hostSlice(u16).?[m * H_DIM ..], 0xDEAD, "hint4l_out_tail");
    }
}

test "moe unified parity: oQ4e M=1 == served MlxAffineMoeDecode + M=2..8,9,12,16 verify dedup 0-ULP" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .oq4e, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 17), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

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
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, MAX_VERIFY_M, 0xC302);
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

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for (0..MAX_VERIFY_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
        @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
        @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);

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

        try std.testing.expectEqual(scratch_ref_one.hostSlice(u16).?[TOPK * INTER + NS_DIM], gate_one.hostSlice(u16).?[0]);
        gate_all.hostSlice(u16).?[r] = gate_one.hostSlice(u16).?[0];
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(scratch_ref_one.hostSlice(u16).?[0 .. TOPK * INTER + NS_DIM], act_u_one.hostSlice(u16).?, "oq4e_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, out_u_one.hostSlice(u16).?, "oq4e_m1_out_vs_served"));

        const act_s = act_u_one.hostSlice(u16).?;
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_u_one.hostSlice(u16).?);
    }

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_ver = try arena.allocTensor(&.{MAX_SLICE_M * (TOPK * INTER + NS_DIM)}, .bfloat16);
    const gate_ver = try arena.allocTensor(&.{MAX_VERIFY_M + 1}, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ MAX_VERIFY_M + 1, H_DIM }, .bfloat16);

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |m| {
        scratch.poison();
        @memset(act_ver.hostSlice(u16).?, 0xDEAD);
        @memset(gate_ver.hostSlice(u16).?, 0xDEAD);
        @memset(out_ver.hostSlice(u16).?, 0xDEAD);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .m_rows = @intCast(m),
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, m),
            .inds = try inds_all.sliceDim0(0, m * TOPK),
            .scores = try scores_all.sliceDim0(0, m * TOPK),
            .gate = try gate_ver.sliceDim0(0, m),
            .u_exp = scratch.u_exp,
            .u_off = scratch.u_off,
            .u_pairs = scratch.u_pairs,
            .u_meta = scratch.u_meta,
            .w_gu_q = w_gu_q,
            .w_gu_scales = w_gu_s,
            .w_gu_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .g_w_q = g_w_q,
            .g_w_scales = g_w_s,
            .g_w_biases = g_w_b,
            .w_dn_q = w_dn_q,
            .w_dn_scales = w_dn_s,
            .w_dn_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .act_scratch = act_ver,
            .out = try out_ver.sliceDim0(0, m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try scratch.assertCanariesUntouched("oq4e_verify_scratch");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(gate_all.hostSlice(u16).?[0..m], gate_ver.hostSlice(u16).?[0..m], "oq4e_ver_folded_gate"));
        if (m <= MAX_SLICE_M) {
            const av = act_ver.hostSlice(u16).?;
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "oq4e_ver_s1_routed"));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "oq4e_ver_s1_shared"));
        }
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "oq4e_ver_s2_out"));
        try expectGuardUntouchedU16(gate_ver.hostSlice(u16).?[m..], 0xDEAD, "oq4e_gate_tail");
        try expectGuardUntouchedU16(out_ver.hostSlice(u16).?[m * H_DIM ..], 0xDEAD, "oq4e_out_tail");
    }
}

const RoutePattern = enum {
    zero_shared,
    four_shared,
    eight_shared,
    all_equal_7,
    oor_with_inf_nan,
};

fn fillRoutePattern(pattern: RoutePattern, inds: []u32, scores: []u16, gate: []u16, seed: u64) void {
    var st = seed;
    for (0..MAX_SLICE_M) |m| {
        for (0..TOPK) |s| {
            const idx = m * TOPK + s;
            inds[idx] = switch (pattern) {
                .zero_shared => @intCast((m * TOPK + s) % E_TEST),
                .four_shared => if (s < 4) @intCast(s * 3 + 1) else @intCast((16 + m * 4 + (s - 4)) % E_TEST),
                .eight_shared => @intCast(s * 3 + 2),
                .all_equal_7 => 7,
                // N5: Out-of-range expert IDs (both unique & colliding across tokens, including parked followers!)
                // paired with finite, +Inf (0x7F80), -Inf (0xFF80), and qNaN (0x7FC0) scores!
                .oor_with_inf_nan => if (s == 1)
                    @intCast(E_TEST) // colliding OOR ID across all tokens -> parked follower!
                else if (s == 5)
                    @intCast(E_TEST + 10 + m) // distinct OOR ID per token
                else
                    @intCast((m + s * 3) % E_TEST),
            };
            if (pattern == .oor_with_inf_nan and (s == 1 or s == 5)) {
                scores[idx] = switch ((m + s) % 3) {
                    0 => 0x7F80, // +Inf bf16
                    1 => 0x7FC0, // qNaN bf16
                    else => 0xFF80, // -Inf bf16
                };
            } else {
                const r = splitmix64(&st);
                const w: f32 = 0.05 + (@as(f32, @floatFromInt(r & 0x3FF)) / 1024.0) * 0.25;
                scores[idx] = qs.f32ToBf16(w);
            }
        }
        const rg = splitmix64(&st);
        const gl: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(rg & 0xFFFF)) - 32768)) / 32768.0) * 2.0;
        gate[m] = qs.f32ToBf16(gl);
    }
}

test "moe unified parity: 0/4/8-shared, overflow, OOR+Inf/NaN (N5), and guard canaries across HINT4L, HINT8, oQ4e" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_SLICE_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_SLICE_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_SLICE_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_SLICE_M}, .bfloat16);

    const h4_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 2 }, .uint8);
    const h4_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .uint64);
    const h4_ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, NB_K }, .float32);
    const h4_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 2 }, .uint8);
    const h4_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const h4_ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);

    const h8_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM }, .int8);
    const h8_ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER }, .float32);
    const h8_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER }, .int8);
    const h8_ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_DIM, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_DIM }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_DIM }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);

    const oq_w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const oq_w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const oq_sg_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_sg_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_sg_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const oq_su_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_su_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const oq_w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const oq_w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const oq_sd_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const oq_sd_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_sd_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const oq_g_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const oq_g_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const oq_g_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xD401, 0.5);
    fillU8(h4_w_gu.hostSlice(u8).?, 0xD402);
    fillU64(h4_ms_gu.hostSlice(u64).?, 0xD403);
    fillF32(h4_ws_gu.hostSlice(f32).?, 0xD404, 0.01);
    fillU8(h4_w_dn.hostSlice(u8).?, 0xD405);
    fillU64(h4_ms_dn.hostSlice(u64).?, 0xD406);
    fillF32(h4_ws_dn.hostSlice(f32).?, 0xD407, 0.01);
    fillI8(h8_w_gu.hostSlice(i8).?, 0xD408);
    fillF32(h8_ws_gu.hostSlice(f32).?, 0xD409, 0.01);
    fillI8(h8_w_dn.hostSlice(i8).?, 0xD40A);
    fillF32(h8_ws_dn.hostSlice(f32).?, 0xD40B, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xD40C);
    fillF32(ws_sgu.hostSlice(f32).?, 0xD40D, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xD40E);
    fillF32(ws_sdn.hostSlice(f32).?, 0xD40F, 0.01);
    fillU32(oq_w_gu_q.hostSlice(u32).?, 0xD410);
    fillBf16(oq_w_gu_s.hostSlice(u16).?, 0xD411, 0.02);
    fillBf16(oq_w_gu_b.hostSlice(u16).?, 0xD412, 0.02);
    fillU32(oq_sg_q.hostSlice(u32).?, 0xD413);
    fillBf16(oq_sg_s.hostSlice(u16).?, 0xD414, 0.01);
    fillBf16(oq_sg_b.hostSlice(u16).?, 0xD415, 0.01);
    fillU32(oq_su_q.hostSlice(u32).?, 0xD416);
    fillBf16(oq_su_s.hostSlice(u16).?, 0xD417, 0.01);
    fillBf16(oq_su_b.hostSlice(u16).?, 0xD418, 0.01);
    fillU32(oq_w_dn_q.hostSlice(u32).?, 0xD419);
    fillBf16(oq_w_dn_s.hostSlice(u16).?, 0xD41A, 0.02);
    fillBf16(oq_w_dn_b.hostSlice(u16).?, 0xD41B, 0.02);
    fillU32(oq_sd_q.hostSlice(u32).?, 0xD41C);
    fillBf16(oq_sd_s.hostSlice(u16).?, 0xD41D, 0.01);
    fillBf16(oq_sd_b.hostSlice(u16).?, 0xD41E, 0.01);
    fillU32(oq_g_q.hostSlice(u32).?, 0xD41F);
    fillBf16(oq_g_s.hostSlice(u16).?, 0xD420, 0.01);
    fillBf16(oq_g_b.hostSlice(u16).?, 0xD421, 0.01);

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const sw_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .float32);
    const act_one = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_ver = try arena.allocTensor(&.{ (MAX_SLICE_M + 1) * (TOPK + 1), INTER }, .bfloat16);
    const gate_ver = try arena.allocTensor(&.{MAX_SLICE_M + 1}, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ MAX_SLICE_M + 1, H_DIM }, .bfloat16);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_gate = try std.testing.allocator.alloc(u16, MAX_SLICE_M);
    defer std.testing.allocator.free(ref_gate);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_SLICE_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    const patterns = [_]RoutePattern{ .all_equal_7, .zero_shared, .four_shared, .eight_shared, .oor_with_inf_nan };
    const packs = [_]moe_u.Pack{ .hint4l, .hint8, .oq4e };

    for (patterns, 0..) |pat, pi| {
        fillRoutePattern(pat, inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xE500 + @as(u64, pi));

        for (packs) |pk| {
            for (0..MAX_SLICE_M) |r| {
                @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
                @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
                @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
                gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                switch (pk) {
                    .hint4l => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint4l,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = h4_w_gu,
                            .w_ms = h4_ms_gu,
                            .w_s = h4_ws_gu,
                            .w_sgu = w_sgu,
                            .ws_sgu = ws_sgu,
                            .sw_scratch_f32 = sw_one,
                            .act_out = act_one,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint4l,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = act_one,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = gate_one,
                            .w_q = h4_w_dn,
                            .w_ms = h4_ms_dn,
                            .w_s = h4_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = out_one,
                        });
                    },
                    .hint8 => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint8,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = h8_w_gu,
                            .w_s = h8_ws_gu,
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
                            .w_q = h8_w_dn,
                            .w_s = h8_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = out_one,
                        });
                    },
                    .oq4e => {
                        _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .oq4e,
                            .k_dim = K_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .x_in = x_one,
                            .inds = inds_one,
                            .w_q = oq_w_gu_q,
                            .w_scales = oq_w_gu_s,
                            .w_biases = oq_w_gu_b,
                            .sg_w_q = oq_sg_q,
                            .sg_w_scales = oq_sg_s,
                            .sg_w_biases = oq_sg_b,
                            .su_w_q = oq_su_q,
                            .su_w_scales = oq_su_s,
                            .su_w_biases = oq_su_b,
                            .g_w_q = oq_g_q,
                            .g_w_scales = oq_g_s,
                            .g_w_biases = oq_g_b,
                            .gate_out = gate_one,
                            .act_out = act_one,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .oq4e,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = act_one,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = gate_one,
                            .w_q = oq_w_dn_q,
                            .w_scales = oq_w_dn_s,
                            .w_biases = oq_w_dn_b,
                            .sd_w_q = oq_sd_q,
                            .sd_w_scales = oq_sd_s,
                            .sd_w_biases = oq_sd_b,
                            .out = out_one,
                        });
                    },
                }
                enc.end();
                _ = try cb.commitAndWait();

                const act_s = act_one.hostSlice(u16).?;
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                ref_gate[r] = gate_one.hostSlice(u16).?[0];
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_one.hostSlice(u16).?);
            }

            const ms: []const usize = if (pat == .oor_with_inf_nan) &[_]usize{ 2, 4, 8 } else &[_]usize{ 2, 3, 4, 5, 6, 7, 8 };
            for (ms) |m| {
                const SENTINEL: u16 = 0xBEEF;
                scratch.poison();
                @memset(act_ver.hostSlice(u16).?, SENTINEL);
                @memset(gate_ver.hostSlice(u16).?, SENTINEL);
                @memset(out_ver.hostSlice(u16).?, SENTINEL);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pk,
                    .m_rows = @intCast(m),
                    .k_dim = K_DIM,
                    .h_dim = H_DIM,
                    .inter = INTER,
                    .ns = NS_DIM,
                    .e_dim = E_TEST,
                    .x_in = try x_all.sliceDim0(0, m),
                    .inds = try inds_all.sliceDim0(0, m * TOPK),
                    .scores = try scores_all.sliceDim0(0, m * TOPK),
                    .gate = if (pk == .oq4e) try gate_ver.sliceDim0(0, m) else try gate_all.sliceDim0(0, m),
                    .u_exp = scratch.u_exp,
                    .u_off = scratch.u_off,
                    .u_pairs = scratch.u_pairs,
                    .u_meta = scratch.u_meta,
                    .w_gu_q = switch (pk) {
                        .hint4l => h4_w_gu,
                        .hint8 => h8_w_gu,
                        .oq4e => oq_w_gu_q,
                    },
                    .w_gu_ms = if (pk == .hint4l) h4_ms_gu else null,
                    .w_gu_s = switch (pk) {
                        .hint4l => h4_ws_gu,
                        .hint8 => h8_ws_gu,
                        .oq4e => null,
                    },
                    .w_gu_scales = if (pk == .oq4e) oq_w_gu_s else null,
                    .w_gu_biases = if (pk == .oq4e) oq_w_gu_b else null,
                    .w_sgu = if (pk != .oq4e) w_sgu else null,
                    .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                    .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                    .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                    .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                    .su_w_q = if (pk == .oq4e) oq_su_q else null,
                    .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                    .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                    .g_w_q = if (pk == .oq4e) oq_g_q else null,
                    .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                    .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                    .w_dn_q = switch (pk) {
                        .hint4l => h4_w_dn,
                        .hint8 => h8_w_dn,
                        .oq4e => oq_w_dn_q,
                    },
                    .w_dn_ms = if (pk == .hint4l) h4_ms_dn else null,
                    .w_dn_s = switch (pk) {
                        .hint4l => h4_ws_dn,
                        .hint8 => h8_ws_dn,
                        .oq4e => null,
                    },
                    .w_dn_scales = if (pk == .oq4e) oq_w_dn_s else null,
                    .w_dn_biases = if (pk == .oq4e) oq_w_dn_b else null,
                    .w_sdn = if (pk != .oq4e) w_sdn else null,
                    .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                    .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                    .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                    .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                    .sw_scratch_f32 = if (pk != .oq4e) scratch.sw_ver else null,
                    .act_scratch = try act_ver.sliceDim0(0, m * (TOPK + 1)),
                    .out = try out_ver.sliceDim0(0, m),
                });
                enc.end();
                _ = try cb.commitAndWait();

                try scratch.assertCanariesUntouched("matrix_verify_scratch");
                try verifyRoutePackInvariants(
                    inds_all.hostSlice(u32).?[0 .. m * TOPK],
                    scratch.u_exp.hostSlice(u32).?,
                    scratch.u_off.hostSlice(u32).?,
                    scratch.u_pairs.hostSlice(u32).?,
                    scratch.u_meta.hostSlice(u32).?,
                    m,
                );

                const av = act_ver.hostSlice(u16).?;
                const ov = out_ver.hostSlice(u16).?;
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_routed_act[0 .. m * TOPK * INTER], av[0 .. m * TOPK * INTER], "matrix_s1_routed"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "matrix_s1_shared"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], ov[0 .. m * H_DIM], "matrix_s2_out"));
                // N5: For HINT8/HINT4L, OOR IDs with +Inf/NaN scores MUST skip fma and stay finite!
                if (pat == .oor_with_inf_nan and pk != .oq4e) {
                    for (ov[0 .. m * H_DIM]) |bval| {
                        try std.testing.expect(std.math.isFinite(qs.bf16ToF32(bval)));
                    }
                }
                if (pk == .oq4e) {
                    const gv = gate_ver.hostSlice(u16).?;
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_gate[0..m], gv[0..m], "matrix_oq4e_gate"));
                    try expectGuardUntouchedU16(gv[m..], SENTINEL, "matrix_oq4e_gate_tail");
                }
                try expectGuardUntouchedU16(av[m * (TOPK * INTER + NS_DIM) ..], SENTINEL, "matrix_act_tail");
                try expectGuardUntouchedU16(ov[m * H_DIM ..], SENTINEL, "matrix_out_tail");
            }
        }
    }
}

test "moe unified parity: ns != inter (inter=512, ns=256) 0-ULP across HINT8, HINT4L, oQ4e (N8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    const INTER_T: usize = 512;
    const NS_T: usize = 256;
    const NB_S_T: usize = NS_T / 256;
    const M_MAX_T: usize = 12;

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ M_MAX_T, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{M_MAX_T * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{M_MAX_T * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{M_MAX_T}, .bfloat16);

    const h4_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 2 }, .uint8);
    const h4_ms_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, NB_K }, .uint64);
    const h4_ws_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, NB_K }, .float32);
    const h4_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 2 }, .uint8);
    const h4_ms_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .uint64);
    const h4_ws_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, NB_I }, .float32);

    const h8_w_gu = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM }, .int8);
    const h8_ws_gu = try arena.allocTensor(&.{ E_TEST, NB_K, 2 * INTER_T }, .float32);
    const h8_w_dn = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T }, .int8);
    const h8_ws_dn = try arena.allocTensor(&.{ E_TEST, NB_I, H_DIM }, .float32);
    const w_sgu = try arena.allocTensor(&.{ 2 * NS_T, K_DIM }, .int8);
    const ws_sgu = try arena.allocTensor(&.{ NB_K, 2 * NS_T }, .float32);
    const w_sdn = try arena.allocTensor(&.{ H_DIM, NS_T }, .int8);
    const ws_sdn = try arena.allocTensor(&.{ NB_S_T, H_DIM }, .float32);

    const oq_w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 8 }, .uint32);
    const oq_w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 64 }, .bfloat16);
    const oq_w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER_T, K_DIM / 64 }, .bfloat16);
    const oq_sg_q = try arena.allocTensor(&.{ NS_T, K_DIM / 4 }, .uint32);
    const oq_sg_s = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_sg_b = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_su_q = try arena.allocTensor(&.{ NS_T, K_DIM / 4 }, .uint32);
    const oq_su_s = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_su_b = try arena.allocTensor(&.{ NS_T, K_DIM / 128 }, .bfloat16);
    const oq_w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 8 }, .uint32);
    const oq_w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 64 }, .bfloat16);
    const oq_w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER_T / 64 }, .bfloat16);
    const oq_sd_q = try arena.allocTensor(&.{ H_DIM, NS_T / 4 }, .uint32);
    const oq_sd_s = try arena.allocTensor(&.{ H_DIM, NS_T / 128 }, .bfloat16);
    const oq_sd_b = try arena.allocTensor(&.{ H_DIM, NS_T / 128 }, .bfloat16);
    const oq_g_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const oq_g_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const oq_g_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0xF101, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, M_MAX_T, 0xF102);
    fillU8(h4_w_gu.hostSlice(u8).?, 0xF103);
    fillU64(h4_ms_gu.hostSlice(u64).?, 0xF104);
    fillF32(h4_ws_gu.hostSlice(f32).?, 0xF105, 0.01);
    fillU8(h4_w_dn.hostSlice(u8).?, 0xF106);
    fillU64(h4_ms_dn.hostSlice(u64).?, 0xF107);
    fillF32(h4_ws_dn.hostSlice(f32).?, 0xF108, 0.01);
    fillI8(h8_w_gu.hostSlice(i8).?, 0xF109);
    fillF32(h8_ws_gu.hostSlice(f32).?, 0xF10A, 0.01);
    fillI8(h8_w_dn.hostSlice(i8).?, 0xF10B);
    fillF32(h8_ws_dn.hostSlice(f32).?, 0xF10C, 0.01);
    fillI8(w_sgu.hostSlice(i8).?, 0xF10D);
    fillF32(ws_sgu.hostSlice(f32).?, 0xF10E, 0.01);
    fillI8(w_sdn.hostSlice(i8).?, 0xF10F);
    fillF32(ws_sdn.hostSlice(f32).?, 0xF110, 0.01);
    fillU32(oq_w_gu_q.hostSlice(u32).?, 0xF111);
    fillBf16(oq_w_gu_s.hostSlice(u16).?, 0xF112, 0.02);
    fillBf16(oq_w_gu_b.hostSlice(u16).?, 0xF113, 0.02);
    fillU32(oq_sg_q.hostSlice(u32).?, 0xF114);
    fillBf16(oq_sg_s.hostSlice(u16).?, 0xF115, 0.01);
    fillBf16(oq_sg_b.hostSlice(u16).?, 0xF116, 0.01);
    fillU32(oq_su_q.hostSlice(u32).?, 0xF117);
    fillBf16(oq_su_s.hostSlice(u16).?, 0xF118, 0.01);
    fillBf16(oq_su_b.hostSlice(u16).?, 0xF119, 0.01);
    fillU32(oq_w_dn_q.hostSlice(u32).?, 0xF11A);
    fillBf16(oq_w_dn_s.hostSlice(u16).?, 0xF11B, 0.02);
    fillBf16(oq_w_dn_b.hostSlice(u16).?, 0xF11C, 0.02);
    fillU32(oq_sd_q.hostSlice(u32).?, 0xF11D);
    fillBf16(oq_sd_s.hostSlice(u16).?, 0xF11E, 0.01);
    fillBf16(oq_sd_b.hostSlice(u16).?, 0xF11F, 0.01);
    fillU32(oq_g_q.hostSlice(u32).?, 0xF120);
    fillBf16(oq_g_s.hostSlice(u16).?, 0xF121, 0.01);
    fillBf16(oq_g_b.hostSlice(u16).?, 0xF122, 0.01);

    const sw_one = try arena.allocTensor(&.{TOPK * INTER_T + NS_T}, .float32);
    const act_one = try arena.allocTensor(&.{TOPK * INTER_T + NS_T}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const out_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER_T, NS_T);
    const act_ver = try arena.allocTensor(&.{MAX_SLICE_M * (TOPK * INTER_T + NS_T)}, .bfloat16);
    const gate_ver = try arena.allocTensor(&.{M_MAX_T + 1}, .bfloat16);
    const out_ver = try arena.allocTensor(&.{ M_MAX_T + 1, H_DIM }, .bfloat16);

    const ref_out = try std.testing.allocator.alloc(u16, M_MAX_T * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for ([_]moe_u.Pack{ .hint8, .hint4l, .oq4e }) |pk| {
        for (0..M_MAX_T) |r| {
            gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .k_dim = K_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(r, 1),
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .w_q = switch (pk) {
                    .hint4l => h4_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_ms = if (pk == .hint4l) h4_ms_gu else null,
                .w_s = switch (pk) {
                    .hint4l => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .gate_out = if (pk == .oq4e) gate_one else null,
                .sw_scratch_f32 = if (pk != .oq4e) sw_one else null,
                .act_out = act_one,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .h_dim = H_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .act_in = act_one,
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                .gate = gate_one,
                .w_q = switch (pk) {
                    .hint4l => h4_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_ms = if (pk == .hint4l) h4_ms_dn else null,
                .w_s = switch (pk) {
                    .hint4l => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .out = out_one,
            });
            enc.end();
            _ = try cb.commitAndWait();

            @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_one.hostSlice(u16).?);
        }

        for ([_]usize{ 2, 4, 8, 12 }) |m| {
            scratch.poison();
            @memset(out_ver.hostSlice(u16).?, 0xDEAD);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .m_rows = @intCast(m),
                .k_dim = K_DIM,
                .h_dim = H_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .x_in = try x_all.sliceDim0(0, m),
                .inds = try inds_all.sliceDim0(0, m * TOPK),
                .scores = try scores_all.sliceDim0(0, m * TOPK),
                .gate = if (pk == .oq4e) try gate_ver.sliceDim0(0, m) else try gate_all.sliceDim0(0, m),
                .u_exp = scratch.u_exp,
                .u_off = scratch.u_off,
                .u_pairs = scratch.u_pairs,
                .u_meta = scratch.u_meta,
                .w_gu_q = switch (pk) {
                    .hint4l => h4_w_gu,
                    .hint8 => h8_w_gu,
                    .oq4e => oq_w_gu_q,
                },
                .w_gu_ms = if (pk == .hint4l) h4_ms_gu else null,
                .w_gu_s = switch (pk) {
                    .hint4l => h4_ws_gu,
                    .hint8 => h8_ws_gu,
                    .oq4e => null,
                },
                .w_gu_scales = if (pk == .oq4e) oq_w_gu_s else null,
                .w_gu_biases = if (pk == .oq4e) oq_w_gu_b else null,
                .w_sgu = if (pk != .oq4e) w_sgu else null,
                .ws_sgu = if (pk != .oq4e) ws_sgu else null,
                .sg_w_q = if (pk == .oq4e) oq_sg_q else null,
                .sg_w_scales = if (pk == .oq4e) oq_sg_s else null,
                .sg_w_biases = if (pk == .oq4e) oq_sg_b else null,
                .su_w_q = if (pk == .oq4e) oq_su_q else null,
                .su_w_scales = if (pk == .oq4e) oq_su_s else null,
                .su_w_biases = if (pk == .oq4e) oq_su_b else null,
                .g_w_q = if (pk == .oq4e) oq_g_q else null,
                .g_w_scales = if (pk == .oq4e) oq_g_s else null,
                .g_w_biases = if (pk == .oq4e) oq_g_b else null,
                .w_dn_q = switch (pk) {
                    .hint4l => h4_w_dn,
                    .hint8 => h8_w_dn,
                    .oq4e => oq_w_dn_q,
                },
                .w_dn_ms = if (pk == .hint4l) h4_ms_dn else null,
                .w_dn_s = switch (pk) {
                    .hint4l => h4_ws_dn,
                    .hint8 => h8_ws_dn,
                    .oq4e => null,
                },
                .w_dn_scales = if (pk == .oq4e) oq_w_dn_s else null,
                .w_dn_biases = if (pk == .oq4e) oq_w_dn_b else null,
                .w_sdn = if (pk != .oq4e) w_sdn else null,
                .ws_sdn = if (pk != .oq4e) ws_sdn else null,
                .sd_w_q = if (pk == .oq4e) oq_sd_q else null,
                .sd_w_scales = if (pk == .oq4e) oq_sd_s else null,
                .sd_w_biases = if (pk == .oq4e) oq_sd_b else null,
                .sw_scratch_f32 = if (pk != .oq4e) scratch.sw_ver else null,
                .act_scratch = act_ver,
                .out = try out_ver.sliceDim0(0, m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            try scratch.assertCanariesUntouched("ns_ne_inter_scratch");
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.hostSlice(u16).?[0 .. m * H_DIM], "ns_ne_inter_s2_out"));
            try expectGuardUntouchedU16(out_ver.hostSlice(u16).?[m * H_DIM ..], 0xDEAD, "ns_ne_inter_out_tail");
        }
    }
}
