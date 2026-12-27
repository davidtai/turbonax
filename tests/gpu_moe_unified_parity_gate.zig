// SPDX-License-Identifier: Apache-2.0
//! Epic `quicksilver-ai/qwen4#208` Slice 4: GPU 0-ULP Parity & Row-Invariance Gate
//! (`M = 1` Decode AND `M = 2..16` Single-Owner `encodeMoeUnifiedVerify` == Sequential `M = 1`)
//! for ALL THREE packs:
//!   1. HINT8  (`MoeHint8Decoder` + `MoeHint8SharedDecoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP `M = 2..16` == `M = 1`, AND 0-ULP shared expert S1/S2 directly
//!        against `turbonax_nax_int8.encodeGemv` even under canceling sums (B1)!
//!   2. HINT4L (`MoeHint4lDecoder` + `MoeHint4lSharedI8Decoder` + `Fwht256RotEpilogue`)
//!      — proves 0-ULP vs served `encodeHint4lMoeDecodeS1SharedFast` + `encodeSwigluRot` +
//!        `encodeHint4lMoeDecodeS2WsumInlineShared` at `M = 1`, AND 0-ULP `M = 2..16` == `M = 1`!
//!   3. oQ4e   (`MoeAffineQ4G64Decoder` + `MoeAffineQ8G128SharedDecoder` + `Bf16IdentityEpilogue`)
//!      — proves 0-ULP vs served `nax_bf16.moe_decode` (`encodeGateUp` + `encodeDownCombine`)
//!        at `M = 1`, AND 0-ULP `M = 2..16` == `M = 1`!
//!   4. Edge-case & safety gates (N5, N8):
//!      - `ns != inter` (`inter = 512, ns = 256`) across all 3 packs
//!      - Out-of-range expert IDs (`id >= E`, including `+Inf` / `NaN` scores and duplicate IDs)
//!      - Leading + trailing guard canaries around `sw_ver`, `act_ver`, `out_ver`
//!      - Form-1 oQ4e dense BF16 gate (`g_w_bf16`) 0-ULP parity and fail-closed mutual-exclusion checks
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

const GUARD_U16: usize = 64; // 128 bytes (16B aligned)
const GUARD_F32: usize = 64; // 256 bytes (16B aligned)
const CANARY_U16: u16 = 0xDEAD;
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
///   - Heavy collisions across tokens (shared expert reuse across Form-2/Form-1 verify rows)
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

/// Guarded Form-2 SwiGLU F32 scratch with leading AND trailing canaries around `sw_ver`
/// (sized for full native `M = 1..16` verify windows).
const GuardedVerifyScratch = struct {
    sw_backing: qs.Tensor,
    sw_ver: qs.Tensor,
    sw_len: usize,

    fn init(arena: *qs.Arena, inter: usize, ns: usize) !GuardedVerifyScratch {
        const sw_len = MAX_VERIFY_M * (TOPK * inter + ns);
        const sw_backing = try arena.allocTensor(&.{@intCast(GUARD_F32 + sw_len + GUARD_F32)}, .float32);

        return .{
            .sw_backing = sw_backing,
            .sw_ver = try sw_backing.sliceDim0(GUARD_F32, @intCast(sw_len)),
            .sw_len = sw_len,
        };
    }

    fn poison(self: GuardedVerifyScratch) void {
        const sw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        @memset(sw_u32, CANARY_F32_BITS);
    }

    fn assertHeadTail(self: GuardedVerifyScratch, used_elems: usize, label: []const u8) !void {
        const sw_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        try expectGuardUntouchedU32(sw_u32[0..GUARD_F32], CANARY_F32_BITS, label);
        try expectGuardUntouchedU32(sw_u32[GUARD_F32 + used_elems ..], CANARY_F32_BITS, label);
    }
};

/// Leading + trailing guarded 1D BF16 buffer (`act_scratch`, `gate_ver`, etc.) with 16B-aligned payload.
const Guarded1dBf16 = struct {
    backing: qs.Tensor,
    cap: usize,

    fn init(arena: *qs.Arena, cap: usize) !Guarded1dBf16 {
        return .{
            .backing = try arena.allocTensor(&.{@intCast(GUARD_U16 + cap + GUARD_U16)}, .bfloat16),
            .cap = cap,
        };
    }

    fn slice(self: Guarded1dBf16, len: usize) !qs.Tensor {
        return self.backing.sliceDim0(GUARD_U16, len);
    }

    fn payload(self: Guarded1dBf16) []u16 {
        return self.backing.hostSlice(u16).?[GUARD_U16..][0..self.cap];
    }

    fn poison(self: Guarded1dBf16, sentinel: u16) void {
        @memset(self.backing.hostSlice(u16).?, sentinel);
    }

    fn assertHeadTail(self: Guarded1dBf16, used_len: usize, sentinel: u16, label: []const u8) !void {
        const s = self.backing.hostSlice(u16).?;
        try expectGuardUntouchedU16(s[0..GUARD_U16], sentinel, label);
        try expectGuardUntouchedU16(s[GUARD_U16 + used_len ..], sentinel, label);
    }
};

/// Leading + trailing guarded 2D BF16 `[rows, H_DIM]` output buffer (1 full head guard row + trailing rows).
const GuardedOutBf16 = struct {
    backing: qs.Tensor,
    max_rows: usize,
    cols: usize,

    fn init(arena: *qs.Arena, max_rows: usize, cols: usize) !GuardedOutBf16 {
        return .{
            .backing = try arena.allocTensor(&.{ @intCast(1 + max_rows + 1), @intCast(cols) }, .bfloat16),
            .max_rows = max_rows,
            .cols = cols,
        };
    }

    fn slice(self: GuardedOutBf16, rows: usize) !qs.Tensor {
        return self.backing.sliceDim0(1, rows);
    }

    fn payload(self: GuardedOutBf16) []u16 {
        return self.backing.hostSlice(u16).?[self.cols..][0 .. self.max_rows * self.cols];
    }

    fn poison(self: GuardedOutBf16, sentinel: u16) void {
        @memset(self.backing.hostSlice(u16).?, sentinel);
    }

    fn assertHeadTail(self: GuardedOutBf16, used_rows: usize, sentinel: u16, label: []const u8) !void {
        const s = self.backing.hostSlice(u16).?;
        try expectGuardUntouchedU16(s[0..self.cols], sentinel, label);
        try expectGuardUntouchedU16(s[(1 + used_rows) * self.cols ..], sentinel, label);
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

/// N13: Head + tail guarded scratch/output buffers for `M = 1` unified decode launches
/// (`sw_one`, `act_one`, `gate_one`, `out_one`).
const GuardedDecodeBufs = struct {
    sw_backing: qs.Tensor,
    sw_view: qs.Tensor,
    sw_len: usize,
    act: Guarded1dBf16,
    act_view: qs.Tensor,
    act_len: usize,
    gate: Guarded1dBf16,
    gate_view: qs.Tensor,
    out: GuardedOutBf16,
    out_view: qs.Tensor,

    fn init(arena: *qs.Arena, inter: usize, ns: usize, h_dim: usize) !GuardedDecodeBufs {
        const act_len = TOPK * inter + ns;
        const sw_backing = try arena.allocTensor(&.{@intCast(GUARD_F32 + act_len + GUARD_F32)}, .float32);
        const act = try Guarded1dBf16.init(arena, act_len);
        const gate = try Guarded1dBf16.init(arena, 1);
        const out = try GuardedOutBf16.init(arena, 1, h_dim);
        return .{
            .sw_backing = sw_backing,
            .sw_view = try sw_backing.sliceDim0(GUARD_F32, @intCast(act_len)),
            .sw_len = act_len,
            .act = act,
            .act_view = try act.slice(act_len),
            .act_len = act_len,
            .gate = gate,
            .gate_view = try gate.slice(1),
            .out = out,
            .out_view = try out.slice(1),
        };
    }

    fn poison(self: GuardedDecodeBufs, sentinel: u16) void {
        const sw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        @memset(sw_u32, CANARY_F32_BITS);
        self.act.poison(sentinel);
        self.gate.poison(sentinel);
        self.out.poison(sentinel);
    }

    fn assertUntouched(self: GuardedDecodeBufs, sentinel: u16, label: []const u8) !void {
        const sw_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(self.sw_backing.hostSlice(f32).?)));
        try expectGuardUntouchedU32(sw_u32[0..GUARD_F32], CANARY_F32_BITS, label);
        try expectGuardUntouchedU32(sw_u32[GUARD_F32 + self.sw_len ..], CANARY_F32_BITS, label);
        try self.act.assertHeadTail(self.act_len, sentinel, label);
        try self.gate.assertHeadTail(1, sentinel, label);
        try self.out.assertHeadTail(1, sentinel, label);
    }
};

/// N14: Compare every in-range routed S1 slot (`inds[tok*TOPK + s] < e_dim`) bit-for-bit,
/// skipping only out-of-range expert slots (`>= e_dim`). Supports BOTH Form-2 contiguous layout
/// (`row_stride == TOPK * inter`) and Form-1 oQ4e interleaved layout (`row_stride == TOPK * inter + ns + 1`).
fn expectInRangeRoutedActEqual(
    inds: []const u32,
    ref_act: []const u16,
    got_act: []const u16,
    m: usize,
    inter: usize,
    got_row_stride: usize,
    e_dim: u32,
    label: []const u8,
) !void {
    for (0..m) |tok| {
        for (0..TOPK) |s| {
            const pair = tok * TOPK + s;
            if (inds[pair] < e_dim) {
                const ref_off = pair * inter;
                const got_off = tok * got_row_stride + s * inter;
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                    ref_act[ref_off..][0..inter],
                    got_act[got_off..][0..inter],
                    label,
                ));
            }
        }
    }
}

/// N14: Verify ALL `m` rows' S1 routed & shared activations left in `act_ver` (native `M = 2..16`,
/// single-launch layout: Form-2 layout for HINT8/HINT4L, Form-1 `[m, TOPK*inter + ns + 1]` layout for oQ4e).
fn expectAllRowsActEqual(
    pack: moe_u.Pack,
    m: usize,
    ref_routed_act: []const u16,
    ref_shared_act: []const u16,
    ref_gate: ?[]const u16,
    act_payload: []const u16,
    inter: usize,
    ns: usize,
    routed_label: []const u8,
    shared_label: []const u8,
) !void {
    if (pack == .oq4e) {
        const row_stride = TOPK * inter + ns + 1;
        for (0..m) |r| {
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                ref_routed_act[r * TOPK * inter ..][0 .. TOPK * inter],
                act_payload[r * row_stride ..][0 .. TOPK * inter],
                routed_label,
            ));
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
                ref_shared_act[r * ns ..][0..ns],
                act_payload[r * row_stride + TOPK * inter ..][0..ns],
                shared_label,
            ));
            if (ref_gate) |rg| {
                try std.testing.expectEqual(rg[r], act_payload[r * row_stride + TOPK * inter + ns]);
            }
        }
    } else {
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            ref_routed_act[0 .. m * TOPK * inter],
            act_payload[0 .. m * TOPK * inter],
            routed_label,
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            ref_shared_act[0 .. m * ns],
            act_payload[m * TOPK * inter ..][0 .. m * ns],
            shared_label,
        ));
    }
}

test "moe unified parity: HINT8 M=1 decode + M=2..16 verify Form-2 0-ULP + prewarm + fail-closed M" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    // N6: Prewarm every HINT8 Form-2 unified MoE pipeline (33 total: 1 MidFwht + 16 S1 + 16 S2) before execution.
    const warmed = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, .hint8, .{
        .k_dim = K_DIM,
        .h_dim = H_DIM,
        .inter = INTER,
        .ns = NS_DIM,
        .e_dim = E_TEST,
    });
    try std.testing.expectEqual(@as(u32, 33), warmed);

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

    // Scratch buffers for M=1 sequential ground truth (0..15), with N13 head/tail canaries.
    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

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
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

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
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = inds_one,
            .scores = scores_one,
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "hint8_m1_decode_guard");
        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
    }

    // Verify M = 2..8, 9, 12, 16 natively in ONE Form-2 launch per stage (head + tail canaries on sw, act, out)!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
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
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try scratch.assertHeadTail(0, "hint8_bad_m_scratch");
        try act_ver.assertHeadTail(0, CANARY_U16, "hint8_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "hint8_bad_m_out");
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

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
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "hint8_verify_scratch");
        try expectAllRowsActEqual(.hint8, m, ref_routed_act, ref_shared_act, null, act_ver.payload(), INTER, NS_DIM, "hint8_s1_routed", "hint8_s1_shared");
        try act_ver.assertHeadTail(used_elems, CANARY_U16, "hint8_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "hint8_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "hint8_out_guard");
    }
}

test "moe unified parity: HINT8 shared expert 0-ULP vs encodeGemv under canceling sums (B1)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const M_CANC: usize = 9;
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

    // Check M = 1 Decode S1 & S2 against `encodeGemv` at 0 ULP (with N13 head/tail canaries)!
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);
    for (0..M_CANC) |r| {
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_zero.hostSlice(u16).?[r];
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
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint8,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = try inds_oor.sliceDim0(r * TOPK, TOPK),
            .scores = try scores_zero.sliceDim0(r * TOPK, TOPK),
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "b1_hint8_m1_decode_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[r * NS_DIM ..][0..NS_DIM],
            dec.act.payload()[TOPK * INTER ..][0..NS_DIM],
            "b1_hint8_m1_shared_s1_vs_gemv",
        ));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[r * H_DIM ..][0..H_DIM],
            dec.out.payload(),
            "b1_hint8_m1_shared_s2_vs_gemv",
        ));
    }

    // Check M = 2..9 Form-2 Verify S1 & S2 against `encodeGemv` at 0 ULP!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, M_CANC, H_DIM);
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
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
            .w_gu_q = w_gu,
            .w_gu_s = ws_gu,
            .w_sgu = w_sgu,
            .ws_sgu = ws_sgu,
            .w_dn_q = w_dn,
            .w_dn_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .sw_scratch_f32 = scratch.sw_ver,
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "b1_hint8_shared_scratch");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            act_sh_ref.hostSlice(u16).?[0 .. m * NS_DIM],
            act_ver.payload()[m * TOPK * INTER ..][0 .. m * NS_DIM],
            "b1_hint8_ver_shared_s1_vs_gemv",
        ));
        try act_ver.assertHeadTail(used_elems, CANARY_U16, "b1_hint8_shared_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(
            expected_out[0 .. m * H_DIM],
            out_ver.payload()[0 .. m * H_DIM],
            "b1_hint8_ver_shared_s2_vs_gemv",
        ));
        try out_ver.assertHeadTail(m, CANARY_U16, "b1_hint8_shared_out_guard");
    }
}

test "moe unified parity: HINT4L M=1 == served Hint4lDecode + M=2..16 verify Form-2 0-ULP + fail-closed M" {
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
    try std.testing.expectEqual(@as(u32, 33), warmed);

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

    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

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
        dec.poison(CANARY_U16);
        dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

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
            .sw_scratch_f32 = dec.sw_view,
            .act_out = dec.act_view,
        });
        enc.memoryBarrierBuffers();
        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .act_in = dec.act_view,
            .inds = inds_one,
            .scores = scores_one,
            .gate = dec.gate_view,
            .w_q = w_dn,
            .w_ms = ms_dn,
            .w_s = ws_dn,
            .w_sdn = w_sdn,
            .ws_sdn = ws_sdn,
            .out = dec.out_view,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try dec.assertUntouched(CANARY_U16, "hint4l_m1_decode_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_ref_one.hostSlice(u16).?, dec.act.payload(), "hint4l_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, dec.out.payload(), "hint4l_m1_out_vs_served"));

        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
    }

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .hint4l,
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
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try scratch.assertHeadTail(0, "hint4l_bad_m_scratch");
        try act_ver.assertHeadTail(0, CANARY_U16, "hint4l_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "hint4l_bad_m_out");
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        scratch.poison();
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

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
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        const used_elems = m * (TOPK * INTER + NS_DIM);
        try scratch.assertHeadTail(used_elems, "hint4l_verify_scratch");
        try expectAllRowsActEqual(.hint4l, m, ref_routed_act, ref_shared_act, null, act_ver.payload(), INTER, NS_DIM, "hint4l_ver_s1_routed", "hint4l_ver_s1_shared");
        try act_ver.assertHeadTail(used_elems, CANARY_U16, "hint4l_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "hint4l_ver_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "hint4l_out_guard");
    }
}

test "moe unified parity: oQ4e M=1 == served MlxAffineMoeDecode + M=2..16 verify Form-1 0-ULP + fail-closed M" {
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
    try std.testing.expectEqual(@as(u32, 6), warmed);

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

    const scratch_ref_one = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_ref_one = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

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

        dec.poison(CANARY_U16);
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
                .gate_out = dec.gate_view,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = .oq4e,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = inds_one,
                .scores = scores_one,
                .gate = dec.gate_view,
                .w_q = w_dn_q,
                .w_scales = w_dn_s,
                .w_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try dec.assertUntouched(CANARY_U16, "oq4e_m1_decode_guard");
        try std.testing.expectEqual(scratch_ref_one.hostSlice(u16).?[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
        gate_all.hostSlice(u16).?[r] = dec.gate.payload()[0];
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(scratch_ref_one.hostSlice(u16).?[0 .. TOPK * INTER + NS_DIM], dec.act.payload(), "oq4e_m1_act_vs_served"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_ref_one.hostSlice(u16).?, dec.out.payload(), "oq4e_m1_out_vs_served"));

        const act_s = dec.act.payload();
        @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
        @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
        @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
    }

    const oq_stride = TOPK * INTER + NS_DIM + 1;
    const act_cap = MAX_VERIFY_M * oq_stride;
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // Fail-closed M checks: M = 0, 1, 17 refused before any dispatch (zero writes).
    for ([_]u32{ 0, 1, 17 }) |bad_m| {
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
            .pack = .oq4e,
            .m_rows = bad_m,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = x_all,
            .inds = inds_all,
            .scores = scores_all,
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
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(MAX_VERIFY_M),
        }));
        enc.end();
        _ = try cb.commitAndWait();
        try act_ver.assertHeadTail(0, CANARY_U16, "oq4e_bad_m_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "oq4e_bad_m_out");
    }

    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }) |m| {
        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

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
            .act_scratch = try act_ver.slice(act_cap),
            .out = try out_ver.slice(m),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectAllRowsActEqual(.oq4e, m, ref_routed_act, ref_shared_act, gate_all.hostSlice(u16).?[0..m], act_ver.payload(), INTER, NS_DIM, "oq4e_ver_s1_routed", "oq4e_ver_s1_shared");
        try act_ver.assertHeadTail(m * oq_stride, CANARY_U16, "oq4e_act_guard");
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "oq4e_ver_s2_out"));
        try out_ver.assertHeadTail(m, CANARY_U16, "oq4e_out_guard");
    }
}

const RoutePattern = enum {
    zero_shared,
    four_shared,
    eight_shared,
    all_equal_7,
    oor_with_inf_nan,
    oor_finite_scores,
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
                // N5 / B6: Out-of-range expert IDs (both unique & colliding across tokens, including parked followers!)
                // paired with Inf/NaN scores (`oor_with_inf_nan`) OR finite scores (`oor_finite_scores`, testing
                // oQ4e S2 with finite outputs rather than NaN==NaN).
                .oor_with_inf_nan, .oor_finite_scores => if (s == 1)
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
    const inds_h4_served = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const scores_h4_served = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);
    // B5 served reference scratch buffers for HINT4L and oQ4e.
    const y1_h4_ref = try arena.allocTensor(&.{ TOPK + 1, 2 * INTER }, .bfloat16);
    const act_h4_ref = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_h4_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_SLICE_M * (TOPK * INTER + NS_DIM + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_SLICE_M, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_SLICE_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_gate = try std.testing.allocator.alloc(u16, MAX_SLICE_M);
    defer std.testing.allocator.free(ref_gate);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_SLICE_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    const patterns = [_]RoutePattern{ .all_equal_7, .zero_shared, .four_shared, .eight_shared, .oor_with_inf_nan, .oor_finite_scores };
    const packs = [_]moe_u.Pack{ .hint4l, .hint8, .oq4e };

    for (patterns, 0..) |pat, pi| {
        fillRoutePattern(pat, inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_all.hostSlice(u16).?, 0xE500 + @as(u64, pi));
        const is_oor_pat = (pat == .oor_with_inf_nan or pat == .oor_finite_scores);

        for (packs) |pk| {
            for (0..MAX_SLICE_M) |r| {
                @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
                @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
                @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
                gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];
                dec.poison(CANARY_U16);
                dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

                // B5: Run served HINT4L / oQ4e M=1 chains per row as ground truth.
                // (For HINT4L `oor_with_inf_nan`, served `hint4l_moe_decode` has no `ex < E` guard, so
                // OOR slots are masked to `(id=0, score=0.0)` which has the exact same S2 sum as skipping.)
                if (pk == .hint4l) {
                    const ind_src = inds_one.hostSlice(u32).?;
                    const sc_src = scores_one.hostSlice(u16).?;
                    const ind_dst = inds_h4_served.hostSlice(u32).?;
                    const sc_dst = scores_h4_served.hostSlice(u16).?;
                    for (0..TOPK) |s| {
                        if (ind_src[s] >= E_TEST) {
                            ind_dst[s] = 0;
                            sc_dst[s] = 0; // +0.0 bf16 -> fma(finite, 0.0, acc) == acc
                        } else {
                            ind_dst[s] = ind_src[s];
                            sc_dst[s] = sc_src[s];
                        }
                    }
                    var cb_ref = try ctx.beginCommandBuffer(true);
                    var enc_ref = try cb_ref.beginCompute();
                    _ = try h4dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .x_rot = x_one,
                        .w = h4_w_gu,
                        .ms = h4_ms_gu,
                        .ws = h4_ws_gu,
                        .inds = inds_h4_served,
                        .w_sgu = w_sgu,
                        .ws_sgu = ws_sgu,
                        .y = y1_h4_ref,
                    });
                    enc_ref.memoryBarrierBuffers();
                    _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .y1 = y1_h4_ref,
                        .act_rot = act_h4_ref,
                    });
                    enc_ref.memoryBarrierBuffers();
                    _ = try h4dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .act_rot = act_h4_ref,
                        .w_dn = h4_w_dn,
                        .ms_dn = h4_ms_dn,
                        .ws_dn = h4_ws_dn,
                        .inds = inds_h4_served,
                        .scores = scores_h4_served,
                        .w_sdn = w_sdn,
                        .ws_sdn = ws_sdn,
                        .gate = gate_one,
                        .out = out_h4_ref,
                    });
                    enc_ref.end();
                    _ = try cb_ref.commitAndWait();
                } else if (pk == .oq4e) {
                    @memset(scratch_oq_ref.hostSlice(u16).?, 0);
                    var cb_ref = try ctx.beginCommandBuffer(true);
                    var enc_ref = try cb_ref.beginCompute();
                    _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .x_in = x_one,
                        .rhs = inds_one,
                        .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                        .shared = .{ .folded_q8g128_gate_q8g64 = .{
                            .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                            .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                            .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                        } },
                        .y_out = scratch_oq_ref,
                        .num_experts = E_TEST,
                        .ni_dim = INTER,
                        .ns_dim = NS_DIM,
                        .topk = TOPK,
                    });
                    enc_ref.memoryBarrierBuffers();
                    _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                        .x_in = scratch_oq_ref,
                        .rhs = inds_one,
                        .scores = scores_one,
                        .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                        .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                        .y_out = out_oq_ref,
                        .num_experts = E_TEST,
                        .ni_dim = INTER,
                        .ns_dim = NS_DIM,
                        .topk = TOPK,
                    });
                    enc_ref.end();
                    _ = try cb_ref.commitAndWait();
                }

                // Unified M=1 Decode (note: HINT8 routed reference is the external qwen4 gate).
                @memset(dec.act.payload(), 0);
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
                            .sw_scratch_f32 = dec.sw_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint4l,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = h4_w_dn,
                            .w_ms = h4_ms_dn,
                            .w_s = h4_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = dec.out_view,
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
                            .sw_scratch_f32 = dec.sw_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .hint8,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = h8_w_dn,
                            .w_s = h8_ws_dn,
                            .w_sdn = w_sdn,
                            .ws_sdn = ws_sdn,
                            .out = dec.out_view,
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
                            .gate_out = dec.gate_view,
                            .act_out = dec.act_view,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .pack = .oq4e,
                            .h_dim = H_DIM,
                            .inter = INTER,
                            .ns = NS_DIM,
                            .e_dim = E_TEST,
                            .act_in = dec.act_view,
                            .inds = inds_one,
                            .scores = scores_one,
                            .gate = dec.gate_view,
                            .w_q = oq_w_dn_q,
                            .w_scales = oq_w_dn_s,
                            .w_biases = oq_w_dn_b,
                            .sd_w_q = oq_sd_q,
                            .sd_w_scales = oq_sd_s,
                            .sd_w_biases = oq_sd_b,
                            .out = dec.out_view,
                        });
                    },
                }
                enc.end();
                _ = try cb.commitAndWait();

                try dec.assertUntouched(CANARY_U16, "matrix_m1_decode_guard");

                // B5 + N14: Assert Unified M=1 matches served HINT4L / oQ4e M=1 (including in-range routed S1
                // slots on OOR patterns), and store served as Verify reference!
                const act_s = dec.act.payload();
                const out_s = dec.out.payload();
                if (pk == .hint4l) {
                    const h4_as = act_h4_ref.hostSlice(u16).?;
                    if (!is_oor_pat) {
                        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(h4_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], "b5_matrix_h4_m1_s1_routed_vs_served"));
                    } else {
                        try expectInRangeRoutedActEqual(inds_one.hostSlice(u32).?, h4_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], 1, INTER, TOPK * INTER, E_TEST, "n14_matrix_h4_m1_oor_inrange_s1");
                    }
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(h4_as[TOPK * INTER ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM], "b5_matrix_h4_m1_s1_shared_vs_served"));
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_h4_ref.hostSlice(u16).?, out_s, "b5_matrix_h4_m1_out_vs_served"));
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], h4_as[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = dec.gate.payload()[0];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_h4_ref.hostSlice(u16).?);
                } else if (pk == .oq4e) {
                    const oq_as = scratch_oq_ref.hostSlice(u16).?;
                    try std.testing.expectEqual(oq_as[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
                    if (!is_oor_pat) {
                        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], "b5_matrix_oq4e_m1_s1_routed_vs_served"));
                    } else {
                        try expectInRangeRoutedActEqual(inds_one.hostSlice(u32).?, oq_as[0 .. TOPK * INTER], act_s[0 .. TOPK * INTER], 1, INTER, TOPK * INTER, E_TEST, "n14_matrix_oq4e_m1_oor_inrange_s1");
                    }
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[TOPK * INTER ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM], "b5_matrix_oq4e_m1_s1_shared_vs_served"));
                    try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, out_s, "b5_matrix_oq4e_m1_out_vs_served"));
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], oq_as[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = oq_as[TOPK * INTER + NS_DIM];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
                } else {
                    @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                    @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                    ref_gate[r] = dec.gate.payload()[0];
                    @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_s);
                }
            }

            const ms: []const usize = if (is_oor_pat) &[_]usize{ 2, 4, 8 } else &[_]usize{ 2, 3, 4, 5, 6, 7, 8 };
            for (ms) |m| {
                const SENTINEL: u16 = 0xBEEF;
                const row_stride: usize = TOPK * INTER + NS_DIM + @as(usize, if (pk == .oq4e) 1 else 0);
                scratch.poison();
                act_ver.poison(SENTINEL);
                out_ver.poison(SENTINEL);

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
                    .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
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
                    .act_scratch = try act_ver.slice(m * row_stride),
                    .out = try out_ver.slice(m),
                });
                enc.end();
                _ = try cb.commitAndWait();

                try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER + NS_DIM), "matrix_verify_scratch");

                const av = act_ver.payload();
                const ov = out_ver.payload();
                if (!is_oor_pat) {
                    try expectAllRowsActEqual(pk, m, ref_routed_act, ref_shared_act, if (pk == .oq4e) ref_gate[0..m] else null, av, INTER, NS_DIM, "matrix_s1_routed", "matrix_s1_shared");
                } else {
                    // N14: Even with OOR slots, every in-range routed slot's S1 act MUST match bit-for-bit!
                    const got_row_stride: usize = if (pk == .oq4e) row_stride else TOPK * INTER;
                    try expectInRangeRoutedActEqual(inds_all.hostSlice(u32).?[0 .. m * TOPK], ref_routed_act[0 .. m * TOPK * INTER], av, m, INTER, got_row_stride, E_TEST, "n14_matrix_oor_inrange_s1");
                    if (pk == .oq4e) {
                        for (0..m) |r| {
                            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[r * NS_DIM ..][0..NS_DIM], av[r * row_stride + TOPK * INTER ..][0..NS_DIM], "matrix_s1_shared"));
                            try std.testing.expectEqual(ref_gate[r], av[r * row_stride + TOPK * INTER + NS_DIM]);
                        }
                    } else {
                        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_shared_act[0 .. m * NS_DIM], av[m * TOPK * INTER ..][0 .. m * NS_DIM], "matrix_s1_shared"));
                    }
                }
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], ov[0 .. m * H_DIM], "matrix_s2_out"));
                // N5 / B6:
                // - `oor_with_inf_nan`: HINT8/HINT4L skip fma on OOR+Inf/NaN and stay finite.
                // - `oor_finite_scores`: ALL 3 packs INCLUDING oQ4e produce finite, non-trivial outputs
                //   (proving oQ4e S2 with `part=0 * finite_score` matches served on real values, not NaN==NaN!).
                if ((pat == .oor_with_inf_nan and pk != .oq4e) or pat == .oor_finite_scores) {
                    var nonzero: usize = 0;
                    for (ov[0 .. m * H_DIM]) |bval| {
                        const fv = qs.bf16ToF32(bval);
                        try std.testing.expect(std.math.isFinite(fv));
                        if (fv != 0.0) nonzero += 1;
                    }
                    if (pat == .oor_finite_scores) {
                        try std.testing.expect(nonzero > (m * H_DIM) / 2);
                    }
                }
                try act_ver.assertHeadTail(m * row_stride, SENTINEL, "matrix_act_guard");
                try out_ver.assertHeadTail(m, SENTINEL, "matrix_out_guard");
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

    // B5: Zero-padded NS=256->512 shared weights so served `h4dec` (which requires NS=512)
    // computes the exact 0-ULP reference for HINT4L `ns=256`, and direct served `bf16_md` for oQ4e!
    const w_sgu_pad = try arena.allocTensor(&.{ 2 * INTER_T, K_DIM }, .int8);
    const ws_sgu_pad = try arena.allocTensor(&.{ NB_K, 2 * INTER_T }, .float32);
    const w_sdn_pad = try arena.allocTensor(&.{ H_DIM, INTER_T }, .int8);
    const ws_sdn_pad = try arena.allocTensor(&.{ NB_I, H_DIM }, .float32);
    @memset(w_sgu_pad.hostSlice(i8).?, 0);
    @memset(ws_sgu_pad.hostSlice(f32).?, 0.0);
    @memset(w_sdn_pad.hostSlice(i8).?, 0);
    @memset(ws_sdn_pad.hostSlice(f32).?, 0.0);
    // Gate rows [0..NS_T) -> [0..NS_T), Up rows [NS_T..2*NS_T) -> [INTER_T..INTER_T+NS_T).
    @memcpy(w_sgu_pad.hostSlice(i8).?[0 .. NS_T * K_DIM], w_sgu.hostSlice(i8).?[0 .. NS_T * K_DIM]);
    @memcpy(w_sgu_pad.hostSlice(i8).?[INTER_T * K_DIM ..][0 .. NS_T * K_DIM], w_sgu.hostSlice(i8).?[NS_T * K_DIM ..][0 .. NS_T * K_DIM]);
    for (0..NB_K) |blk| {
        const dst = ws_sgu_pad.hostSlice(f32).?[blk * 2 * INTER_T ..];
        const src = ws_sgu.hostSlice(f32).?[blk * 2 * NS_T ..];
        @memcpy(dst[0..NS_T], src[0..NS_T]);
        @memcpy(dst[INTER_T..][0..NS_T], src[NS_T..][0..NS_T]);
    }
    for (0..H_DIM) |row| {
        @memcpy(w_sdn_pad.hostSlice(i8).?[row * INTER_T ..][0..NS_T], w_sdn.hostSlice(i8).?[row * NS_T ..][0..NS_T]);
    }
    @memcpy(ws_sdn_pad.hostSlice(f32).?[0..H_DIM], ws_sdn.hostSlice(f32).?[0..H_DIM]);

    const y1_h4_ref = try arena.allocTensor(&.{ TOPK + 1, 2 * INTER_T }, .bfloat16);
    const act_h4_ref = try arena.allocTensor(&.{ TOPK + 1, INTER_T }, .bfloat16);
    const out_h4_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER_T + NS_T + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER_T, NS_T, H_DIM);

    // N12: Head + tail canaries on `sw_ver`, `act_ver`, and `out_ver`!
    const scratch = try GuardedVerifyScratch.init(&arena, INTER_T, NS_T);
    const act_cap = M_MAX_T * (TOPK * INTER_T + NS_T + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, M_MAX_T, H_DIM);

    const ref_out = try std.testing.allocator.alloc(u16, M_MAX_T * H_DIM);
    defer std.testing.allocator.free(ref_out);
    const ref_gate = try std.testing.allocator.alloc(u16, M_MAX_T);
    defer std.testing.allocator.free(ref_gate);

    for ([_]moe_u.Pack{ .hint8, .hint4l, .oq4e }) |pk| {
        for (0..M_MAX_T) |r| {
            gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];
            dec.poison(CANARY_U16);
            dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];
            // B5: Served M=1 reference for HINT4L and oQ4e at ns != inter.
            if (pk == .hint4l) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try h4dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_rot = try x_all.sliceDim0(r, 1),
                    .w = h4_w_gu,
                    .ms = h4_ms_gu,
                    .ws = h4_ws_gu,
                    .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .w_sgu = w_sgu_pad,
                    .ws_sgu = ws_sgu_pad,
                    .y = y1_h4_ref,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .y1 = y1_h4_ref,
                    .act_rot = act_h4_ref,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try h4dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .act_rot = act_h4_ref,
                    .w_dn = h4_w_dn,
                    .ms_dn = h4_ms_dn,
                    .ws_dn = h4_ws_dn,
                    .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                    .w_sdn = w_sdn_pad,
                    .ws_sdn = ws_sdn_pad,
                    .gate = gate_one,
                    .out = out_h4_ref,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            } else if (pk == .oq4e) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = try x_all.sliceDim0(r, 1),
                    .rhs = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                        .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                        .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                    } },
                    .y_out = scratch_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER_T,
                    .ns_dim = NS_T,
                    .topk = TOPK,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = scratch_oq_ref,
                    .rhs = try inds_all.sliceDim0(r * TOPK, TOPK),
                    .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                    .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                    .y_out = out_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER_T,
                    .ns_dim = NS_T,
                    .topk = TOPK,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            }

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
                .gate_out = if (pk == .oq4e) dec.gate_view else null,
                .sw_scratch_f32 = if (pk != .oq4e) dec.sw_view else null,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .h_dim = H_DIM,
                .inter = INTER_T,
                .ns = NS_T,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = try inds_all.sliceDim0(r * TOPK, TOPK),
                .scores = try scores_all.sliceDim0(r * TOPK, TOPK),
                .gate = dec.gate_view,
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
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try dec.assertUntouched(CANARY_U16, "ns_ne_inter_m1_decode_guard");
            if (pk == .hint4l) {
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_h4_ref.hostSlice(u16).?[0 .. TOPK * INTER_T], dec.act.payload()[0 .. TOPK * INTER_T], "b5_ns256_h4_m1_s1_routed"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_h4_ref.hostSlice(u16).?[TOPK * INTER_T ..][0..NS_T], dec.act.payload()[TOPK * INTER_T ..][0..NS_T], "b5_ns256_h4_m1_s1_shared"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_h4_ref.hostSlice(u16).?, dec.out.payload(), "b5_ns256_h4_m1_out"));
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_h4_ref.hostSlice(u16).?);
            } else if (pk == .oq4e) {
                const oq_as = scratch_oq_ref.hostSlice(u16).?;
                try std.testing.expectEqual(oq_as[TOPK * INTER_T + NS_T], dec.gate.payload()[0]);
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER_T + NS_T], dec.act.payload(), "b5_ns256_oq4e_m1_act"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, dec.out.payload(), "b5_ns256_oq4e_m1_out"));
                ref_gate[r] = oq_as[TOPK * INTER_T + NS_T];
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
            } else {
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], dec.out.payload());
            }
        }

        for ([_]usize{ 2, 4, 8, 12 }) |m| {
            const row_stride: usize = TOPK * INTER_T + NS_T + @as(usize, if (pk == .oq4e) 1 else 0);
            scratch.poison();
            act_ver.poison(CANARY_U16);
            out_ver.poison(CANARY_U16);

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
                .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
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
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER_T + NS_T), "ns_ne_inter_scratch");
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "ns_ne_inter_s2_out"));
            if (pk == .oq4e) {
                const av = act_ver.payload();
                for (0..m) |r| {
                    try std.testing.expectEqual(ref_gate[r], av[r * row_stride + TOPK * INTER_T + NS_T]);
                }
            }
            try act_ver.assertHeadTail(m * row_stride, CANARY_U16, "ns_ne_inter_act_guard");
            try out_ver.assertHeadTail(m, CANARY_U16, "ns_ne_inter_out_guard");
        }
    }
}

/// Fills canceling-sum Stage-1 and Stage-2 tensors for all 3 packs so large opposite-sign terms
/// cancel across lanes, 256-blocks, and TOPK=8 experts, making any S1 or S2 reduction-order bug
/// produce hundreds/thousands of ULP mismatches.
fn fillCancelingSumData(
    x_all: []u16,
    inds_all: []u32,
    scores_all: []u16,
    gate_all: []u16,
    h4_w_gu: []u8,
    h4_ms_gu: []u64,
    h4_ws_gu: []f32,
    h4_w_dn: []u8,
    h4_ms_dn: []u64,
    h4_ws_dn: []f32,
    h8_w_gu: []i8,
    h8_ws_gu: []f32,
    h8_w_dn: []i8,
    h8_ws_dn: []f32,
    w_sgu: []i8,
    ws_sgu: []f32,
    w_sdn: []i8,
    ws_sdn: []f32,
    oq_w_gu_q: []u32,
    oq_w_gu_s: []u16,
    oq_w_gu_b: []u16,
    oq_sg_q: []u32,
    oq_sg_s: []u16,
    oq_sg_b: []u16,
    oq_su_q: []u32,
    oq_su_s: []u16,
    oq_su_b: []u16,
    oq_w_dn_q: []u32,
    oq_w_dn_s: []u16,
    oq_w_dn_b: []u16,
    oq_sd_q: []u32,
    oq_sd_s: []u16,
    oq_sd_b: []u16,
    oq_g_q: []u32,
    oq_g_s: []u16,
    oq_g_b: []u16,
) void {
    var st: u64 = 0xB4_C41C_5522;

    // 1. Activations: alternating large +64/-64 per 64-element group (cancels across 16-lane, 64-group,
    //    128-group, and 256-block S1 reductions) with jitter so S1 outputs remain large enough to drive S2.
    for (0..MAX_VERIFY_M) |m| {
        for (0..K_DIM) |k| {
            const base: f32 = if (((k >> 6) & 1) == 0) 64.0 else -64.0;
            const eps: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0xFF)) - 128)) / 128.0) * 1.0;
            x_all[m * K_DIM + k] = qs.f32ToBf16(base + eps);
        }
        // Two complementary cancellation patterns across verify rows:
        // - Even rows (incl. M=1): `(e0, e1, e0, e2, e0, e1, e0, e2)` with `(+64, +1, -64, +1, +64, +1, -64, +1)`
        //   so `e0` cancels `+64/-64` in col_reduce while `e1 + e2` leave large non-zero per-lane accumulators
        //   whose two 256-blocks (`+sc/-sc`, high micro-scale on sub 0..7 vs low on sub 8..15) cancel in simd_sum!
        // - Odd rows (M >= 2): twin-expert `(e0, e1, e2, e3, e0, e1, e2, e3)` with `(+64, +1, +64, +1, -64, -1, -64, -1)`
        //   so Stage 2 sums cancel completely to float32 rounding residue across experts and lanes.
        const base_e: u32 = @intCast((m % 4) * 2);
        if ((m & 1) == 0) {
            const e0: u32 = base_e % @as(u32, E_TEST);
            const e1: u32 = (base_e + 1) % @as(u32, E_TEST);
            const e2: u32 = (base_e + 2) % @as(u32, E_TEST);
            const row_e = [TOPK]u32{ e0, e1, e0, e2, e0, e1, e0, e2 };
            const row_s = [TOPK]f32{ 64.0, 1.0, -64.0, 1.0, 64.0, 1.0, -64.0, 1.0 };
            for (0..TOPK) |t| {
                inds_all[m * TOPK + t] = row_e[t];
                scores_all[m * TOPK + t] = qs.f32ToBf16(row_s[t]);
            }
        } else {
            for (0..4) |p| {
                const e: u32 = (base_e + @as(u32, @intCast(p))) % @as(u32, E_TEST);
                inds_all[m * TOPK + p] = e;
                inds_all[m * TOPK + 4 + p] = e;
                const mag: f32 = if ((p & 1) == 0) 64.0 else 1.0;
                scores_all[m * TOPK + p] = qs.f32ToBf16(mag);
                scores_all[m * TOPK + 4 + p] = qs.f32ToBf16(-mag);
            }
        }
        // Near-zero shared gate (-20.0 -> sigmoid ~2e-9) on m=0,1 (exposing both routed patterns unmasked),
        // and moderate gate (0.0 -> sigmoid = 0.5) on every 3rd row thereafter so shared S2 cancellation is tested too.
        gate_all[m] = qs.f32ToBf16(if (m >= 2 and (m % 3) == 2) 0.0 else -20.0);
    }

    // 2. Shared i8 weights (HINT8 + HINT4L): mirror across 64-chunks in S1 and mirror blk0->blk1 with
    //    negated scale in S2 so both shared S1 and shared S2 experience strong cancellation.
    for (0..NS_DIM) |n| {
        const is_mirror = (n >= 256);
        for (0..2) |half| {
            const r = half * NS_DIM + n;
            const src_r = half * NS_DIM + (if (is_mirror) n - 256 else n);
            if (is_mirror) {
                @memcpy(w_sgu[r * K_DIM ..][0..K_DIM], w_sgu[src_r * K_DIM ..][0..K_DIM]);
            } else {
                for (0..K_DIM) |k| {
                    const sgn: i8 = if (((k >> 3) & 1) == 0) 118 else -118;
                    const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                    w_sgu[r * K_DIM + k] = sgn + d;
                }
            }
        }
    }
    for (0..NB_K) |b| {
        for (0..2) |half| {
            for (0..256) |n| {
                const sc: f32 = 0.015 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.002;
                const d: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0x3F)) - 32)) / 32.0) * 0.0004;
                ws_sgu[b * 2 * NS_DIM + half * NS_DIM + n] = sc;
                ws_sgu[b * 2 * NS_DIM + half * NS_DIM + 256 + n] = sc + d;
            }
        }
    }
    for (0..H_DIM) |r| {
        for (0..256) |k| {
            const sgn: i8 = if (((k >> 3) & 1) == 0) 115 else -115;
            const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
            w_sdn[r * NS_DIM + k] = sgn + d;
            w_sdn[r * NS_DIM + 256 + k] = sgn + d;
        }
        const sc: f32 = 0.03 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.005;
        ws_sdn[0 * H_DIM + r] = sc;
        ws_sdn[1 * H_DIM + r] = -sc;
    }

    // 3. HINT8 routed weights: S1 mirrors n=0..255 -> 256..511 (+ tiny scale delta) so FWHT-256 blk0 ≈ blk1;
    //    S2 copies blk0 -> blk1 with opposite scales (+sc / -sc) so blk0 and blk1 cancel in S2 as well as twins!
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const r0 = (e * 2 * INTER + half * INTER + n) * K_DIM;
                const r1 = (e * 2 * INTER + half * INTER + 256 + n) * K_DIM;
                for (0..K_DIM) |k| {
                    const sgn: i8 = if (((k >> 3) & 1) == 0) 120 else -120;
                    const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                    h8_w_gu[r0 + k] = sgn + d;
                    h8_w_gu[r1 + k] = sgn + d;
                }
            }
        }
        for (0..NB_K) |b| {
            for (0..2) |half| {
                for (0..256) |n| {
                    const sc: f32 = 0.015 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.002;
                    const d: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(splitmix64(&st) & 0x3F)) - 32)) / 32.0) * 0.0005;
                    h8_ws_gu[(e * NB_K + b) * 2 * INTER + half * INTER + n] = sc;
                    h8_ws_gu[(e * NB_K + b) * 2 * INTER + half * INTER + 256 + n] = sc + d;
                }
            }
        }
        for (0..H_DIM) |r| {
            const row_base = (e * H_DIM + r) * INTER;
            for (0..256) |k| {
                // Opposite signs across lanes 0..3 vs lanes 4..7 (`(k >> 7) & 1`) so per-lane accumulators
                // stay large and cancel across `reduce_xor8` as well as across the twin experts (`+64/-64`).
                const sgn: i8 = if (((k >> 7) & 1) == 0) 115 else -115;
                const d: i8 = @as(i8, @intCast(@as(i32, @intCast(splitmix64(&st) & 7)) - 3));
                h8_w_dn[row_base + k] = sgn + d;
                h8_w_dn[row_base + 256 + k] = sgn + d;
            }
            const sc: f32 = 0.05 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.01;
            h8_ws_dn[(e * NB_I + 0) * H_DIM + r] = sc;
            h8_ws_dn[(e * NB_I + 1) * H_DIM + r] = sc;
        }
    }

    // 4. HINT4L routed weights: S1 mirrors 64-chunks AND mirrors n=0..255 -> 256..511 (+ tiny scale delta)
    //    so FWHT-256 blk0 ≈ blk1; S2 copies blk0 weights+micro-scales to blk1 with +sc/-sc so the two 256-blocks
    //    in S2 cancel from large +/- terms down to O(eps) (exposing any block-order or lane-order change!).
    for (0..E_TEST) |e| {
        for (0..2) |half| {
            for (0..256) |n| {
                const idx0 = e * 2 * INTER + half * INTER + n;
                const idx1 = e * 2 * INTER + half * INTER + 256 + n;
                const row_base0 = idx0 * (K_DIM / 2);
                const row_base1 = idx1 * (K_DIM / 2);
                for (0..NB_K) |b| {
                    const pat_ms = splitmix64(&st) & 0xFFFF;
                    const ms_v = pat_ms | (pat_ms << 16) | (pat_ms << 32) | (pat_ms << 48);
                    h4_ms_gu[idx0 * NB_K + b] = ms_v;
                    h4_ms_gu[idx1 * NB_K + b] = ms_v;
                    const sc: f32 = 0.02 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.004;
                    h4_ws_gu[idx0 * NB_K + b] = sc;
                    h4_ws_gu[idx1 * NB_K + b] = sc;
                    const blk0 = row_base0 + b * 128;
                    const blk1 = row_base1 + b * 128;
                    for (0..32) |j| {
                        const byte_v: u8 = @truncate(splitmix64(&st));
                        h4_w_gu[blk0 + j] = byte_v;
                        h4_w_gu[blk0 + 32 + j] = byte_v;
                        h4_w_gu[blk0 + 64 + j] = byte_v;
                        h4_w_gu[blk0 + 96 + j] = byte_v;
                        h4_w_gu[blk1 + j] = byte_v;
                        h4_w_gu[blk1 + 32 + j] = byte_v;
                        h4_w_gu[blk1 + 64 + j] = byte_v;
                        h4_w_gu[blk1 + 96 + j] = byte_v;
                    }
                }
            }
        }
        for (0..H_DIM) |r| {
            const idx = e * H_DIM + r;
            const row_base = idx * (INTER / 2);
            // Max micro-scale (0xF) on sub-lanes 0..7 (canceling +H/-H across blk0/blk1) and min micro-scale
            // (0x0) on sub-lanes 8..15 (small non-canceling residue) so adding the two 256-blocks before vs
            // after intra-block reduction produces completely different rounding bits!
            const ms_v: u64 = 0x0000_0000_FFFF_FFFF;
            h4_ms_dn[idx * NB_I + 0] = ms_v;
            h4_ms_dn[idx * NB_I + 1] = ms_v;
            const sc: f32 = 0.08 + (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0) * 0.02;
            h4_ws_dn[idx * NB_I + 0] = sc;
            h4_ws_dn[idx * NB_I + 1] = -sc;
            for (0..128) |j| {
                const byte_v: u8 = @truncate(splitmix64(&st));
                h4_w_dn[row_base + j] = byte_v;
                // Mirror sub-lanes 0..7 (j < 64) for exact +/- cancellation; keep sub-lanes 8..15 distinct.
                h4_w_dn[row_base + 128 + j] = if (j < 64) byte_v else @truncate(splitmix64(&st));
            }
        }
    }

    // 5. oQ4e routed (Q4-G64), shared (Q8-G128), and gate (Q8-G64): mirror packed codes across paired
    //    64-element groups with centered biases for S1 cancellation; pair with twin-expert opposite scores
    //    and a canceling folded gate near 0.0 (sigmoid ~0.5) so both routed col_reduce and shared S2 are live!
    for (0..E_TEST) |e| {
        for (0..2 * INTER) |r| {
            const q_row = (e * 2 * INTER + r) * (K_DIM / 8);
            const sb_row = (e * 2 * INTER + r) * (K_DIM / 64);
            var g: usize = 0;
            while (g < K_DIM / 64) : (g += 2) {
                const sc: f32 = 0.03 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.004;
                const sc_bf = qs.f32ToBf16(sc);
                const bi_bf = qs.f32ToBf16(-7.5 * sc);
                oq_w_gu_s[sb_row + g] = sc_bf;
                oq_w_gu_s[sb_row + g + 1] = sc_bf;
                oq_w_gu_b[sb_row + g] = bi_bf;
                oq_w_gu_b[sb_row + g + 1] = bi_bf;
                for (0..8) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    oq_w_gu_q[q_row + g * 8 + w] = word;
                    oq_w_gu_q[q_row + (g + 1) * 8 + w] = word;
                }
            }
        }
        for (0..H_DIM) |r| {
            const q_row = (e * H_DIM + r) * (INTER / 8);
            const sb_row = (e * H_DIM + r) * (INTER / 64);
            var g: usize = 0;
            while (g < INTER / 64) : (g += 2) {
                const sc: f32 = 0.04 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.008;
                const sc_bf = qs.f32ToBf16(sc);
                const bi_bf = qs.f32ToBf16(-7.5 * sc);
                oq_w_dn_s[sb_row + g] = sc_bf;
                oq_w_dn_s[sb_row + g + 1] = sc_bf;
                oq_w_dn_b[sb_row + g] = bi_bf;
                oq_w_dn_b[sb_row + g + 1] = bi_bf;
                for (0..8) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    oq_w_dn_q[q_row + g * 8 + w] = word;
                    oq_w_dn_q[q_row + (g + 1) * 8 + w] = word;
                }
            }
        }
    }
    for ([_]struct { q: []u32, s: []u16, b: []u16 }{
        .{ .q = oq_sg_q, .s = oq_sg_s, .b = oq_sg_b },
        .{ .q = oq_su_q, .s = oq_su_s, .b = oq_su_b },
    }) |sh| {
        for (0..NS_DIM) |r| {
            const q_row = r * (K_DIM / 4);
            const sb_row = r * (K_DIM / 128);
            for (0..K_DIM / 128) |g| {
                const sc: f32 = 0.008 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.001;
                sh.s[sb_row + g] = qs.f32ToBf16(sc);
                sh.b[sb_row + g] = qs.f32ToBf16(-127.5 * sc);
                for (0..16) |w| {
                    const word: u32 = @truncate(splitmix64(&st));
                    sh.q[q_row + g * 32 + w] = word;
                    sh.q[q_row + g * 32 + 16 + w] = word;
                }
            }
        }
    }
    for (0..H_DIM) |r| {
        const q_row = r * (NS_DIM / 4);
        const sb_row = r * (NS_DIM / 128);
        for (0..NS_DIM / 128) |g| {
            const sc: f32 = 0.008 + (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0) * 0.001;
            oq_sd_s[sb_row + g] = qs.f32ToBf16(sc);
            oq_sd_b[sb_row + g] = qs.f32ToBf16(-127.5 * sc);
            for (0..16) |w| {
                const word: u32 = @truncate(splitmix64(&st));
                oq_sd_q[q_row + g * 32 + w] = word;
                oq_sd_q[q_row + g * 32 + 16 + w] = word;
            }
        }
    }
    // B7: Keep folded oQ4e shared_expert_gate near 0.0 (constant positive weight +0.00025 cancels
    // +64/-64 across even/odd 64-element groups in `x_all`) so `sigmoid_bf16(gate) ~ 0.5 != 0` and
    // the oQ4e shared Stage-2 down projection is live and verified in the B4 canceling round!
    {
        for (0..K_DIM / 64) |g| {
            const sc: f32 = 0.0005;
            oq_g_s[g] = qs.f32ToBf16(sc);
            oq_g_b[g] = qs.f32ToBf16(-127.5 * sc);
            for (0..16) |w| {
                oq_g_q[g * 16 + w] = 0x8080_8080;
            }
        }
    }
}

test "moe unified parity: canceling sums S1+S2 across HINT8, HINT4L, oQ4e (M=1, 2..8, 9, 16) (B4)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!isNaxMetal(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_all = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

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

    fillCancelingSumData(
        x_all.hostSlice(u16).?,
        inds_all.hostSlice(u32).?,
        scores_all.hostSlice(u16).?,
        gate_all.hostSlice(u16).?,
        h4_w_gu.hostSlice(u8).?,
        h4_ms_gu.hostSlice(u64).?,
        h4_ws_gu.hostSlice(f32).?,
        h4_w_dn.hostSlice(u8).?,
        h4_ms_dn.hostSlice(u64).?,
        h4_ws_dn.hostSlice(f32).?,
        h8_w_gu.hostSlice(i8).?,
        h8_ws_gu.hostSlice(f32).?,
        h8_w_dn.hostSlice(i8).?,
        h8_ws_dn.hostSlice(f32).?,
        w_sgu.hostSlice(i8).?,
        ws_sgu.hostSlice(f32).?,
        w_sdn.hostSlice(i8).?,
        ws_sdn.hostSlice(f32).?,
        oq_w_gu_q.hostSlice(u32).?,
        oq_w_gu_s.hostSlice(u16).?,
        oq_w_gu_b.hostSlice(u16).?,
        oq_sg_q.hostSlice(u32).?,
        oq_sg_s.hostSlice(u16).?,
        oq_sg_b.hostSlice(u16).?,
        oq_su_q.hostSlice(u32).?,
        oq_su_s.hostSlice(u16).?,
        oq_su_b.hostSlice(u16).?,
        oq_w_dn_q.hostSlice(u32).?,
        oq_w_dn_s.hostSlice(u16).?,
        oq_w_dn_b.hostSlice(u16).?,
        oq_sd_q.hostSlice(u32).?,
        oq_sd_s.hostSlice(u16).?,
        oq_sd_b.hostSlice(u16).?,
        oq_g_q.hostSlice(u32).?,
        oq_g_s.hostSlice(u16).?,
        oq_g_b.hostSlice(u16).?,
    );

    const x_one = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const inds_one = try arena.allocTensor(&.{TOPK}, .uint32);
    const scores_one = try arena.allocTensor(&.{TOPK}, .bfloat16);
    const gate_one = try arena.allocTensor(&.{1}, .bfloat16);
    const dec = try GuardedDecodeBufs.init(&arena, INTER, NS_DIM, H_DIM);

    const y1_h4_ref = try arena.allocTensor(&.{ TOPK + 1, 2 * INTER }, .bfloat16);
    const act_h4_ref = try arena.allocTensor(&.{ TOPK + 1, INTER }, .bfloat16);
    const out_h4_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);
    const scratch_oq_ref = try arena.allocTensor(&.{ 1, TOPK * INTER + NS_DIM + 1 }, .bfloat16);
    const out_oq_ref = try arena.allocTensor(&.{ 1, H_DIM }, .bfloat16);

    const scratch = try GuardedVerifyScratch.init(&arena, INTER, NS_DIM);
    const act_cap = MAX_VERIFY_M * (TOPK * INTER + NS_DIM + 1);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    const ref_routed_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * TOPK * INTER);
    defer std.testing.allocator.free(ref_routed_act);
    const ref_shared_act = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * NS_DIM);
    defer std.testing.allocator.free(ref_shared_act);
    const ref_gate = try std.testing.allocator.alloc(u16, MAX_VERIFY_M);
    defer std.testing.allocator.free(ref_gate);
    const ref_out = try std.testing.allocator.alloc(u16, MAX_VERIFY_M * H_DIM);
    defer std.testing.allocator.free(ref_out);

    for ([_]moe_u.Pack{ .hint8, .hint4l, .oq4e }) |pk| {
        for (0..MAX_VERIFY_M) |r| {
            @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K_DIM ..][0..K_DIM]);
            @memcpy(inds_one.hostSlice(u32).?, inds_all.hostSlice(u32).?[r * TOPK ..][0..TOPK]);
            @memcpy(scores_one.hostSlice(u16).?, scores_all.hostSlice(u16).?[r * TOPK ..][0..TOPK]);
            gate_one.hostSlice(u16).?[0] = gate_all.hostSlice(u16).?[r];
            dec.poison(CANARY_U16);
            dec.gate.payload()[0] = gate_all.hostSlice(u16).?[r];

            if (pk == .hint4l) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try h4dec.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_rot = x_one,
                    .w = h4_w_gu,
                    .ms = h4_ms_gu,
                    .ws = h4_ws_gu,
                    .inds = inds_one,
                    .w_sgu = w_sgu,
                    .ws_sgu = ws_sgu,
                    .y = y1_h4_ref,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .y1 = y1_h4_ref,
                    .act_rot = act_h4_ref,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try h4dec.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .act_rot = act_h4_ref,
                    .w_dn = h4_w_dn,
                    .ms_dn = h4_ms_dn,
                    .ws_dn = h4_ws_dn,
                    .inds = inds_one,
                    .scores = scores_one,
                    .w_sdn = w_sdn,
                    .ws_sdn = ws_sdn,
                    .gate = gate_one,
                    .out = out_h4_ref,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            } else if (pk == .oq4e) {
                var cb_ref = try ctx.beginCommandBuffer(true);
                var enc_ref = try cb_ref.beginCompute();
                _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = x_one,
                    .rhs = inds_one,
                    .routed_gu = .{ .w_q = oq_w_gu_q, .scales = oq_w_gu_s, .biases = oq_w_gu_b },
                    .shared = .{ .folded_q8g128_gate_q8g64 = .{
                        .shared_gate = .{ .w_q = oq_sg_q, .scales = oq_sg_s, .biases = oq_sg_b },
                        .shared_up = .{ .w_q = oq_su_q, .scales = oq_su_s, .biases = oq_su_b },
                        .shared_expert_gate = .{ .w_q = oq_g_q, .scales = oq_g_s, .biases = oq_g_b },
                    } },
                    .y_out = scratch_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER,
                    .ns_dim = NS_DIM,
                    .topk = TOPK,
                });
                enc_ref.memoryBarrierBuffers();
                _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                    .x_in = scratch_oq_ref,
                    .rhs = inds_one,
                    .scores = scores_one,
                    .routed_dn = .{ .w_q = oq_w_dn_q, .scales = oq_w_dn_s, .biases = oq_w_dn_b },
                    .shared = .{ .folded_q8g128 = .{ .w_q = oq_sd_q, .scales = oq_sd_s, .biases = oq_sd_b } },
                    .y_out = out_oq_ref,
                    .num_experts = E_TEST,
                    .ni_dim = INTER,
                    .ns_dim = NS_DIM,
                    .topk = TOPK,
                });
                enc_ref.end();
                _ = try cb_ref.commitAndWait();
            }

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .k_dim = K_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .x_in = x_one,
                .inds = inds_one,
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
                .gate_out = if (pk == .oq4e) dec.gate_view else null,
                .sw_scratch_f32 = if (pk != .oq4e) dec.sw_view else null,
                .act_out = dec.act_view,
            });
            enc.memoryBarrierBuffers();
            _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                .pack = pk,
                .h_dim = H_DIM,
                .inter = INTER,
                .ns = NS_DIM,
                .e_dim = E_TEST,
                .act_in = dec.act_view,
                .inds = inds_one,
                .scores = scores_one,
                .gate = dec.gate_view,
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
                .out = dec.out_view,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try dec.assertUntouched(CANARY_U16, "b4_cancel_m1_decode_guard");
            const act_s = dec.act.payload();
            const out_s = dec.out.payload();
            if (pk == .hint4l) {
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(act_h4_ref.hostSlice(u16).?, act_s, "b4_cancel_h4_m1_act_vs_served"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_h4_ref.hostSlice(u16).?, out_s, "b4_cancel_h4_m1_out_vs_served"));
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_h4_ref.hostSlice(u16).?[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_h4_ref.hostSlice(u16).?[TOPK * INTER ..][0..NS_DIM]);
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_h4_ref.hostSlice(u16).?);
            } else if (pk == .oq4e) {
                const oq_as = scratch_oq_ref.hostSlice(u16).?;
                try std.testing.expectEqual(oq_as[TOPK * INTER + NS_DIM], dec.gate.payload()[0]);
                // B7: Assert folded gate lands near 0 so sigmoid_bf16(gate) != 0 and shared S2 is never hidden!
                const g_f32 = qs.bf16ToF32(dec.gate.payload()[0]);
                try std.testing.expect(std.math.isFinite(g_f32));
                const sig_bf = qs.bf16ToF32(qs.f32ToBf16(1.0 / (1.0 + @exp(-g_f32))));
                try std.testing.expect(sig_bf > 0.05);
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(oq_as[0 .. TOPK * INTER + NS_DIM], act_s, "b4_cancel_oq4e_m1_act_vs_served"));
                try std.testing.expectEqual(@as(usize, 0), countDiffsU16(out_oq_ref.hostSlice(u16).?, out_s, "b4_cancel_oq4e_m1_out_vs_served"));
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], oq_as[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], oq_as[TOPK * INTER ..][0..NS_DIM]);
                ref_gate[r] = oq_as[TOPK * INTER + NS_DIM];
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_oq_ref.hostSlice(u16).?);
            } else {
                @memcpy(ref_routed_act[r * TOPK * INTER ..][0 .. TOPK * INTER], act_s[0 .. TOPK * INTER]);
                @memcpy(ref_shared_act[r * NS_DIM ..][0..NS_DIM], act_s[TOPK * INTER ..][0..NS_DIM]);
                @memcpy(ref_out[r * H_DIM ..][0..H_DIM], out_s);
            }
            // Confirm non-trivial finite outputs (neither saturated nor all-zero).
            var nonzero: usize = 0;
            for (out_s) |bv| {
                const fv = qs.bf16ToF32(bv);
                try std.testing.expect(std.math.isFinite(fv));
                if (fv != 0.0) nonzero += 1;
            }
            try std.testing.expect(nonzero > H_DIM / 2);
        }

        // B4: Check every verify width M = 2..8, 9, 16 natively (Form 2 HINT8/HINT4L & Form 1 oQ4e)!
        for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 16 }) |m| {
            const row_stride: usize = TOPK * INTER + NS_DIM + @as(usize, if (pk == .oq4e) 1 else 0);
            scratch.poison();
            act_ver.poison(CANARY_U16);
            out_ver.poison(CANARY_U16);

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
                .gate = if (pk == .oq4e) null else try gate_all.sliceDim0(0, m),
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
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();

            try scratch.assertHeadTail(if (pk == .oq4e) 0 else m * (TOPK * INTER + NS_DIM), "b4_cancel_scratch");
            try expectAllRowsActEqual(pk, m, ref_routed_act, ref_shared_act, if (pk == .oq4e) ref_gate[0..m] else null, act_ver.payload(), INTER, NS_DIM, "b4_cancel_s1_routed", "b4_cancel_s1_shared");
            try act_ver.assertHeadTail(m * row_stride, CANARY_U16, "b4_cancel_act_guard");
            try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out[0 .. m * H_DIM], out_ver.payload()[0 .. m * H_DIM], "b4_cancel_s2_out"));
            try out_ver.assertHeadTail(m, CANARY_U16, "b4_cancel_out_guard");
        }
    }
}

test "moe unified parity: oQ4e Form-1 dense BF16 gate (g_w_bf16) M=2,4,8,9,16 0-ULP + fail-closed contract" {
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
    try std.testing.expectEqual(@as(u32, 6), warmed);

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const x_all = try arena.allocTensor(&.{ MAX_VERIFY_M, K_DIM }, .bfloat16);
    const inds_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .uint32);
    const scores_all = try arena.allocTensor(&.{MAX_VERIFY_M * TOPK}, .bfloat16);
    const gate_dummy = try arena.allocTensor(&.{MAX_VERIFY_M}, .bfloat16);

    const w_gu_q = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 8 }, .uint32);
    const w_gu_s = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const w_gu_b = try arena.allocTensor(&.{ E_TEST, 2 * INTER, K_DIM / 64 }, .bfloat16);
    const sg_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const sg_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const sg_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_q = try arena.allocTensor(&.{ NS_DIM, K_DIM / 4 }, .uint32);
    const su_w_s = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const su_w_b = try arena.allocTensor(&.{ NS_DIM, K_DIM / 128 }, .bfloat16);
    const g_w_bf16 = try arena.allocTensor(&.{ 1, K_DIM }, .bfloat16);
    const g_w_bf16_bad_shape = try arena.allocTensor(&.{ 1, K_DIM / 2 }, .bfloat16);
    const g_w_f32_bad_dtype = try arena.allocTensor(&.{ 1, K_DIM }, .float32);
    const g_w_q = try arena.allocTensor(&.{ 1, K_DIM / 4 }, .uint32);
    const g_w_s = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);
    const g_w_b = try arena.allocTensor(&.{ 1, K_DIM / 64 }, .bfloat16);

    const w_dn_q = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 8 }, .uint32);
    const w_dn_s = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const w_dn_b = try arena.allocTensor(&.{ E_TEST, H_DIM, INTER / 64 }, .bfloat16);
    const sd_w_q = try arena.allocTensor(&.{ H_DIM, NS_DIM / 4 }, .uint32);
    const sd_w_s = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);
    const sd_w_b = try arena.allocTensor(&.{ H_DIM, NS_DIM / 128 }, .bfloat16);

    fillBf16(x_all.hostSlice(u16).?, 0x6B01, 0.5);
    fillCollidingRoutes(inds_all.hostSlice(u32).?, scores_all.hostSlice(u16).?, gate_dummy.hostSlice(u16).?, MAX_VERIFY_M, 0x6B02);
    fillU32(w_gu_q.hostSlice(u32).?, 0x6B03);
    fillBf16(w_gu_s.hostSlice(u16).?, 0x6B04, 0.02);
    fillBf16(w_gu_b.hostSlice(u16).?, 0x6B05, 0.02);
    fillU32(sg_w_q.hostSlice(u32).?, 0x6B06);
    fillBf16(sg_w_s.hostSlice(u16).?, 0x6B07, 0.01);
    fillBf16(sg_w_b.hostSlice(u16).?, 0x6B08, 0.01);
    fillU32(su_w_q.hostSlice(u32).?, 0x6B09);
    fillBf16(su_w_s.hostSlice(u16).?, 0x6B0A, 0.01);
    fillBf16(su_w_b.hostSlice(u16).?, 0x6B0B, 0.01);
    // Keep dense BF16 gate weights small so dot(x, g_w_bf16) stays near 0.0 -> sigmoid(gate) ~ 0.5 > 0.05.
    fillBf16(g_w_bf16.hostSlice(u16).?, 0x6B0C, 0.02);
    fillU32(g_w_q.hostSlice(u32).?, 0x6B0D);
    fillBf16(g_w_s.hostSlice(u16).?, 0x6B0E, 0.01);
    fillBf16(g_w_b.hostSlice(u16).?, 0x6B0F, 0.01);
    fillU32(w_dn_q.hostSlice(u32).?, 0x6B10);
    fillBf16(w_dn_s.hostSlice(u16).?, 0x6B11, 0.02);
    fillBf16(w_dn_b.hostSlice(u16).?, 0x6B12, 0.02);
    fillU32(sd_w_q.hostSlice(u32).?, 0x6B13);
    fillBf16(sd_w_s.hostSlice(u16).?, 0x6B14, 0.01);
    fillBf16(sd_w_b.hostSlice(u16).?, 0x6B15, 0.01);

    const oq_stride = TOPK * INTER + NS_DIM + 1;
    const act_cap = MAX_VERIFY_M * oq_stride;
    const ref_scratch = try arena.allocTensor(&.{ MAX_VERIFY_M, oq_stride }, .bfloat16);
    const ref_out = try arena.allocTensor(&.{ MAX_VERIFY_M, H_DIM }, .bfloat16);
    const act_ver = try Guarded1dBf16.init(&arena, act_cap);
    const out_ver = try GuardedOutBf16.init(&arena, MAX_VERIFY_M, H_DIM);

    // 1. Fail-closed contract refusal checks BEFORE launch (neither gate, both gates, partial Q8 gate, bad shape/dtype).
    {
        const base_spec: moe_u.MoeUnifiedVerifySpec = .{
            .pack = .oq4e,
            .m_rows = 4,
            .k_dim = K_DIM,
            .h_dim = H_DIM,
            .inter = INTER,
            .ns = NS_DIM,
            .e_dim = E_TEST,
            .x_in = try x_all.sliceDim0(0, 4),
            .inds = try inds_all.sliceDim0(0, 4 * TOPK),
            .scores = try scores_all.sliceDim0(0, 4 * TOPK),
            .w_gu_q = w_gu_q,
            .w_gu_scales = w_gu_s,
            .w_gu_biases = w_gu_b,
            .sg_w_q = sg_w_q,
            .sg_w_scales = sg_w_s,
            .sg_w_biases = sg_w_b,
            .su_w_q = su_w_q,
            .su_w_scales = su_w_s,
            .su_w_biases = su_w_b,
            .w_dn_q = w_dn_q,
            .w_dn_scales = w_dn_s,
            .w_dn_biases = w_dn_b,
            .sd_w_q = sd_w_q,
            .sd_w_scales = sd_w_s,
            .sd_w_biases = sd_w_b,
            .act_scratch = try act_ver.slice(4 * oq_stride),
            .out = try out_ver.slice(4),
        };

        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // Neither g_w_bf16 nor g_w_q supplied -> fail-closed InvalidShape.
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, base_spec));
        // Both g_w_bf16 and g_w_q supplied -> fail-closed InvalidShape.
        var both_spec = base_spec;
        both_spec.g_w_bf16 = g_w_bf16;
        both_spec.g_w_q = g_w_q;
        both_spec.g_w_scales = g_w_s;
        both_spec.g_w_biases = g_w_b;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, both_spec));
        // Partial Q8-G64 gate (missing scales/biases) -> fail-closed InvalidShape.
        var partial_spec = base_spec;
        partial_spec.g_w_q = g_w_q;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, partial_spec));
        // Wrong g_w_bf16 shape -> fail-closed InvalidShape.
        var bad_shape_spec = base_spec;
        bad_shape_spec.g_w_bf16 = g_w_bf16_bad_shape;
        try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, bad_shape_spec));
        // Wrong g_w_bf16 dtype -> fail-closed InvalidDType.
        var bad_dtype_spec = base_spec;
        bad_dtype_spec.g_w_bf16 = g_w_f32_bad_dtype;
        try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, bad_dtype_spec));
        enc.end();
        _ = try cb.commitAndWait();

        // Confirm zero GPU writes occurred on any refused call.
        try act_ver.assertHeadTail(0, CANARY_U16, "oq4e_bf16_gate_refused_act");
        try out_ver.assertHeadTail(0, CANARY_U16, "oq4e_bf16_gate_refused_out");
    }

    // 2. 0-ULP parity across M = 2, 4, 8, 9, 16 against served `nax_bf16.moe_decode` with `g_w_bf16`.
    for ([_]usize{ 2, 4, 8, 9, 16 }) |m| {
        const x_m = try x_all.sliceDim0(0, m);
        const inds_m = try inds_all.sliceDim0(0, m * TOPK);
        const scores_m = try scores_all.sliceDim0(0, m * TOPK);
        const ref_h_m = try ref_scratch.sliceDim0(0, m);
        const ref_out_m = try ref_out.sliceDim0(0, m);

        @memset(ref_scratch.hostSlice(u16).?, 0);
        @memset(ref_out.hostSlice(u16).?, 0);
        {
            var cb_ref = try ctx.beginCommandBuffer(true);
            var enc_ref = try cb_ref.beginCompute();
            _ = try bf16_md.encodeGateUp(ctx.dev, &ctx.pipelines, &enc_ref, .{
                .x_in = x_m,
                .rhs = inds_m,
                .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
                .shared = .{ .folded_q8g128_gate_bf16 = .{
                    .shared_gate = .{ .w_q = sg_w_q, .scales = sg_w_s, .biases = sg_w_b },
                    .shared_up = .{ .w_q = su_w_q, .scales = su_w_s, .biases = su_w_b },
                    .shared_expert_gate_bf16 = g_w_bf16,
                } },
                .y_out = ref_h_m,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc_ref.memoryBarrierBuffers();
            _ = try bf16_md.encodeDownCombine(ctx.dev, &ctx.pipelines, &enc_ref, .{
                .x_in = ref_h_m,
                .rhs = inds_m,
                .scores = scores_m,
                .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = sd_w_q, .scales = sd_w_s, .biases = sd_w_b } },
                .y_out = ref_out_m,
                .num_experts = E_TEST,
                .ni_dim = INTER,
                .ns_dim = NS_DIM,
                .topk = TOPK,
            });
            enc_ref.end();
            _ = try cb_ref.commitAndWait();
        }

        act_ver.poison(CANARY_U16);
        out_ver.poison(CANARY_U16);
        {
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
                .x_in = x_m,
                .inds = inds_m,
                .scores = scores_m,
                .w_gu_q = w_gu_q,
                .w_gu_scales = w_gu_s,
                .w_gu_biases = w_gu_b,
                .sg_w_q = sg_w_q,
                .sg_w_scales = sg_w_s,
                .sg_w_biases = sg_w_b,
                .su_w_q = su_w_q,
                .su_w_scales = su_w_s,
                .su_w_biases = su_w_b,
                .g_w_bf16 = g_w_bf16,
                .w_dn_q = w_dn_q,
                .w_dn_scales = w_dn_s,
                .w_dn_biases = w_dn_b,
                .sd_w_q = sd_w_q,
                .sd_w_scales = sd_w_s,
                .sd_w_biases = sd_w_b,
                .act_scratch = try act_ver.slice(act_cap),
                .out = try out_ver.slice(m),
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const av = act_ver.payload();
        const ov = out_ver.payload();
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_scratch.hostSlice(u16).?[0 .. m * oq_stride], av[0 .. m * oq_stride], "oq4e_bf16_gate_act"));
        try std.testing.expectEqual(@as(usize, 0), countDiffsU16(ref_out.hostSlice(u16).?[0 .. m * H_DIM], ov[0 .. m * H_DIM], "oq4e_bf16_gate_out"));

        // Verify non-trivial shared gate contribution on every row: finite gate AND sigmoid_bf16(gate) > 0.05.
        for (0..m) |r| {
            const g_f32 = qs.bf16ToF32(av[r * oq_stride + TOPK * INTER + NS_DIM]);
            try std.testing.expect(std.math.isFinite(g_f32));
            const sig = 1.0 / (1.0 + @exp(-g_f32));
            try std.testing.expect(sig > 0.05);
        }
        var nonzero: usize = 0;
        for (ov[0 .. m * H_DIM]) |bv| {
            const fv = qs.bf16ToF32(bv);
            try std.testing.expect(std.math.isFinite(fv));
            if (fv != 0.0) nonzero += 1;
        }
        try std.testing.expect(nonzero > (m * H_DIM) / 2);

        try act_ver.assertHeadTail(m * oq_stride, CANARY_U16, "oq4e_bf16_gate_act_guard");
        try out_ver.assertHeadTail(m, CANARY_U16, "oq4e_bf16_gate_out_guard");
    }
}
