// SPDX-License-Identifier: Apache-2.0
//! GPU Non-Finite Propagation & Finite Bit-Parity Test for `QsaPrefillNaxI8PairedCore`
//! (`qsa_prefill_nax_i8_paired_m11_bf16`, Family 3 of `designs/kernel-nonfinite.md`).
//!
//! Verifies:
//!   1. Clean finite baseline produces finite, non-trivial BF16 outputs across paired queries
//!      (`q_len=8`, `kv_len=64`, `hkv=2`, `hq=16`) and exact `0.0f` on empty-KV rows (`LA==0`).
//!   2. `q_s = NaN` on one `(head, token)` propagates NaN to all 256 channels of that row while
//!      leaving every other `(head, token)` (including its paired sibling) bit-identical.
//!   3. `q_s = +Inf` and `q_s = -Inf` propagate non-finite BF16 to all 256 channels (both when
//!      `q_q != 0` and when `q_q == 0`), leaving unpoisoned rows bit-identical.
//!   4. `k_s = NaN`, `k_s = +Inf`, and `k_s = -Inf` on a single visible key token in `kvh=1`
//!      (alongside finite keys in the same step) propagate non-finite BF16 to all attending heads
//!      of `kvh=1`, while `kvh=0` remains bit-identical.
//!   5. `k_s = NaN` ONLY on a causally masked-out future key inside a partial tail block does NOT
//!      poison token `t0`, while token `t1` (which sees that key) IS poisoned.
//!   6. `vm = NaN`, `vm = +Inf`, and `vm = -Inf` on specific channels of `kvh=0` propagate
//!      non-finite BF16 on those exact channels (both on normal rows and on empty-KV `LA==0` rows),
//!      leaving all other channels bit-identical.
//!   7. `q_s = NaN` on an empty-KV row (`LA==0`) propagates NaN (never silently `0.0f`).
//!   8. Finite score overflow (`q_s = 1e35f`, `k_s = 1e35f` -> `q_s * k_s = +Inf`) propagates
//!      non-finite BF16 (never silently zeroed by `sum_s > 0` or `int4(rint(NaN))`).

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");

const SENTINEL: i32 = 0x7fffffff;

fn isBf16NaN(bits: u16) bool {
    return (bits & 0x7FFF) > 0x7F80;
}

fn isBf16NonFinite(bits: u16) bool {
    return (bits & 0x7F80) == 0x7F80;
}

fn fillI8(dst: []i8, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*x| {
        const v: i32 = r.intRangeAtMost(i32, -96, 96);
        x.* = @intCast(if (v == 0) 17 else v);
    }
}

fn fillPosScales(dst: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*x| {
        x.* = 0.005 + r.float(f32) * 0.02;
    }
}

fn runKernel(
    ctx: *qs.Context,
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    k_q: qs.Tensor,
    k_s: qs.Tensor,
    v_q: qs.Tensor,
    blocks: qs.Tensor,
    vm: qs.Tensor,
    out: qs.Tensor,
    offset: i32,
    kv_len: u32,
    h_blk_stride: u32,
) !void {
    @memset(out.hostSlice(u16).?, 0x5A5A);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try qsa.prefill.encodePrefillNaxI8Paired(ctx.dev, &ctx.pipelines, &enc, .{
        .q_q = q_q,
        .q_s = q_s,
        .k_q = k_q,
        .k_s = k_s,
        .v_q = v_q,
        .blocks = blocks,
        .vm = vm,
        .out = out,
        .offset = offset,
        .k_len = kv_len,
        .scale = 1.0 / 16.0,
        .h_blk_stride = h_blk_stride,
    });
    enc.end();
    _ = try cb.commitAndWait();
}

test "gpu-qsa-prefill-nonfinite: QsaPrefillNaxI8PairedCore propagates NaN and Inf across q_s, k_s, vm, empty rows, and score overflow" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    const hkv: u32 = 2;
    const hq: u32 = 16;
    const q_len: u32 = 8;
    const kv_len: u32 = 64;
    const n_blk: u32 = kv_len / 4; // 16 blocks
    const kb: u32 = 512;
    const d: usize = 256;
    const out_elems: usize = @as(usize, hq) * q_len * d;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const q_q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(q_len), 256 }, .int8);
    const q_s = try arena.allocTensor(&.{@intCast(@as(usize, hq) * q_len)}, .float32);
    const k_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
    const k_s = try arena.allocTensor(&.{@intCast(hkv * kv_len)}, .float32);
    const v_q = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), 256 }, .int8);
    const vm = try arena.allocTensor(&.{ 1, @intCast(hkv), 256 }, .float32);
    const blocks = try arena.allocTensor(&.{ 1, @intCast(q_len), @intCast(kb) }, .int32);
    const out_buf = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(q_len), 256 }, .bfloat16);

    fillI8(q_q.hostSlice(i8).?, 0xF3_0001);
    fillPosScales(q_s.hostSlice(f32).?, 0xF3_0002);
    fillI8(k_q.hostSlice(i8).?, 0xF3_0003);
    fillPosScales(k_s.hostSlice(f32).?, 0xF3_0004);
    fillI8(v_q.hostSlice(i8).?, 0xF3_0005);
    fillPosScales(vm.hostSlice(f32).?, 0xF3_0006);

    // Offset = 56 -> t0=0..7 map to positions 56..63 (tail blocks 14 and 15).
    // Select blocks 0..13 (14 blocks > SB=8 -> exercises multi-step run_merged_steps!).
    const q_off: i32 = 56;
    @memset(blocks.hostSlice(i32).?, SENTINEL);
    for (0..q_len) |t| {
        const row = blocks.hostSlice(i32).?[t * kb .. (t + 1) * kb];
        for (0..14) |bi| row[bi] = @intCast(bi);
    }

    // Save clean baseline copies of float inputs & clean GPU output.
    const qs_clean = try allocator.dupe(f32, q_s.hostSlice(f32).?);
    defer allocator.free(qs_clean);
    const ks_clean = try allocator.dupe(f32, k_s.hostSlice(f32).?);
    defer allocator.free(ks_clean);
    const vm_clean = try allocator.dupe(f32, vm.hostSlice(f32).?);
    defer allocator.free(vm_clean);
    const qq_clean = try allocator.dupe(i8, q_q.hostSlice(i8).?);
    defer allocator.free(qq_clean);

    try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
    const base_out = try allocator.dupe(u16, out_buf.hostSlice(u16).?);
    defer allocator.free(base_out);

    var nonzero_cnt: usize = 0;
    for (base_out) |bits| {
        try std.testing.expect(!isBf16NonFinite(bits));
        if (bits != 0) nonzero_cnt += 1;
    }
    try std.testing.expect(nonzero_cnt > out_elems / 2);

    const out_s = out_buf.hostSlice(u16).?;
    const qs_s = q_s.hostSlice(f32).?;
    const ks_s = k_s.hostSlice(f32).?;
    const vm_s = vm.hostSlice(f32).?;
    const qq_s = q_q.hostSlice(i8).?;

    // Case 1: q_s = NaN on (head=3, token=2) -> all 256 channels NaN; all other rows bit-identical.
    {
        @memcpy(qs_s, qs_clean);
        qs_s[3 * q_len + 2] = std.math.nan(f32);
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                if (h == 3 and t == 2) {
                    for (out_s[row_off .. row_off + d], 0..) |bits, c| {
                        if (!isBf16NaN(bits)) {
                            std.debug.print("[FAIL Case 1 q_s=NaN] h=3 t=2 c={d} got bf16=0x{x:0>4} (expected NaN)\n", .{ c, bits });
                            return error.TestUnexpectedResult;
                        }
                    }
                } else {
                    try std.testing.expectEqualSlices(u16, base_out[row_off .. row_off + d], out_s[row_off .. row_off + d]);
                }
            }
        }
        @memcpy(qs_s, qs_clean);
    }

    // Case 2: q_s = +Inf (head=1, token=4) and q_s = -Inf (head=9, token=5, plus zeroed q_q on head=10, token=5 with +Inf).
    {
        @memcpy(qs_s, qs_clean);
        @memcpy(qq_s, qq_clean);
        qs_s[1 * q_len + 4] = std.math.inf(f32);
        qs_s[9 * q_len + 5] = -std.math.inf(f32);
        qs_s[10 * q_len + 5] = std.math.inf(f32);
        @memset(qq_s[(10 * q_len + 5) * d .. (10 * q_len + 6) * d], 0);
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                const poisoned = (h == 1 and t == 4) or (h == 9 and t == 5) or (h == 10 and t == 5);
                if (poisoned) {
                    for (out_s[row_off .. row_off + d], 0..) |bits, c| {
                        if (!isBf16NonFinite(bits)) {
                            std.debug.print("[FAIL Case 2 q_s=+/-Inf] h={d} t={d} c={d} got bf16=0x{x:0>4} (expected non-finite)\n", .{ h, t, c, bits });
                            return error.TestUnexpectedResult;
                        }
                    }
                } else {
                    try std.testing.expectEqualSlices(u16, base_out[row_off .. row_off + d], out_s[row_off .. row_off + d]);
                }
            }
        }
        @memcpy(qs_s, qs_clean);
        @memcpy(qq_s, qq_clean);
    }

    // Case 3 & 4: single visible key k_s = NaN / +Inf / -Inf in kvh=1 (block 5, key offset 21) ->
    // all heads h=8..15 poisoned, kvh=0 (h=0..7) bit-identical!
    const ks_bad_vals = [_]struct { label: []const u8, val: f32 }{
        .{ .label = "k_s=NaN", .val = std.math.nan(f32) },
        .{ .label = "k_s=+Inf", .val = std.math.inf(f32) },
        .{ .label = "k_s=-Inf", .val = -std.math.inf(f32) },
    };
    for (ks_bad_vals) |tc| {
        @memcpy(ks_s, ks_clean);
        ks_s[1 * kv_len + 21] = tc.val; // single visible key in kvh=1, block 5, lane 1
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                if (h >= 8) {
                    for (out_s[row_off .. row_off + d], 0..) |bits, c| {
                        if (!isBf16NonFinite(bits)) {
                            std.debug.print("[FAIL Case 3/4 {s}] h={d} t={d} c={d} got bf16=0x{x:0>4} (expected non-finite)\n", .{ tc.label, h, t, c, bits });
                            return error.TestUnexpectedResult;
                        }
                    }
                } else {
                    try std.testing.expectEqualSlices(u16, base_out[row_off .. row_off + d], out_s[row_off .. row_off + d]);
                }
            }
        }
    }
    @memcpy(ks_s, ks_clean);

    // Case 5: k_s = NaN ONLY on a causally masked-out future key inside partial tail block 14
    // (key pos 57 = block 14, sub-index 1):
    //   - t0=0 has p0=56 -> sees only pos 56 (nv0=1, pos 57 is MASKED) -> MUST match base_out bit-for-bit!
    //   - t1=1 has p1=57 -> sees pos 56..57 (nv1=2, pos 57 is VISIBLE) -> MUST be NaN on all heads of kvh=0!
    {
        @memcpy(ks_s, ks_clean);
        ks_s[0 * kv_len + 57] = std.math.nan(f32);
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        for (0..8) |h| {
            const r0 = (h * q_len + 0) * d;
            try std.testing.expectEqualSlices(u16, base_out[r0 .. r0 + d], out_s[r0 .. r0 + d]);
            const r1 = (h * q_len + 1) * d;
            for (out_s[r1 .. r1 + d], 0..) |bits, c| {
                if (!isBf16NaN(bits)) {
                    std.debug.print("[FAIL Case 5 tail masked/visible] h={d} t=1 c={d} got bf16=0x{x:0>4} (expected NaN)\n", .{ h, c, bits });
                    return error.TestUnexpectedResult;
                }
            }
        }
        @memcpy(ks_s, ks_clean);
    }

    // Case 6: vm = NaN, +Inf, -Inf on specific channels of kvh=0 (c=7, c=71, c=199) ->
    // exact channels non-finite (normal AND empty-KV LA==0); all other channels bit-identical.
    {
        @memcpy(vm_s, vm_clean);
        vm_s[7] = std.math.nan(f32);
        vm_s[71] = std.math.inf(f32);
        vm_s[199] = -std.math.inf(f32);
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                for (0..d) |c| {
                    const is_bad_ch = (h < 8) and (c == 7 or c == 71 or c == 199);
                    if (is_bad_ch) {
                        if (!isBf16NonFinite(out_s[row_off + c])) {
                            std.debug.print("[FAIL Case 6 vm nonfinite] h={d} t={d} c={d} got bf16=0x{x:0>4}\n", .{ h, t, c, out_s[row_off + c] });
                            return error.TestUnexpectedResult;
                        }
                    } else {
                        try std.testing.expectEqual(base_out[row_off + c], out_s[row_off + c]);
                    }
                }
            }
        }

        // Empty-KV row (offset=-10 -> LA==0, LB==0): vm non-finite channels must still propagate non-finite,
        // while clean channels remain exact 0.0f.
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, -10, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                for (0..d) |c| {
                    const is_bad_ch = (h < 8) and (c == 7 or c == 71 or c == 199);
                    if (is_bad_ch) {
                        if (!isBf16NonFinite(out_s[row_off + c])) {
                            std.debug.print("[FAIL Case 6b empty-KV vm nonfinite] h={d} t={d} c={d} got bf16=0x{x:0>4}\n", .{ h, t, c, out_s[row_off + c] });
                            return error.TestUnexpectedResult;
                        }
                    } else {
                        try std.testing.expectEqual(@as(u16, 0), out_s[row_off + c]);
                    }
                }
            }
        }
        @memcpy(vm_s, vm_clean);
    }

    // Case 7: q_s = NaN on an empty-KV row (offset=-10 -> LA==0, LB==0) -> all 256 channels NaN,
    // while clean empty-KV rows remain exact 0.0f.
    {
        @memcpy(qs_s, qs_clean);
        qs_s[5 * q_len + 0] = std.math.nan(f32);
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, -10, kv_len, n_blk);
        for (0..hq) |h| {
            for (0..q_len) |t| {
                const row_off = (h * q_len + t) * d;
                if (h == 5 and t == 0) {
                    for (out_s[row_off .. row_off + d], 0..) |bits, c| {
                        if (!isBf16NaN(bits)) {
                            std.debug.print("[FAIL Case 7 empty-KV q_s=NaN] h=5 t=0 c={d} got bf16=0x{x:0>4}\n", .{ c, bits });
                            return error.TestUnexpectedResult;
                        }
                    }
                } else {
                    for (out_s[row_off .. row_off + d]) |bits| try std.testing.expectEqual(@as(u16, 0), bits);
                }
            }
        }
        @memcpy(qs_s, qs_clean);
    }

    // Case 8: finite score overflow (q_s = 1e35f, k_s = 1e35f -> q_s * k_s = +Inf on visible lane)
    // must propagate non-finite BF16 (never silently zeroed).
    {
        @memcpy(qs_s, qs_clean);
        @memcpy(ks_s, ks_clean);
        qs_s[2 * q_len + 6] = 1.0e35;
        ks_s[0 * kv_len + 10] = 1.0e35;
        try runKernel(&ctx, q_q, q_s, k_q, k_s, v_q, blocks, vm, out_buf, q_off, kv_len, n_blk);
        const row_off = (2 * q_len + 6) * d;
        for (out_s[row_off .. row_off + d], 0..) |bits, c| {
            if (!isBf16NonFinite(bits)) {
                std.debug.print("[FAIL Case 8 score overflow] h=2 t=6 c={d} got bf16=0x{x:0>4} (expected non-finite)\n", .{ c, bits });
                return error.TestUnexpectedResult;
            }
        }
        @memcpy(qs_s, qs_clean);
        @memcpy(ks_s, ks_clean);
    }

    std.debug.print("[GPU-QSA-PREFILL-NONFINITE] all 8 NaN/Inf propagation & finite-isolation cases PASS\n", .{});
}
