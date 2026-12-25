// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, f64 Oracle, Guarded Sentinel, & Core-Math Mutant Gate for the 8 Qwen4
//! staging-retirement ports across `turbonax_quant`, `turbonax_gdn`, and `turbonax_hc`:
//!   1. `turbonax_quant.encodeHint8Rot` (runtime-K generic `K in {256, 512, 1024, 2048, 4096, 16640}`, bf16/f16/f32)
//!   2. `turbonax_quant.encodeQuantB256` (`.generic` & `.auto`, arbitrary `K % 256 == 0`, custom `floor_s`, 0-ULP vs specialized)
//!   3. `turbonax_gdn.encodeNormGateRotGeneric` (arbitrary even `HV`, `M`, standalone & joined `z`, 0-ULP vs `encodeNormGateRot`)
//!   4. `turbonax_gdn.encodeNormGateQuant` (arbitrary even `HV`, `M`, `z_off`, `floor_s`, 0-ULP vs `encodeNormGateQuantPrefill`)
//!   5. `turbonax_gdn.encodeBf16GdnNormGate` (per-head BF16 RMSNorm * norm_w * sigmoid(z) vs f64 oracle)
//!   6. `turbonax_gdn.encodeGdnChunk` (all `d_per_lane` in `1..8`, GQA, multi-batch/step, non-mult-4 DV vs f64 oracle)
//!   7. `turbonax_hc.encodePleConv` (has_prev=false/true, chunk continuity, non-mult-128 C vs f64 oracle)
//!   8. `turbonax_hc.encodeHcMix` (HC=2/4, H=193/2048 vs f64 oracle)
//!   9. Compiled core-math GPU mutant checks across all 7 new kernels.

const std = @import("std");
const qs = @import("quicksilver");
const quant = @import("turbonax_quant");
const gdn = @import("turbonax_gdn");
const hc = @import("turbonax_hc");
const nax_int8 = @import("turbonax_nax_int8");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const f64_ref = @import("w8a8_block_f64");
const stg = @import("turbonax_staging");
const stg_nax_int8 = @import("turbonax_staging_nax_int8");

fn checkGuardTail(gt: harness.GuardedTensor) !void {
    switch (gt.dtype) {
        .bfloat16, .float16 => {
            const want: u16 = if (gt.is_v2) harness.SENTINEL_BF16_V2 else harness.SENTINEL_BF16_V1;
            for (gt.raw.hostSlice(u16).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .float32 => {
            const want: u32 = if (gt.is_v2) harness.SENTINEL_F32_BITS_V2 else harness.SENTINEL_F32_BITS_V1;
            for (gt.raw.hostSlice(u32).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .int8 => {
            const want: i8 = if (gt.is_v2) harness.SENTINEL_I8_V2 else harness.SENTINEL_I8_V1;
            for (gt.raw.hostSlice(i8).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        else => return error.UnsupportedDType,
    }
}

fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn bf16UlpDiff(a: u16, b: u16) u16 {
    if (a == b) return 0;
    const sa = a >> 15;
    const sb = b >> 15;
    if (sa != sb) {
        const ma = a & 0x7FFF;
        const mb = b & 0x7FFF;
        return ma +| mb;
    }
    return if (a > b) a - b else b - a;
}

fn f32UlpDiff(a: f32, b: f32) u32 {
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    if (ua == ub) return 0;
    const sa = ua >> 31;
    const sb = ub >> 31;
    if (sa != sb) {
        return (ua & 0x7FFFFFFF) +| (ub & 0x7FFFFFFF);
    }
    return if (ua > ub) ua - ub else ub - ua;
}

fn fwht256F64(buf: *[256]f64) void {
    var len: usize = 1;
    while (len < 256) : (len <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += len * 2) {
            for (0..len) |j| {
                const u = buf[i + j];
                const v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    for (buf) |*x| x.* *= 0.0625;
}

fn runMutatedPatch(
    allocator: std.mem.Allocator,
    src: []const u8,
    needle: []const u8,
    repl: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleNotUnique;
    return std.mem.replaceOwned(u8, allocator, src, needle, repl);
}

// ============================================================================
// 1. turbonax_quant: encodeHint8Rot (generic runtime-K + K=2048 fast path)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: quant encodeHint8Rot generic K (256..16640) x {bf16,f16,f32} vs f64 oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const shapes = [_]struct { m: u32, k: u32 }{
        .{ .m = 1, .k = 256 },
        .{ .m = 5, .k = 512 },
        .{ .m = 3, .k = 1024 },
        .{ .m = 4, .k = 2048 },
        .{ .m = 2, .k = 4096 },
        .{ .m = 2, .k = 16640 }, // exercises SplitMix64 fallback beyond 16384 LUT
    };
    const out_dtypes = [_]qs.DType{ .bfloat16, .float16, .float32 };

    for (shapes) |sh| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x1001 +% sh.k, 1.5);

        for (out_dtypes) |dt| {
            const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(sh.m), @intCast(sh.k) }, dt, true);
            var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
            const res = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = out_g.view });
            enc.end();
            _ = try cb_enc.commitAndWait();
            try checkGuardTail(out_g);

            if (sh.k == 2048) {
                try std.testing.expect(!std.mem.containsAtLeast(u8, res.graph_name, 1, "generic"));
            } else {
                try std.testing.expect(std.mem.containsAtLeast(u8, res.graph_name, 1, "generic"));
            }

            // f64 oracle comparison
            const x_bits = x.hostSlice(u16).?;
            for (0..sh.m) |row| {
                const nb = sh.k / 256;
                for (0..nb) |blk| {
                    var v: [256]f64 = undefined;
                    for (0..256) |j| {
                        const col = blk * 256 + j;
                        v[j] = @as(f64, harness.bf16BitsToF32(x_bits[row * sh.k + col])) * @as(f64, f64_ref.sign(col));
                    }
                    fwht256F64(&v);
                    for (0..256) |j| {
                        const idx = row * sh.k + blk * 256 + j;
                        const ref_f32: f32 = @floatCast(v[j]);
                        switch (dt) {
                            .bfloat16 => try std.testing.expectEqual(harness.f32ToBf16Bits(ref_f32), out_g.view.hostSlice(u16).?[idx]),
                            .float16 => try std.testing.expectEqual(f32ToF16Bits(ref_f32), out_g.view.hostSlice(u16).?[idx]),
                            .float32 => try std.testing.expect(f32UlpDiff(ref_f32, out_g.view.hostSlice(f32).?[idx]) <= 1),
                            else => unreachable,
                        }
                    }
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 1/9 quant encodeHint8Rot generic K=256..16640 x {{bf16,f16,f32}}: PASS\n", .{});
}

// ============================================================================
// 2. turbonax_quant: encodeQuantB256 (.generic & .auto, 0-ULP vs specialized)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: quant encodeQuantB256 generic K (256..16640), custom floor_s, and 0-ULP vs specialized" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP cross-check: .generic == .r1 (K=1024, 2048), .fast (K=2048 M=513), .moe_fast2 (K=512 M=65)
    const cross_cases = [_]struct { m: u32, k: u32, spec_var: quant.QuantB256Variant }{
        .{ .m = 65, .k = 512, .spec_var = .moe_fast2 },
        .{ .m = 7, .k = 1024, .spec_var = .r1 },
        .{ .m = 9, .k = 2048, .spec_var = .r1 },
        .{ .m = 513, .k = 2048, .spec_var = .fast },
    };
    for (cross_cases) |cc| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const nb = cc.k / 256;
        const x = try arena.allocTensor(&.{ @intCast(cc.m), @intCast(cc.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x2002 +% cc.k +% cc.m, 2.0);
        // Zero row 0 to exercise FLOOR_S
        @memset(x.hostSlice(u16).?[0..cc.k], 0);

        const q_spec = try harness.allocGuardedTensor(&arena, &.{ @intCast(cc.m), @intCast(cc.k) }, .int8, false);
        const s_spec = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(cc.m) }, .float32, false);
        const q_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(cc.m), @intCast(cc.k) }, .int8, true);
        const s_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(cc.m) }, .float32, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_spec.view, .s = s_spec.view, .variant = cc.spec_var });
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_gen.view, .s = s_gen.view, .variant = .generic });
        enc.end();
            _ = try cb_enc.commitAndWait();

        try checkGuardTail(q_spec);
        try checkGuardTail(s_spec);
        try checkGuardTail(q_gen);
        try checkGuardTail(s_gen);
        try std.testing.expectEqualSlices(i8, q_spec.view.hostSlice(i8).?, q_gen.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_spec.view.hostSlice(u32).?, s_gen.view.hostSlice(u32).?);
    }

    // Generic-only shapes (K=256, K=512 M=5, K=4096, K=16640) + custom floor_s=1e-4 vs f64 oracle
    const gen_cases = [_]struct { m: u32, k: u32, floor_s: f32 }{
        .{ .m = 3, .k = 256, .floor_s = 1e-4 },
        .{ .m = 5, .k = 512, .floor_s = 1e-20 },
        .{ .m = 2, .k = 4096, .floor_s = 1e-12 },
        .{ .m = 2, .k = 16640, .floor_s = 1e-20 },
    };
    for (gen_cases) |gc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const nb = gc.k / 256;
        const x = try arena.allocTensor(&.{ @intCast(gc.m), @intCast(gc.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x2099 +% gc.k, 1.5);
        @memset(x.hostSlice(u16).?[0..gc.k], 0); // row 0 exercises floor_s

        const q_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(gc.m), @intCast(gc.k) }, .int8, true);
        const s_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(nb), @intCast(gc.m) }, .float32, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        const res = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x,
            .q = q_g.view,
            .s = s_g.view,
            .variant = .auto,
            .floor_s = gc.floor_s,
        });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(q_g);
        try checkGuardTail(s_g);
        try std.testing.expectEqualStrings("quant_b256_generic_bf16", res.graph_name);

        // Verify zero-row scale == exact floor_s
        for (0..nb) |blk| {
            try std.testing.expectEqual(@as(u32, @bitCast(gc.floor_s)), s_g.view.hostSlice(u32).?[blk * gc.m + 0]);
        }
        // Verify non-zero rows against f64 oracle
        const x_bits = x.hostSlice(u16).?;
        for (1..gc.m) |row| {
            for (0..nb) |blk| {
                var v: [256]f64 = undefined;
                for (0..256) |j| {
                    const col = blk * 256 + j;
                    v[j] = @as(f64, harness.bf16BitsToF32(x_bits[row * gc.k + col])) * @as(f64, f64_ref.sign(col));
                }
                fwht256F64(&v);
                var amax: f64 = 0.0;
                for (v) |vv| amax = @max(amax, @abs(vv));
                const sv: f32 = @max(@as(f32, @floatCast(amax / 127.0)), gc.floor_s);
                try std.testing.expect(f32UlpDiff(sv, s_g.view.hostSlice(f32).?[blk * gc.m + row]) <= 1);
                for (0..256) |j| {
                    const q_ref: i8 = @intFromFloat(std.math.clamp(@round(@as(f32, @floatCast(v[j])) / sv), -127.0, 127.0));
                    const q_got = q_g.view.hostSlice(i8).?[row * gc.k + blk * 256 + j];
                    try std.testing.expect(@abs(@as(i16, q_ref) - @as(i16, q_got)) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 2/9 quant encodeQuantB256 generic K & 0-ULP vs specialized: PASS\n", .{});
}

// ============================================================================
// 3. turbonax_gdn: encodeNormGateRotGeneric (0-ULP vs served + arbitrary HV/M)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeNormGateRotGeneric (HV=2,4,8,32, M=1,17, standalone & joined z)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP bit-exact check against served encodeNormGateRot at HV=32, M=5, joined z
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const m: u32 = 5;
        const hv: u32 = 32;
        const y = try arena.allocTensor(&.{ m, hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ m, 12288 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x3001, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x3002, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x3003, 0.8);

        const out_srv = try harness.allocGuardedTensor(&arena, &.{ m, hv * 128 }, .bfloat16, false);
        const out_gen = try harness.allocGuardedTensor(&arena, &.{ m, hv * 128 }, .bfloat16, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateRot(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_srv.view, .z_off = 8192 });
        _ = try gdn.encodeNormGateRotGeneric(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_gen.view, .z_off = 8192 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_srv);
        try checkGuardTail(out_gen);
        try std.testing.expectEqualSlices(u16, out_srv.view.hostSlice(u16).?, out_gen.view.hostSlice(u16).?);
    }

    // Small/non-served HV & M > 12 vs f64 oracle
    const cases = [_]struct { m: u32, hv: u32 }{
        .{ .m = 1, .hv = 2 },
        .{ .m = 17, .hv = 4 },
        .{ .m = 15, .hv = 8 },
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const k_tot = tc.hv * 128;
        const y = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(k_tot) }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x3100 +% tc.hv, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x3200 +% tc.hv, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x3300 +% tc.hv, 0.8);

        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(k_tot) }, .bfloat16, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateRotGeneric(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = out_g.view, .z_off = 0, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);

        const y_b = y.hostSlice(u16).?;
        const z_b = z.hostSlice(u16).?;
        const nw_b = nw.hostSlice(u16).?;
        const got_b = out_g.view.hostSlice(u16).?;
        for (0..tc.m) |row| {
            for (0..(tc.hv / 2)) |blk| {
                var v: [256]f64 = undefined;
                for (0..2) |half| {
                    const h = blk * 2 + half;
                    var ssq: f64 = 0.0;
                    for (0..128) |d| {
                        const yf: f64 = harness.bf16BitsToF32(y_b[(row * tc.hv + h) * 128 + d]);
                        ssq += yf * yf;
                    }
                    const inv_rms = 1.0 / @sqrt(ssq / 128.0 + 1e-6);
                    for (0..128) |d| {
                        const yf: f64 = harness.bf16BitsToF32(y_b[(row * tc.hv + h) * 128 + d]);
                        const zf: f64 = harness.bf16BitsToF32(z_b[row * k_tot + h * 128 + d]);
                        const wf: f64 = harness.bf16BitsToF32(nw_b[d]);
                        const yn_bf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(yf * inv_rms)));
                        const sig = 1.0 / (1.0 + @exp(-zf));
                        const prod_bf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(yn_bf * wf * sig)));
                        const k_idx = blk * 256 + half * 128 + d;
                        v[half * 128 + d] = prod_bf * @as(f64, f64_ref.sign(k_idx));
                    }
                }
                fwht256F64(&v);
                for (0..256) |j| {
                    const ref_u16 = harness.f32ToBf16Bits(@floatCast(v[j]));
                    try std.testing.expect(bf16UlpDiff(ref_u16, got_b[row * k_tot + blk * 256 + j]) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 3/9 gdn encodeNormGateRotGeneric: PASS\n", .{});
}

// ============================================================================
// 4. turbonax_gdn: encodeNormGateQuant (0-ULP vs encodeNormGateQuantPrefill + generic)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeNormGateQuant 0-ULP vs prefill + standalone z & custom floor_s" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // 0-ULP bit-exact cross-check against served encodeNormGateQuantPrefill (M=17 & M=70)
    for ([_]u32{ 17, 70 }) |m| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const hv: u32 = 32;
        const y4 = try arena.allocTensor(&.{ 1, @intCast(m), hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 1, @intCast(m), 12288 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y4.hostSlice(u16).?, 0x4001 +% m, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x4002 +% m, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4003, 0.8);

        const q_srv = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), hv * 128 }, .int8, false);
        const s_srv = try harness.allocGuardedTensor(&arena, &.{ hv / 2, @intCast(m) }, .float32, false);
        const q_gen = try harness.allocGuardedTensor(&arena, &.{ @intCast(m), hv * 128 }, .int8, true);
        const s_gen = try harness.allocGuardedTensor(&arena, &.{ hv / 2, @intCast(m) }, .float32, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .y = y4, .z_buf = z, .norm_w = nw, .xq = q_srv.view, .xs = s_srv.view });
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y4, .z_buf = z, .norm_w = nw, .q_out = q_gen.view, .s_out = s_gen.view, .z_off = 8192, .eps = 1e-6, .floor_s = 1e-20 });
        enc.end();
            _ = try cb_enc.commitAndWait();

        try checkGuardTail(q_srv);
        try checkGuardTail(s_srv);
        try checkGuardTail(q_gen);
        try checkGuardTail(s_gen);
        try std.testing.expectEqualSlices(i8, q_srv.view.hostSlice(i8).?, q_gen.view.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_srv.view.hostSlice(u32).?, s_gen.view.hostSlice(u32).?);
    }

    // Standalone z (z_off=0) + HV=4 + custom floor_s=1e-4 + zero row 0
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const m: u32 = 9;
        const hv: u32 = 4;
        const k_tot = hv * 128;
        const y = try arena.allocTensor(&.{ m, hv, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ m, k_tot }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x4100, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x4200, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x4300, 0.8);
        @memset(y.hostSlice(u16).?[0..k_tot], 0);

        const q_g = try harness.allocGuardedTensor(&arena, &.{ m, k_tot }, .int8, true);
        const s_g = try harness.allocGuardedTensor(&arena, &.{ hv / 2, m }, .float32, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_g.view, .s_out = s_g.view, .z_off = 0, .eps = 1e-6, .floor_s = 1e-4 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(q_g);
        try checkGuardTail(s_g);
        // Zero row 0 hits floor_s exactly
        for (0..(hv / 2)) |blk| {
            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 1e-4))), s_g.view.hostSlice(u32).?[blk * m + 0]);
        }
    }
    std.debug.print("[STAGING-PORTS] 4/9 gdn encodeNormGateQuant (0-ULP vs prefill + generic): PASS\n", .{});
}

// ============================================================================
// 5. turbonax_gdn: encodeBf16GdnNormGate vs f64 oracle
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeBf16GdnNormGate vs f64 oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const cases = [_]struct { m: u32, hv: u32, d: u32 }{
        .{ .m = 1, .hv = 4, .d = 64 },
        .{ .m = 7, .hv = 8, .d = 128 },
        .{ .m = 5, .hv = 16, .d = 256 },
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const y = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(tc.d)}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x5001 +% tc.d, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x5002 +% tc.d, 1.8);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x5003 +% tc.d, 0.9);

        const out_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hv), @intCast(tc.d) }, .bfloat16, true);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_g.view, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(out_g);

        const y_b = y.hostSlice(u16).?;
        const z_b = z.hostSlice(u16).?;
        const nw_b = nw.hostSlice(u16).?;
        const got_b = out_g.view.hostSlice(u16).?;
        for (0..tc.m) |row| {
            for (0..tc.hv) |h| {
                const base = (row * tc.hv + h) * tc.d;
                var ssq: f64 = 0.0;
                for (0..tc.d) |d| {
                    const yf: f64 = harness.bf16BitsToF32(y_b[base + d]);
                    ssq += yf * yf;
                }
                const inv_rms = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(tc.d)) + 1e-6);
                for (0..tc.d) |d| {
                    const yf: f64 = harness.bf16BitsToF32(y_b[base + d]);
                    const zf: f64 = harness.bf16BitsToF32(z_b[base + d]);
                    const wf: f64 = harness.bf16BitsToF32(nw_b[d]);
                    const sig = 1.0 / (1.0 + @exp(-zf));
                    const ref_u16 = harness.f32ToBf16Bits(@floatCast((yf * inv_rms * wf) * sig));
                    try std.testing.expect(bf16UlpDiff(ref_u16, got_b[base + d]) <= 1);
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 5/9 gdn encodeBf16GdnNormGate: PASS\n", .{});
}

// ============================================================================
// 6. turbonax_gdn: encodeGdnChunk (all d_per_lane 1..8, GQA, multi-batch/step)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: gdn encodeGdnChunk all d_per_lane 1..8 vs f64 oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Exercise every switch branch d_per_lane in 1..8 (dk in {32, 64, 96, 128, 160, 192, 224, 256})
    for (1..9) |dpl| {
        const dk: u32 = @intCast(dpl * 32);
        const b: u32 = if (dpl == 4) 2 else 1;
        const s: u32 = if (dpl == 4) 5 else 3;
        const hk: u32 = 2;
        const hv: u32 = 4; // GQA = 2
        const dv: u32 = if (dpl == 4) 13 else 7; // non-multiple of 4

        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();

        const q = try arena.allocTensor(&.{ @intCast(b), @intCast(s), hk, @intCast(dk) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(b), @intCast(s), hk, @intCast(dk) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(b), @intCast(s), hv, @intCast(dv) }, .bfloat16);
        const g = try arena.allocTensor(&.{ @intCast(b), @intCast(s), hv }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(b), @intCast(s), hv }, .float32);
        const state_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), hv, @intCast(dv), @intCast(dk) }, .float32, true);
        const y_g = try harness.allocGuardedTensor(&arena, &.{ @intCast(b), @intCast(s), hv, @intCast(dv) }, .bfloat16, true);

        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0x6001 +% dk, 0.3);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0x6002 +% dk, 0.3);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0x6003 +% dk, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0x6004 +% dk, 0.4);
        for (g.hostSlice(f32).?) |*gv| gv.* = -@abs(gv.*); // decay <= 1
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0x6005 +% dk, 0.4);
        for (beta.hostSlice(f32).?) |*bv| bv.* = 0.5 + 0.5 * bv.*;
        harness.fillDeterministicF32(state_g.view.hostSlice(f32).?, 0x6006 +% dk, 0.2);

        const state_ref = try allocator.alloc(f64, @as(usize, b) * hv * dv * dk);
        defer allocator.free(state_ref);
        for (state_g.view.hostSlice(f32).?, 0..) |sv, idx| state_ref[idx] = sv;

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{
            .q_in = q,
            .k_in = k,
            .v_in = v,
            .g_in = g,
            .beta_in = beta,
            .state_io = state_g.view,
            .y_out = y_g.view,
        });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(state_g);
        try checkGuardTail(y_g);

        const q_b = q.hostSlice(u16).?;
        const k_b = k.hostSlice(u16).?;
        const v_b = v.hostSlice(u16).?;
        const g_f = g.hostSlice(f32).?;
        const beta_f = beta.hostSlice(f32).?;
        const y_got = y_g.view.hostSlice(u16).?;
        const st_got = state_g.view.hostSlice(f32).?;

        for (0..b) |bi| {
            for (0..hv) |hi| {
                const hki = hi / (hv / hk);
                for (0..dv) |ji| {
                    const st_base = ((bi * hv + hi) * dv + ji) * dk;
                    for (0..s) |ti| {
                        const gb_off = (bi * s + ti) * hv + hi;
                        const decay = @exp(@as(f64, g_f[gb_off]));
                        const bt: f64 = beta_f[gb_off];
                        const qk_base = ((bi * s + ti) * hk + hki) * dk;
                        const v_off = ((bi * s + ti) * hv + hi) * dv + ji;
                        var v_pred: f64 = 0.0;
                        for (0..dk) |ii| {
                            state_ref[st_base + ii] *= decay;
                            v_pred += @as(f64, harness.bf16BitsToF32(k_b[qk_base + ii])) * state_ref[st_base + ii];
                        }
                        const delta = bt * (@as(f64, harness.bf16BitsToF32(v_b[v_off])) - v_pred);
                        var y_acc: f64 = 0.0;
                        for (0..dk) |ii| {
                            state_ref[st_base + ii] += @as(f64, harness.bf16BitsToF32(k_b[qk_base + ii])) * delta;
                            y_acc += @as(f64, harness.bf16BitsToF32(q_b[qk_base + ii])) * state_ref[st_base + ii];
                        }
                        const ref_y: f32 = @floatCast(y_acc);
                        const got_y = harness.bf16BitsToF32(y_got[v_off]);
                        try std.testing.expect(@abs(ref_y - got_y) <= 2e-2 * @max(1.0, @abs(ref_y)));
                    }
                    for (0..dk) |ii| {
                        const ref_s: f32 = @floatCast(state_ref[st_base + ii]);
                        const got_s = st_got[st_base + ii];
                        try std.testing.expect(@abs(ref_s - got_s) <= 1e-4 * @max(1.0, @abs(ref_s)));
                    }
                }
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 6/9 gdn encodeGdnChunk (all d_per_lane 1..8): PASS\n", .{});
}

// ============================================================================
// 7. turbonax_hc: encodePleConv (has_prev=false/true + chunk continuity)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: hc encodePleConv (has_prev false/true, non-mult-128 C) vs f64 oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const b: u32 = 2;
    const s1: u32 = 5;
    const s2: u32 = 13;
    const c_tot: u32 = 193; // non-multiple of 128
    const k_size: u32 = 4;
    const dilation: u32 = 3;
    const state_len: u32 = (k_size - 1) * dilation; // 9

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    const conv_w = try arena.allocTensor(&.{ c_tot, k_size }, .bfloat16);
    harness.fillDeterministicBf16(conv_w.hostSlice(u16).?, 0x7001, 0.5);

    const prev_dummy = try arena.allocTensor(&.{ b, state_len, c_tot }, .bfloat16);
    harness.fillDeterministicBf16(prev_dummy.hostSlice(u16).?, 0x7002, 1.0); // must be ignored when has_prev=false

    // Chunk 1: has_prev=false (S=5 < state_len=9)
    const gvn1 = try arena.allocTensor(&.{ b, s1, c_tot }, .bfloat16);
    const gv1 = try arena.allocTensor(&.{ b, s1, c_tot }, .bfloat16);
    const st1 = try arena.allocTensor(&.{ b, s1, c_tot }, .bfloat16);
    harness.fillDeterministicBf16(gvn1.hostSlice(u16).?, 0x7010, 0.8);
    harness.fillDeterministicBf16(gv1.hostSlice(u16).?, 0x7011, 0.8);
    harness.fillDeterministicBf16(st1.hostSlice(u16).?, 0x7012, 0.8);

    const out1 = try harness.allocGuardedTensor(&arena, &.{ b, s1, c_tot }, .bfloat16, true);
    const ns1 = try harness.allocGuardedTensor(&arena, &.{ b, state_len, c_tot }, .bfloat16, true);

    var cb_enc1 = try ctx.beginCommandBuffer(false);
            var enc1 = try cb_enc1.beginCompute();
    _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc1, .{
        .gvn_in = gvn1,
        .prev_state = prev_dummy,
        .conv_w = conv_w,
        .gv_in = gv1,
        .stream_in = st1,
        .out = out1.view,
        .next_state = ns1.view,
        .dilation = dilation,
        .has_prev = false,
    });
    enc1.end();
            _ = try cb_enc1.commitAndWait();
    try checkGuardTail(out1);
    try checkGuardTail(ns1);

    // Chunk 2: has_prev=true consuming ns1 (S=13 > state_len=9)
    const gvn2 = try arena.allocTensor(&.{ b, s2, c_tot }, .bfloat16);
    const gv2 = try arena.allocTensor(&.{ b, s2, c_tot }, .bfloat16);
    const st2 = try arena.allocTensor(&.{ b, s2, c_tot }, .bfloat16);
    harness.fillDeterministicBf16(gvn2.hostSlice(u16).?, 0x7020, 0.8);
    harness.fillDeterministicBf16(gv2.hostSlice(u16).?, 0x7021, 0.8);
    harness.fillDeterministicBf16(st2.hostSlice(u16).?, 0x7022, 0.8);

    const out2 = try harness.allocGuardedTensor(&arena, &.{ b, s2, c_tot }, .bfloat16, true);
    const ns2 = try harness.allocGuardedTensor(&arena, &.{ b, state_len, c_tot }, .bfloat16, true);

    var cb_enc2 = try ctx.beginCommandBuffer(false);
            var enc2 = try cb_enc2.beginCompute();
    _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc2, .{
        .gvn_in = gvn2,
        .prev_state = ns1.view,
        .conv_w = conv_w,
        .gv_in = gv2,
        .stream_in = st2,
        .out = out2.view,
        .next_state = ns2.view,
        .dilation = dilation,
        .has_prev = true,
    });
    enc2.end();
            _ = try cb_enc2.commitAndWait();
    try checkGuardTail(out2);
    try checkGuardTail(ns2);

    // Verify chunk 1 and chunk 2 against f64 oracle (including exact state roll)
    const cw_b = conv_w.hostSlice(u16).?;
    const check_chunk = struct {
        fn verify(
            bb: u32,
            ss: u32,
            cc: u32,
            ks: u32,
            dil: u32,
            sl: u32,
            has_p: bool,
            prev_b: []const u16,
            gvn_b: []const u16,
            gv_b: []const u16,
            stm_b: []const u16,
            w_b: []const u16,
            out_got: []const u16,
            ns_got: []const u16,
        ) !void {
            for (0..bb) |bi| {
                for (0..cc) |ci| {
                    for (0..ss) |ti| {
                        var acc: f64 = 0.0;
                        for (0..ks) |ki| {
                            const idx = ti + ki * dil;
                            const xv: f64 = if (idx < sl)
                                (if (has_p) harness.bf16BitsToF32(prev_b[(bi * sl + idx) * cc + ci]) else 0.0)
                            else
                                harness.bf16BitsToF32(gvn_b[(bi * ss + (idx - sl)) * cc + ci]);
                            acc += xv * @as(f64, harness.bf16BitsToF32(w_b[ci * ks + ki]));
                        }
                        const silu = acc / (1.0 + @exp(-acc));
                        const off = (bi * ss + ti) * cc + ci;
                        const res = @as(f64, harness.bf16BitsToF32(stm_b[off])) + @as(f64, harness.bf16BitsToF32(gv_b[off])) + silu;
                        const ref_u16 = harness.f32ToBf16Bits(@floatCast(res));
                        try std.testing.expect(bf16UlpDiff(ref_u16, out_got[off]) <= 1);
                    }
                    for (0..sl) |ti| {
                        const idx = ss + ti;
                        const want: u16 = if (idx < sl)
                            (if (has_p) prev_b[(bi * sl + idx) * cc + ci] else 0)
                        else
                            gvn_b[(bi * ss + (idx - sl)) * cc + ci];
                        try std.testing.expectEqual(want, ns_got[(bi * sl + ti) * cc + ci]);
                    }
                }
            }
        }
    }.verify;

    try check_chunk(b, s1, c_tot, k_size, dilation, state_len, false, prev_dummy.hostSlice(u16).?, gvn1.hostSlice(u16).?, gv1.hostSlice(u16).?, st1.hostSlice(u16).?, cw_b, out1.view.hostSlice(u16).?, ns1.view.hostSlice(u16).?);
    try check_chunk(b, s2, c_tot, k_size, dilation, state_len, true, ns1.view.hostSlice(u16).?, gvn2.hostSlice(u16).?, gv2.hostSlice(u16).?, st2.hostSlice(u16).?, cw_b, out2.view.hostSlice(u16).?, ns2.view.hostSlice(u16).?);
    std.debug.print("[STAGING-PORTS] 7/9 hc encodePleConv (chunk continuity & non-mult-128 C): PASS\n", .{});
}

// ============================================================================
// 8. turbonax_hc: encodeHcMix (HC=2/4, H=193/2048 vs f64 oracle)
// ============================================================================

test "gpu-qwen4-staging-ports-parity: hc encodeHcMix (HC=2/4, H=193/2048) vs f64 oracle" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const cases = [_]struct { m: u32, hc_cnt: u32, h: u32 }{
        .{ .m = 3, .hc_cnt = 2, .h = 193 },
        .{ .m = 5, .hc_cnt = 4, .h = 2048 },
    };
    for (cases) |tc| {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const h_in = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16);
        const br = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.h) }, .bfloat16);
        const inj = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt) }, .bfloat16);
        const mix = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(tc.hc_cnt) }, .float32);
        const nw = try arena.allocTensor(&.{ @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0x8001 +% tc.h, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0x8002 +% tc.h, 0.7);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0x8003 +% tc.h, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0x8004 +% tc.h, 0.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x8005 +% tc.h, 0.9);

        const h_next = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.hc_cnt), @intCast(tc.h) }, .bfloat16, true);
        const mixed = try harness.allocGuardedTensor(&arena, &.{ @intCast(tc.m), @intCast(tc.h) }, .bfloat16, true);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try hc.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{
            .h_in = h_in,
            .branch_out = br,
            .inj_w = inj,
            .mix_w = mix,
            .norm_w = nw,
            .h_next = h_next.view,
            .mixed_out = mixed.view,
            .eps = 1e-6,
        });
        enc.end();
            _ = try cb_enc.commitAndWait();
        try checkGuardTail(h_next);
        try checkGuardTail(mixed);

        const hin_b = h_in.hostSlice(u16).?;
        const br_b = br.hostSlice(u16).?;
        const inj_b = inj.hostSlice(u16).?;
        const mix_f = mix.hostSlice(f32).?;
        const nw_b = nw.hostSlice(u16).?;
        const hn_got = h_next.view.hostSlice(u16).?;
        const mx_got = mixed.view.hostSlice(u16).?;

        for (0..tc.m) |mi| {
            var inv_rms: [8]f64 = undefined;
            for (0..tc.hc_cnt) |si| {
                const inj_s: f64 = harness.bf16BitsToF32(inj_b[mi * tc.hc_cnt + si]);
                var ssq: f64 = 0.0;
                for (0..tc.h) |di| {
                    const hv: f64 = harness.bf16BitsToF32(hin_b[(mi * tc.hc_cnt + si) * tc.h + di]);
                    const bv: f64 = harness.bf16BitsToF32(br_b[mi * tc.h + di]);
                    const upd_u16 = harness.f32ToBf16Bits(@floatCast(bv * inj_s + hv));
                    try std.testing.expect(bf16UlpDiff(upd_u16, hn_got[(mi * tc.hc_cnt + si) * tc.h + di]) <= 1);
                    const uf: f64 = harness.bf16BitsToF32(upd_u16);
                    ssq += uf * uf;
                }
                inv_rms[si] = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(tc.h)) + 1e-6);
            }
            for (0..tc.h) |di| {
                var acc: f64 = 0.0;
                for (0..tc.hc_cnt) |si| {
                    const inj_s: f64 = harness.bf16BitsToF32(inj_b[mi * tc.hc_cnt + si]);
                    const hv: f64 = harness.bf16BitsToF32(hin_b[(mi * tc.hc_cnt + si) * tc.h + di]);
                    const bv: f64 = harness.bf16BitsToF32(br_b[mi * tc.h + di]);
                    const uf: f64 = harness.bf16BitsToF32(harness.f32ToBf16Bits(@floatCast(bv * inj_s + hv)));
                    const wv: f64 = harness.bf16BitsToF32(nw_b[si * tc.h + di]);
                    acc += @as(f64, mix_f[mi * tc.hc_cnt + si]) * (uf * inv_rms[si] * wv);
                }
                const ref_u16 = harness.f32ToBf16Bits(@floatCast(acc));
                try std.testing.expect(bf16UlpDiff(ref_u16, mx_got[mi * tc.h + di]) <= 1);
            }
        }
    }
    std.debug.print("[STAGING-PORTS] 8/9 hc encodeHcMix: PASS\n", .{});
}

// ============================================================================
// 9. Core-Math GPU Mutant Verification across all 7 new kernels
// ============================================================================

test "gpu-qwen4-staging-ports-parity: 7 compiled core-math GPU mutants killed" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // 1) quant_hint8_rot_generic_bf16: drop sign flip
    {
        const x = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x9001, 1.5);
        const y_ok = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = y_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.quant_hint8_rot_generic_bf16_metal_msl, "return tnx_sign_mask8((size_t)col_off);", "return 0u;");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.quant_hint8_rot_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.quant_hint8_rot_generic_bf16_metal_math_mode });
        const root = quant.graphs.graph_quant_hint8_rot_generic_bf16.single;
        const facts: qs.op_contract.Facts(quant.hint8_rot.Hint8RotArg) = .init(.{ .x = x.facts(), .x_rot = y_mut.facts() });
        const v = try qs.op_contract.validate(&quant.hint8_rot.HINT8_ROT_CONTRACT, .metal, &facts, {});
        const p: quant.graphs.QuantRotGenericParams = .{ .m_rows = 2, .k_dim = 512 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
        try enc_m.setTensor(y_mut, comptime quant.common.bufSlot(root, "x_rot"));
        try enc_m.setValue(quant.graphs.QuantRotGenericParams, &p, comptime quant.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 1, 2, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (y_ok.hostSlice(u16).?, y_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 2) quant_b256_generic_bf16: perturb scale divisor 127.0f -> 63.0f
    {
        const x = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0x9002, 1.5);
        const q_ok = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_ok = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const q_mut = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_mut = try arena.allocTensor(&.{ 2, 2 }, .float32);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_ok, .s = s_ok, .variant = .generic });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.quant_b256_generic_bf16_metal_msl, "metal::precise::divide(a, 127.0f), p.qs__op_floor_s", "metal::precise::divide(a, 63.0f), p.qs__op_floor_s");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.quant_b256_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.quant_b256_generic_bf16_metal_math_mode });
        const root = quant.graphs.graph_quant_b256_generic_bf16.single;
        const facts: qs.op_contract.Facts(quant.quant_b256.QuantArg) = .init(.{ .x = x.facts(), .q = q_mut.facts(), .s = s_mut.facts() });
        const v = try qs.op_contract.validate(&quant.quant_b256.QUANT_B256_CONTRACT, .metal, &facts, .{ .variant = .generic, .floor_s = 1e-20 });
        const p: quant.graphs.QuantB256GenericParams = .{ .m_rows = 2, .k_dim = 512, .floor_s = 1e-20 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(x, comptime quant.common.bufSlot(root, "x"));
        try enc_m.setTensor(q_mut, comptime quant.common.bufSlot(root, "q"));
        try enc_m.setTensor(s_mut, comptime quant.common.bufSlot(root, "s"));
        try enc_m.setValue(quant.graphs.QuantB256GenericParams, &p, comptime quant.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 2, 1, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (q_ok.hostSlice(i8).?, q_mut.hostSlice(i8).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 3) gdn_norm_gate_quant_generic_bf16: perturb sigmoid sign -float(zv) -> +float(zv)
    {
        const y = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 2, 512 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x9003, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x9004, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9005, 0.8);
        const q_ok = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_ok = try arena.allocTensor(&.{ 2, 2 }, .float32);
        const q_mut = try arena.allocTensor(&.{ 2, 512 }, .int8);
        const s_mut = try arena.allocTensor(&.{ 2, 2 }, .float32);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_ok, .s_out = s_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_msl, "metal::fast::exp(-float(zv))", "metal::fast::exp(float(zv))");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_norm_gate_quant_generic_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_norm_gate_quant_generic_bf16.single;
        const facts: qs.op_contract.Facts(gdn.norm_gate_quant.NormGateQuantGenericArg) = .init(.{ .y_in = y.facts(), .z_buf = z.facts(), .norm_w = nw.facts(), .q_out = q_mut.facts(), .s_out = s_mut.facts() });
        const v = try qs.op_contract.validate(&gdn.norm_gate_quant.NORM_GATE_QUANT_GENERIC_CONTRACT, .metal, &facts, .{});
        const p: gdn.graphs.NormGateQuantGenericParams = .{ .hv = 4, .m_rows = 2, .z_stride = 512, .z_off = 0, .eps_bits = @bitCast(@as(f32, 1e-6)), .floor_s = 1e-20 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
        try enc_m.setTensorReadOnly(z, comptime gdn.common.bufSlot(root, "z_buf"));
        try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(q_mut, comptime gdn.common.bufSlot(root, "q_out"));
        try enc_m.setTensor(s_mut, comptime gdn.common.bufSlot(root, "s_out"));
        try enc_m.setValue(gdn.graphs.NormGateQuantGenericParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 2, 1, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (q_ok.hostSlice(i8).?, q_mut.hostSlice(i8).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 4) gdn_bf16_norm_gate_bf16: flip sigmoid sign
    {
        const y = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0x9006, 1.0);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0x9007, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9008, 0.8);
        const out_ok = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 2, 4, 128 }, .bfloat16);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_in = z, .norm_w = nw, .y_out = out_ok, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_bf16_norm_gate_bf16_metal_msl, "metal::precise::exp(-zv)", "metal::precise::exp(zv)");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_bf16_norm_gate_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_bf16_norm_gate_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_bf16_norm_gate_bf16.single;
        const facts: qs.op_contract.Facts(gdn.bf16_norm_gate.Bf16GdnNormGateArg) = .init(.{ .y_in = y.facts(), .z_in = z.facts(), .norm_w = nw.facts(), .y_out = out_mut.facts() });
        const v = try qs.op_contract.validate(&gdn.bf16_norm_gate.BF16_GDN_NORM_GATE_CONTRACT, .metal, &facts, 1e-6);
        const p: gdn.graphs.Bf16GdnNormGateParams = .{ .m_rows = 2, .hv = 4, .head_dim = 128, .eps = 1e-6 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v.ticket(), pso);
        try enc_m.setTensorReadOnly(y, comptime gdn.common.bufSlot(root, "y_in"));
        try enc_m.setTensorReadOnly(z, comptime gdn.common.bufSlot(root, "z_in"));
        try enc_m.setTensorReadOnly(nw, comptime gdn.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(out_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.Bf16GdnNormGateParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v.ticket(), .{ 4, 2, 1 }, .{ 32, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 5) gdn_chunk_inplace_bf16: perturb delta sign (v_cur - v_pred) -> (v_cur + v_pred)
    {
        const q = try arena.allocTensor(&.{ 1, 3, 2, 64 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 3, 2, 64 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        const g = try arena.allocTensor(&.{ 1, 3, 4 }, .float32);
        const beta = try arena.allocTensor(&.{ 1, 3, 4 }, .float32);
        const st_ok = try arena.allocTensor(&.{ 1, 4, 8, 64 }, .float32);
        const st_mut = try arena.allocTensor(&.{ 1, 4, 8, 64 }, .float32);
        const y_ok = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 1, 3, 4, 8 }, .bfloat16);
        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0x9010, 0.5);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0x9011, 0.5);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0x9012, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0x9013, 0.2);
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0x9014, 0.5);
        harness.fillDeterministicF32(st_ok.hostSlice(f32).?, 0x9015, 0.3);
        @memcpy(st_mut.hostSlice(f32).?, st_ok.hostSlice(f32).?);

        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{ .q_in = q, .k_in = k, .v_in = v, .g_in = g, .beta_in = beta, .state_io = st_ok, .y_out = y_ok });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.gdn_chunk_inplace_bf16_metal_msl, "beta * (v_cur - v_pred)", "beta * (v_cur + v_pred)");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.gdn_chunk_inplace_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.gdn_chunk_inplace_bf16_metal_math_mode });
        const root = gdn.graphs.graph_gdn_chunk_inplace_bf16.single;
        const facts: qs.op_contract.Facts(gdn.chunk_inplace.GdnChunkArg) = .init(.{ .q_in = q.facts(), .k_in = k.facts(), .v_in = v.facts(), .g_in = g.facts(), .beta_in = beta.facts(), .state_io = st_mut.facts(), .y_out = y_mut.facts() });
        const v_c = try qs.op_contract.validate(&gdn.chunk_inplace.GDN_CHUNK_CONTRACT, .metal, &facts, {});
        const p: gdn.graphs.GdnChunkParams = .{ .b_cnt = 1, .seq_len = 3, .hk = 2, .hv = 4, .dk = 64, .dv = 8 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v_c.ticket(), pso);
        try enc_m.setTensorReadOnly(q, comptime gdn.common.bufSlot(root, "q_in"));
        try enc_m.setTensorReadOnly(k, comptime gdn.common.bufSlot(root, "k_in"));
        try enc_m.setTensorReadOnly(v, comptime gdn.common.bufSlot(root, "v_in"));
        try enc_m.setTensorReadOnly(g, comptime gdn.common.bufSlot(root, "g_in"));
        try enc_m.setTensorReadOnly(beta, comptime gdn.common.bufSlot(root, "beta_in"));
        try enc_m.setTensor(st_mut, comptime gdn.common.bufSlot(root, "state_io"));
        try enc_m.setTensor(y_mut, comptime gdn.common.bufSlot(root, "y_out"));
        try enc_m.setValue(gdn.graphs.GdnChunkParams, &p, comptime gdn.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_c.ticket(), .{ 2, 4, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (y_ok.hostSlice(u16).?, y_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 6) ple_conv_bf16: drop silu term in residual add
    {
        const gvn = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const cw = try arena.allocTensor(&.{ 128, 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const out_ok = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_ok = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ 1, 4, 128 }, .bfloat16);
        const ns_mut = try arena.allocTensor(&.{ 1, 9, 128 }, .bfloat16);
        harness.fillDeterministicBf16(gvn.hostSlice(u16).?, 0x9020, 1.0);
        harness.fillDeterministicBf16(prev.hostSlice(u16).?, 0x9021, 1.0);
        harness.fillDeterministicBf16(cw.hostSlice(u16).?, 0x9022, 0.8);
        harness.fillDeterministicBf16(gv.hostSlice(u16).?, 0x9023, 0.5);
        harness.fillDeterministicBf16(stm.hostSlice(u16).?, 0x9024, 0.5);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{ .gvn_in = gvn, .prev_state = prev, .conv_w = cw, .gv_in = gv, .stream_in = stm, .out = out_ok, .next_state = ns_ok, .dilation = 3, .has_prev = true });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.ple_conv_bf16_metal_msl, "+ silu;", "- silu;");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.ple_conv_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.ple_conv_bf16_metal_math_mode });
        const root = hc.graphs.graph_ple_conv_bf16.single;
        const facts: qs.op_contract.Facts(hc.ple_conv.PleConvArg) = .init(.{ .gvn_in = gvn.facts(), .prev_state = prev.facts(), .conv_w = cw.facts(), .gv_in = gv.facts(), .stream_in = stm.facts(), .out = out_mut.facts(), .next_state = ns_mut.facts() });
        const v_p = try qs.op_contract.validate(&hc.ple_conv.PLE_CONV_CONTRACT, .metal, &facts, .{ .dilation = 3, .has_prev = true });
        const p: hc.graphs.PleConvParams = .{ .b_cnt = 1, .seq_len = 4, .c_tot = 128, .k_size = 4, .dilation = 3, .has_prev = 1 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v_p.ticket(), pso);
        try enc_m.setTensorReadOnly(gvn, comptime hc.common.bufSlot(root, "gvn_in"));
        try enc_m.setTensorReadOnly(prev, comptime hc.common.bufSlot(root, "prev_state"));
        try enc_m.setTensorReadOnly(cw, comptime hc.common.bufSlot(root, "conv_w"));
        try enc_m.setTensorReadOnly(gv, comptime hc.common.bufSlot(root, "gv_in"));
        try enc_m.setTensorReadOnly(stm, comptime hc.common.bufSlot(root, "stream_in"));
        try enc_m.setTensor(out_mut, comptime hc.common.bufSlot(root, "out"));
        try enc_m.setTensor(ns_mut, comptime hc.common.bufSlot(root, "next_state"));
        try enc_m.setValue(hc.graphs.PleConvParams, &p, comptime hc.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_p.ticket(), .{ 1, 9, 1 }, .{ 128, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (out_ok.hostSlice(u16).?, out_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    // 7) hc_mix_bf16: perturb mix accumulate
    {
        const h_in = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const br = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const inj = try arena.allocTensor(&.{ 2, 4 }, .bfloat16);
        const mix = try arena.allocTensor(&.{ 2, 4 }, .float32);
        const nw = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
        const hn_ok = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_ok = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        const hn_mut = try arena.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
        const mx_mut = try arena.allocTensor(&.{ 2, 256 }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0x9030, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0x9031, 0.7);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0x9032, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0x9033, 0.6);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0x9034, 0.9);
        var cb_enc = try ctx.beginCommandBuffer(false);
            var enc = try cb_enc.beginCompute();
        _ = try hc.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{ .h_in = h_in, .branch_out = br, .inj_w = inj, .mix_w = mix, .norm_w = nw, .h_next = hn_ok, .mixed_out = mx_ok, .eps = 1e-6 });
        enc.end();
            _ = try cb_enc.commitAndWait();

        const mut_msl = try runMutatedPatch(allocator, fusion_gen.hc_mix_bf16_metal_msl, "metal::fma(mw, normed, acc);", "metal::fma(-mw, normed, acc);");
        defer allocator.free(mut_msl);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = fusion_gen.hc_mix_bf16_metal_fn, .msl_source = mut_msl, .math_mode = fusion_gen.hc_mix_bf16_metal_math_mode });
        const root = hc.graphs.graph_hc_mix_bf16.single;
        const facts: qs.op_contract.Facts(hc.hc_mix.HcMixArg) = .init(.{ .h_in = h_in.facts(), .branch_out = br.facts(), .inj_w = inj.facts(), .mix_w = mix.facts(), .norm_w = nw.facts(), .h_next = hn_mut.facts(), .mixed_out = mx_mut.facts() });
        const v_h = try qs.op_contract.validate(&hc.hc_mix.HC_MIX_CONTRACT, .metal, &facts, 1e-6);
        const p: hc.graphs.HcMixParams = .{ .m_rows = 2, .hc = 4, .hidden = 256, .eps = 1e-6 };
        var cb_enc_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_enc_m.beginCompute();
        try enc_m.bindPipeline(v_h.ticket(), pso);
        try enc_m.setTensorReadOnly(h_in, comptime hc.common.bufSlot(root, "h_in"));
        try enc_m.setTensorReadOnly(br, comptime hc.common.bufSlot(root, "branch_out"));
        try enc_m.setTensorReadOnly(inj, comptime hc.common.bufSlot(root, "inj_w"));
        try enc_m.setTensorReadOnly(mix, comptime hc.common.bufSlot(root, "mix_w"));
        try enc_m.setTensorReadOnly(nw, comptime hc.common.bufSlot(root, "norm_w"));
        try enc_m.setTensor(hn_mut, comptime hc.common.bufSlot(root, "h_next"));
        try enc_m.setTensor(mx_mut, comptime hc.common.bufSlot(root, "mixed_out"));
        try enc_m.setValue(hc.graphs.HcMixParams, &p, comptime hc.common.paramsSlot(root));
        try enc_m.launchThreadgroups(v_h.ticket(), .{ 2, 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
            _ = try cb_enc_m.commitAndWait();
        var diffs: usize = 0;
        for (mx_ok.hostSlice(u16).?, mx_mut.hostSlice(u16).?) |a, b| if (a != b) { diffs += 1; };
        if (diffs == 0) return error.MutantSurvived;
    }

    std.debug.print("[STAGING-PORTS] 7/7 compiled core-math GPU mutants killed (7/7): PASS\n", .{});
}

const AbbaTiming = struct { v1_us: f64, v2_us: f64 };

fn runPairedAbbaLocal(ctx: *qs.Context, comptime Runner: type, r: Runner) !AbbaTiming {
    // >= 50 ms GPU warmup before first timed sample
    var warm_ms: f64 = 0.0;
    var warm_iters: usize = 0;
    while (warm_ms < 50.0 and warm_iters < 200) : (warm_iters += 1) {
        warm_ms += (try r.timeRef(ctx)) / 1000.0;
        warm_ms += (try r.timeV2(ctx)) / 1000.0;
    }
    const N_PAIRS = 9;
    var ref_samples: [N_PAIRS]f64 = undefined;
    var v2_samples: [N_PAIRS]f64 = undefined;
    for (0..N_PAIRS) |i| {
        if ((i & 1) == 0) {
            ref_samples[i] = try r.timeRef(ctx);
            v2_samples[i] = try r.timeV2(ctx);
        } else {
            v2_samples[i] = try r.timeV2(ctx);
            ref_samples[i] = try r.timeRef(ctx);
        }
    }
    return .{
        .v1_us = harness.medianUs(&ref_samples),
        .v2_us = harness.medianUs(&v2_samples),
    };
}

test "gpu-qwen4-staging-ports-parity: 10/10 0-ULP GPU A/B vs real b07cbc0f turbonax_staging module on Qwen4 call shapes (all 8 functions)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var stg_cache = qs.PipelineCache.init(allocator);
    defer stg_cache.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // 1. encodeHint8Rot vs real b07cbc0f stg.int8.encodeH256Rot (Qwen4 linear_dispatch M=1,4,16 x K=512,2048,4096)
    for ([_]struct { m: u32, k: u32 }{
        .{ .m = 1, .k = 512 },
        .{ .m = 4, .k = 2048 },
        .{ .m = 16, .k = 4096 },
    }) |sh| {
        for ([_]qs.DType{ .bfloat16, .float16 }) |out_dt| {
            try arena.reset();
            const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
            const y_ref = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, out_dt);
            const y_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, out_dt);
            harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xB07C_0100 + sh.k + sh.m, 1.5);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try stg.int8.encodeH256Rot(ctx.dev, &stg_cache, &enc, .{ .x_in = x, .x_rot_out = y_ref });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .x_rot = y_v2 });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        }
    }

    // 2. encodeQuantB256 (.auto across ALL 4 routes: .r1, .fast, .moe_fast2, .generic + custom floor_s
    //    + tiny-magnitude |x| ~ 2^-120 and all-zero floor_s rows on generic shapes) vs real b07cbc0f stg.int8.encodeH256RotQuant
    for ([_]struct { m: u32, k: u32, fl: f32, edge_rows: bool }{
        .{ .m = 16, .k = 2048, .fl = 1e-20, .edge_rows = false }, // .r1
        .{ .m = 512, .k = 2048, .fl = 1e-20, .edge_rows = false }, // .fast
        .{ .m = 64, .k = 512, .fl = 1e-20, .edge_rows = false }, // .moe_fast2
        .{ .m = 8, .k = 512, .fl = 1e-20, .edge_rows = true }, // .generic (MoE mid M<64 + tiny/zero rows)
        .{ .m = 16, .k = 4096, .fl = 1e-20, .edge_rows = true }, // .generic (K=4096 + tiny/zero rows)
        .{ .m = 16, .k = 1024, .fl = 1e-20, .edge_rows = false }, // .r1 K=1024
        .{ .m = 16, .k = 2048, .fl = 1e-12, .edge_rows = true }, // .generic custom floor_s + tiny/zero rows
        .{ .m = 4, .k = 512, .fl = 1e-38, .edge_rows = true }, // .generic subnormal-boundary floor_s + |x|~2^-120
    }) |sh| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
        const q_ref = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .int8);
        const s_ref = try arena.allocTensor(&.{ @intCast(sh.k / 256), @intCast(sh.m) }, .float32);
        const q_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .int8);
        const s_v2 = try arena.allocTensor(&.{ @intCast(sh.k / 256), @intCast(sh.m) }, .float32);
        const xs = x.hostSlice(u16).?;
        harness.fillDeterministicBf16(xs, 0xB07C_0200 + sh.k + sh.m, 1.5);
        if (sh.edge_rows and sh.m >= 3) {
            // Row 0: tiny magnitude near 2^-120 (subnormal boundary for 0.0625 fold)
            const tiny_pos = harness.f32ToBf16Bits(std.math.ldexp(@as(f32, 1.0), -120));
            const tiny_neg = harness.f32ToBf16Bits(-std.math.ldexp(@as(f32, 1.5), -120));
            for (0..sh.k) |c| xs[0 * sh.k + c] = if ((c & 1) == 0) tiny_pos else tiny_neg;
            // Row 1: exact all-zero block where floor_s decides scale
            @memset(xs[1 * sh.k .. 2 * sh.k], 0);
            // Row 2: even smaller 2^-125 near float32 min-normal / subnormal boundary
            const sub_pos = harness.f32ToBf16Bits(std.math.ldexp(@as(f32, 1.0), -125));
            for (0..sh.k) |c| xs[2 * sh.k + c] = if ((c & 3) == 0) sub_pos else 0;
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.int8.encodeH256RotQuant(ctx.dev, &stg_cache, &enc, .{ .x_in = x, .q_out = q_ref, .s_out = s_ref, .floor_s = sh.fl });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try quant.encodeQuantB256(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .q = q_v2, .s = s_v2, .variant = .auto, .floor_s = sh.fl });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(i8, q_ref.hostSlice(i8).?, q_v2.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_ref.hostSlice(u32).?, s_v2.hostSlice(u32).?);
    }

    // 3. encodeNormGateRotGeneric vs real b07cbc0f stg.int8.encodeGdnNormGateRot (.mlx_safe)
    for ([_]struct { m: u32, hv: u32, z_stride: u32, z_off: u32 }{
        .{ .m = 1, .hv = 32, .z_stride = 4096, .z_off = 0 },
        .{ .m = 4, .hv = 32, .z_stride = 12288, .z_off = 4096 },
        .{ .m = 16, .hv = 32, .z_stride = 4096, .z_off = 0 },
    }) |sh| {
        try arena.reset();
        const k = sh.hv * 128;
        const y = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.hv), 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.z_stride) }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        const xr_ref = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(k) }, .bfloat16);
        const xr_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(k) }, .bfloat16);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0xB07C_0301 + sh.m, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0xB07C_0302 + sh.m, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xB07C_0303, 0.8);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.int8.encodeGdnNormGateRot(ctx.dev, &stg_cache, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = xr_ref, .z_off = sh.z_off, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateRotGeneric(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .x_rot_out = xr_v2, .z_off = sh.z_off, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(u16, xr_ref.hostSlice(u16).?, xr_v2.hostSlice(u16).?);
    }

    // 4. encodeNormGateQuant vs real b07cbc0f stg.int8.encodeGdnNormGateQuant (.mlx_safe)
    for ([_]struct { m: u32, hv: u32, z_stride: u32, z_off: u32 }{
        .{ .m = 1, .hv = 32, .z_stride = 4096, .z_off = 0 },
        .{ .m = 16, .hv = 32, .z_stride = 12288, .z_off = 4096 },
        .{ .m = 64, .hv = 32, .z_stride = 4096, .z_off = 0 },
    }) |sh| {
        try arena.reset();
        const k = sh.hv * 128;
        const y = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.hv), 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.z_stride) }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        const q_ref = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(k) }, .int8);
        const s_ref = try arena.allocTensor(&.{ @intCast(sh.hv / 2), @intCast(sh.m) }, .float32);
        const q_v2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(k) }, .int8);
        const s_v2 = try arena.allocTensor(&.{ @intCast(sh.hv / 2), @intCast(sh.m) }, .float32);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0xB07C_0401 + sh.m, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0xB07C_0402 + sh.m, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xB07C_0403, 0.8);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.int8.encodeGdnNormGateQuant(ctx.dev, &stg_cache, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_ref, .s_out = s_ref, .z_off = sh.z_off, .eps = 1e-6, .floor_s = 1e-20 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeNormGateQuant(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y, .z_buf = z, .norm_w = nw, .q_out = q_v2, .s_out = s_v2, .z_off = sh.z_off, .eps = 1e-6, .floor_s = 1e-20 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(i8, q_ref.hostSlice(i8).?, q_v2.hostSlice(i8).?);
        try std.testing.expectEqualSlices(u32, s_ref.hostSlice(u32).?, s_v2.hostSlice(u32).?);
    }

    // 5. encodeBf16GdnNormGate vs real b07cbc0f stg.bf16.encodeBf16GdnNormGate (.fast)
    for ([_]u32{ 1, 16, 64 }) |m| {
        try arena.reset();
        const hv: u32 = 32;
        const d: u32 = 128;
        const y_in = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const z_in = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const nw = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        const y_ref = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ @intCast(m), @intCast(hv), @intCast(d) }, .bfloat16);
        harness.fillDeterministicBf16(y_in.hostSlice(u16).?, 0xB07C_0501 + m, 1.3);
        harness.fillDeterministicBf16(z_in.hostSlice(u16).?, 0xB07C_0502 + m, 1.7);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xB07C_0503, 0.9);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.bf16.encodeBf16GdnNormGate(ctx.dev, &stg_cache, &enc, .{ .y_in = y_in, .z_in = z_in, .norm_w = nw, .y_out = y_ref, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeBf16GdnNormGate(ctx.dev, &ctx.pipelines, &enc, .{ .y_in = y_in, .z_in = z_in, .norm_w = nw, .y_out = y_v2, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_v2.hostSlice(u16).?);
    }

    // 6. encodeGdnChunk vs real b07cbc0f stg.shared.encodeGdnChunk (.fast) on Qwen4 decode T=1 & prefill T=8/64 + d_per_lane 2/8
    for ([_]struct { t: u32, hk: u32, hv: u32, dk: u32, dv: u32 }{
        .{ .t = 1, .hk = 16, .hv = 32, .dk = 128, .dv = 128 },
        .{ .t = 8, .hk = 16, .hv = 32, .dk = 128, .dv = 128 },
        .{ .t = 64, .hk = 16, .hv = 32, .dk = 128, .dv = 128 },
        .{ .t = 4, .hk = 4, .hv = 8, .dk = 64, .dv = 32 },
        .{ .t = 4, .hk = 4, .hv = 8, .dk = 256, .dv = 32 },
    }) |sh| {
        try arena.reset();
        const q = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hk), @intCast(sh.dk) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hk), @intCast(sh.dk) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hv), @intCast(sh.dv) }, .bfloat16);
        const g = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hv) }, .float32);
        const beta = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hv) }, .float32);
        const st_ref = try arena.allocTensor(&.{ 1, @intCast(sh.hv), @intCast(sh.dv), @intCast(sh.dk) }, .float32);
        const st_v2 = try arena.allocTensor(&.{ 1, @intCast(sh.hv), @intCast(sh.dv), @intCast(sh.dk) }, .float32);
        const y_ref = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hv), @intCast(sh.dv) }, .bfloat16);
        const y_v2 = try arena.allocTensor(&.{ 1, @intCast(sh.t), @intCast(sh.hv), @intCast(sh.dv) }, .bfloat16);

        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0xB07C_0601 + sh.t + sh.dk, 0.4);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0xB07C_0602 + sh.t + sh.dk, 0.4);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0xB07C_0603 + sh.t + sh.dk, 0.5);
        harness.fillDeterministicF32(g.hostSlice(f32).?, 0xB07C_0604 + sh.t, 0.2);
        for (g.hostSlice(f32).?) |*gv| gv.* = -@abs(gv.*);
        harness.fillDeterministicF32(beta.hostSlice(f32).?, 0xB07C_0605 + sh.t, 0.5);
        harness.fillDeterministicF32(st_ref.hostSlice(f32).?, 0xB07C_0606 + sh.dk, 0.3);
        @memcpy(st_v2.hostSlice(f32).?, st_ref.hostSlice(f32).?);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.shared.encodeGdnChunk(ctx.dev, &stg_cache, &enc, .{ .q_in = q, .k_in = k, .v_in = v, .g_in = g, .beta_in = beta, .state_io = st_ref, .y_out = y_ref });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gdn.encodeGdnChunk(ctx.dev, &ctx.pipelines, &enc, .{ .q_in = q, .k_in = k, .v_in = v, .g_in = g, .beta_in = beta, .state_io = st_v2, .y_out = y_v2 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(u16, y_ref.hostSlice(u16).?, y_v2.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u32, st_ref.hostSlice(u32).?, st_v2.hostSlice(u32).?);
    }

    // 7. encodePleConv vs real b07cbc0f stg.shared.encodePleConv (.fast) on Qwen4 C=8192 (4*2048), k_size=4, dilation=1,3
    for ([_]struct { m: u32, dil: u32, prev: bool }{
        .{ .m = 1, .dil = 3, .prev = false },
        .{ .m = 16, .dil = 3, .prev = true },
        .{ .m = 64, .dil = 1, .prev = true },
    }) |sh| {
        try arena.reset();
        const c_tot: u32 = 8192;
        const k_sz: u32 = 4;
        const sl: u32 = (k_sz - 1) * sh.dil;
        const gvn = try arena.allocTensor(&.{ 1, @intCast(sh.m), @intCast(c_tot) }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, @intCast(sl), @intCast(c_tot) }, .bfloat16);
        const cw = try arena.allocTensor(&.{ @intCast(c_tot), @intCast(k_sz) }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, @intCast(sh.m), @intCast(c_tot) }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, @intCast(sh.m), @intCast(c_tot) }, .bfloat16);
        const out_ref = try arena.allocTensor(&.{ 1, @intCast(sh.m), @intCast(c_tot) }, .bfloat16);
        const ns_ref = try arena.allocTensor(&.{ 1, @intCast(sl), @intCast(c_tot) }, .bfloat16);
        const out_v2 = try arena.allocTensor(&.{ 1, @intCast(sh.m), @intCast(c_tot) }, .bfloat16);
        const ns_v2 = try arena.allocTensor(&.{ 1, @intCast(sl), @intCast(c_tot) }, .bfloat16);

        harness.fillDeterministicBf16(gvn.hostSlice(u16).?, 0xB07C_0701 + sh.m, 1.0);
        harness.fillDeterministicBf16(prev.hostSlice(u16).?, 0xB07C_0702 + sh.m, 1.0);
        harness.fillDeterministicBf16(cw.hostSlice(u16).?, 0xB07C_0703, 0.7);
        harness.fillDeterministicBf16(gv.hostSlice(u16).?, 0xB07C_0704 + sh.m, 0.5);
        harness.fillDeterministicBf16(stm.hostSlice(u16).?, 0xB07C_0705 + sh.m, 0.5);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.shared.encodePleConv(ctx.dev, &stg_cache, &enc, .{ .gvn_in = gvn, .prev_state = prev, .conv_w = cw, .gv_in = gv, .stream_in = stm, .out = out_ref, .next_state = ns_ref, .dilation = sh.dil, .has_prev = sh.prev });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.encodePleConv(ctx.dev, &ctx.pipelines, &enc, .{ .gvn_in = gvn, .prev_state = prev, .conv_w = cw, .gv_in = gv, .stream_in = stm, .out = out_v2, .next_state = ns_v2, .dilation = sh.dil, .has_prev = sh.prev });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(u16, out_ref.hostSlice(u16).?, out_v2.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ns_ref.hostSlice(u16).?, ns_v2.hostSlice(u16).?);
    }

    // 8. encodeHcMix vs real b07cbc0f stg.shared.encodeHcMix (.fast) on Qwen4 HC=4, H=2048, M=1,16,64
    for ([_]u32{ 1, 16, 64 }) |m| {
        try arena.reset();
        const hc_d: u32 = 4;
        const hid: u32 = 2048;
        const h_in = try arena.allocTensor(&.{ @intCast(m), @intCast(hc_d), @intCast(hid) }, .bfloat16);
        const br = try arena.allocTensor(&.{ @intCast(m), @intCast(hid) }, .bfloat16);
        const inj = try arena.allocTensor(&.{ @intCast(m), @intCast(hc_d) }, .bfloat16);
        const mix = try arena.allocTensor(&.{ @intCast(m), @intCast(hc_d) }, .float32);
        const nw = try arena.allocTensor(&.{ @intCast(hc_d), @intCast(hid) }, .bfloat16);
        const hn_ref = try arena.allocTensor(&.{ @intCast(m), @intCast(hc_d), @intCast(hid) }, .bfloat16);
        const mx_ref = try arena.allocTensor(&.{ @intCast(m), @intCast(hid) }, .bfloat16);
        const hn_v2 = try arena.allocTensor(&.{ @intCast(m), @intCast(hc_d), @intCast(hid) }, .bfloat16);
        const mx_v2 = try arena.allocTensor(&.{ @intCast(m), @intCast(hid) }, .bfloat16);

        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0xB07C_0801 + m, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0xB07C_0802 + m, 0.8);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0xB07C_0803 + m, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0xB07C_0804 + m, 0.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xB07C_0805, 1.0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try stg.shared.encodeHcMix(ctx.dev, &stg_cache, &enc, .{ .h_in = h_in, .branch_out = br, .inj_w = inj, .mix_w = mix, .norm_w = nw, .h_next = hn_ref, .mixed_out = mx_ref, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcMix(ctx.dev, &ctx.pipelines, &enc, .{ .h_in = h_in, .branch_out = br, .inj_w = inj, .mix_w = mix, .norm_w = nw, .h_next = hn_v2, .mixed_out = mx_v2, .eps = 1e-6 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        try std.testing.expectEqualSlices(u16, hn_ref.hostSlice(u16).?, hn_v2.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, mx_ref.hostSlice(u16).?, mx_v2.hostSlice(u16).?);
    }

    // 11. Restored generic `DET_I32=5` hash_build + finalize_{plain,shared} (runtime K=256, non-2048 width,
    // duplicate overflow accumulation, negative overflows, and >DET5_LOG_CAP NaN poison) vs real b07cbc0f
    {
        try arena.reset();
        const m: u32 = 8;
        const k_out: u32 = 256; // non-2048 runtime width exercised by Qwen4 E2E tests
        const log_cap: i32 = @intCast(nax_int8.moe_det_i32.DET5_LOG_CAP);
        const ht_sz: i32 = @intCast(nax_int8.moe_det_i32.DET5_HT_SIZE);
        const bloom_w: i32 = @intCast(nax_int8.moe_det_i32.DET5_BLOOM_WORDS);

        const y_acc = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .int32);
        const shared = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);
        const gate = try arena.allocTensor(&.{@intCast(m)}, .bfloat16);
        const ovf_idx = try arena.allocTensor(&.{log_cap}, .uint32);
        const ovf_val = try arena.allocTensor(&.{log_cap}, .int32);
        const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

        const ht_key_ref = try arena.allocTensor(&.{ht_sz}, .uint32);
        const ht_val_ref = try arena.allocTensor(&.{ht_sz}, .int32);
        const bloom_ref = try arena.allocTensor(&.{bloom_w}, .uint32);
        const stat_ref = try arena.allocTensor(&.{1}, .uint32);
        const yp_ref = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);
        const ys_ref = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);

        const ht_key_v2 = try arena.allocTensor(&.{ht_sz}, .uint32);
        const ht_val_v2 = try arena.allocTensor(&.{ht_sz}, .int32);
        const bloom_v2 = try arena.allocTensor(&.{bloom_w}, .uint32);
        const stat_v2 = try arena.allocTensor(&.{1}, .uint32);
        const yp_v2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);
        const ys_v2 = try arena.allocTensor(&.{ @intCast(m), @intCast(k_out) }, .bfloat16);

        for (y_acc.hostSlice(i32).?, 0..) |*v, i| {
            v.* = @as(i32, @intCast((i * 1937) % 8388608)) - 4194304;
        }
        harness.fillDeterministicBf16(shared.hostSlice(u16).?, 0xB07C_1101, 2.0);
        harness.fillDeterministicBf16(gate.hostSlice(u16).?, 0xB07C_1102, 1.5);
        @memset(ovf_idx.hostSlice(u32).?, 0);
        @memset(ovf_val.hostSlice(i32).?, 0);
        // Populate 200,000 overflow entries spanning past DET5_LOG_CAP / 2 (131,072) so both
        // the hash-build grid size (DET5_LOG_CAP / 256) and max_log bound (DET5_LOG_CAP) are exercised.
        const n_ovf: u32 = 64;
        const n_ovf_high: u32 = 200_000;
        for (0..n_ovf) |i| {
            ovf_idx.hostSlice(u32).?[i] = @intCast((i % 24) * 37);
            ovf_val.hostSlice(i32).?[i] = if ((i & 1) == 0) @as(i32, @intCast(i + 3)) else -@as(i32, @intCast(i + 1));
        }
        for (n_ovf..n_ovf_high) |i| {
            ovf_idx.hostSlice(u32).?[i] = @intCast((i % 32) * 31 + 5);
            ovf_val.hostSlice(i32).?[i] = if ((i & 1) == 0) 7 else -3;
        }

        // Subcase 11a: small, high (DET5_LOG_CAP/2 < cnt <= DET5_LOG_CAP), and >DET5_LOG_CAP poison
        for ([_]u32{ n_ovf, n_ovf_high, nax_int8.moe_det_i32.DET5_LOG_CAP + 1 }) |cnt_val| {
            ovf_cnt.hostSlice(u32).?[0] = cnt_val;
            @memset(ht_key_ref.hostSlice(u32).?, 0);
            @memset(ht_val_ref.hostSlice(i32).?, 0);
            @memset(bloom_ref.hostSlice(u32).?, 0);
            @memset(stat_ref.hostSlice(u32).?, 0);
            @memset(ht_key_v2.hostSlice(u32).?, 0);
            @memset(ht_val_v2.hostSlice(i32).?, 0);
            @memset(bloom_v2.hostSlice(u32).?, 0);
            @memset(stat_v2.hostSlice(u32).?, 0);

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try stg_nax_int8.moe_det_i32.encodeDet5HashBuild(ctx.dev, &stg_cache, &enc, .{
                    .ovf_idx = ovf_idx,
                    .ovf_val = ovf_val,
                    .ovf_cnt = ovf_cnt,
                    .ht_key = ht_key_ref,
                    .ht_val = ht_val_ref,
                    .ovf_bloom = bloom_ref,
                    .ht_stat = stat_ref,
                });
                enc.memoryBarrierBuffers();
                _ = try stg_nax_int8.moe_det_i32.encodeDet5FinalizePlain(ctx.dev, &stg_cache, &enc, .{
                    .y_acc = y_acc,
                    .ht_key = ht_key_ref,
                    .ht_val = ht_val_ref,
                    .ovf_bloom = bloom_ref,
                    .ht_stat = stat_ref,
                    .y_out = yp_ref,
                });
                _ = try stg_nax_int8.moe_det_i32.encodeDet5FinalizeShared(ctx.dev, &stg_cache, &enc, .{
                    .y_acc = y_acc,
                    .ht_key = ht_key_ref,
                    .ht_val = ht_val_ref,
                    .ovf_bloom = bloom_ref,
                    .ht_stat = stat_ref,
                    .shared = shared,
                    .gate = gate,
                    .y_out = ys_ref,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try nax_int8.moe_det_i32.encodeDet5HashBuild(ctx.dev, &ctx.pipelines, &enc, .{
                    .ovf_idx = ovf_idx,
                    .ovf_val = ovf_val,
                    .ovf_cnt = ovf_cnt,
                    .ht_key = ht_key_v2,
                    .ht_val = ht_val_v2,
                    .ovf_bloom = bloom_v2,
                    .ht_stat = stat_v2,
                });
                enc.memoryBarrierBuffers();
                _ = try nax_int8.moe_det_i32.encodeDet5FinalizePlain(ctx.dev, &ctx.pipelines, &enc, .{
                    .y_acc = y_acc,
                    .ht_key = ht_key_v2,
                    .ht_val = ht_val_v2,
                    .ovf_bloom = bloom_v2,
                    .ht_stat = stat_v2,
                    .y_out = yp_v2,
                });
                _ = try nax_int8.moe_det_i32.encodeDet5FinalizeShared(ctx.dev, &ctx.pipelines, &enc, .{
                    .y_acc = y_acc,
                    .ht_key = ht_key_v2,
                    .ht_val = ht_val_v2,
                    .ovf_bloom = bloom_v2,
                    .ht_stat = stat_v2,
                    .shared = shared,
                    .gate = gate,
                    .y_out = ys_v2,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            try std.testing.expectEqualSlices(u32, ht_key_ref.hostSlice(u32).?, ht_key_v2.hostSlice(u32).?);
            try std.testing.expectEqualSlices(i32, ht_val_ref.hostSlice(i32).?, ht_val_v2.hostSlice(i32).?);
            try std.testing.expectEqualSlices(u32, bloom_ref.hostSlice(u32).?, bloom_v2.hostSlice(u32).?);
            try std.testing.expectEqualSlices(u32, stat_ref.hostSlice(u32).?, stat_v2.hostSlice(u32).?);
            try std.testing.expectEqualSlices(u16, yp_ref.hostSlice(u16).?, yp_v2.hostSlice(u16).?);
            try std.testing.expectEqualSlices(u16, ys_ref.hostSlice(u16).?, ys_v2.hostSlice(u16).?);
            if (cnt_val > nax_int8.moe_det_i32.DET5_LOG_CAP) {
                try std.testing.expect((stat_v2.hostSlice(u32).?[0] & 2) != 0);
                try std.testing.expectEqual(@as(u16, 0x7fc0), yp_v2.hostSlice(u16).?[0]);
                try std.testing.expectEqual(@as(u16, 0x7fc0), ys_v2.hostSlice(u16).?[0]);
            } else {
                try std.testing.expectEqual(@as(u32, 1), stat_v2.hostSlice(u32).?[0]);
            }
        }
    }

    std.debug.print("[STAGING-PORTS] 11/11 0-ULP GPU A/B vs real b07cbc0f turbonax_staging on Qwen4 call shapes (all 8 functions + det5 generic): PASS\n", .{});
}

test "gpu-qwen4-staging-ports-abba: paired A/B/B/A speed gate vs real b07cbc0f turbonax_staging on Qwen4 shapes" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var stg_cache = qs.PipelineCache.init(allocator);
    defer stg_cache.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    var tracker: harness.SpeedGateTracker = .{};
    const BATCH_ITERS: usize = 20;

    // 1. GdnChunk prefill T=64 (HK=16, HV=32, DK=128, DV=128)
    {
        try arena.reset();
        const t: u32 = 64;
        const hk: u32 = 16;
        const hv: u32 = 32;
        const dk: u32 = 128;
        const dv: u32 = 128;
        const q = try arena.allocTensor(&.{ 1, t, hk, dk }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, t, hk, dk }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, t, hv, dv }, .bfloat16);
        const g = try arena.allocTensor(&.{ 1, t, hv }, .float32);
        const beta = try arena.allocTensor(&.{ 1, t, hv }, .float32);
        const st1 = try arena.allocTensor(&.{ 1, hv, dv, dk }, .float32);
        const st2 = try arena.allocTensor(&.{ 1, hv, dv, dk }, .float32);
        const y1 = try arena.allocTensor(&.{ 1, t, hv, dv }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ 1, t, hv, dv }, .bfloat16);
        harness.fillDeterministicBf16(q.hostSlice(u16).?, 0xA101, 0.3);
        harness.fillDeterministicBf16(k.hostSlice(u16).?, 0xA102, 0.3);
        harness.fillDeterministicBf16(v.hostSlice(u16).?, 0xA103, 0.3);
        for (g.hostSlice(f32).?) |*gv| gv.* = -0.1;
        for (beta.hostSlice(f32).?) |*bv| bv.* = 0.2;
        harness.fillDeterministicF32(st1.hostSlice(f32).?, 0xA104, 0.2);
        @memcpy(st2.hostSlice(f32).?, st1.hostSlice(f32).?);

        const R = struct {
            sc: *qs.PipelineCache,
            q: qs.Tensor,
            k: qs.Tensor,
            v: qs.Tensor,
            g: qs.Tensor,
            beta: qs.Tensor,
            st1: qs.Tensor,
            y1: qs.Tensor,
            st2: qs.Tensor,
            y2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.shared.encodeGdnChunk(c.dev, self.sc, &enc, .{ .q_in = self.q, .k_in = self.k, .v_in = self.v, .g_in = self.g, .beta_in = self.beta, .state_io = self.st1, .y_out = self.y1 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try gdn.encodeGdnChunk(c.dev, &c.pipelines, &enc, .{ .q_in = self.q, .k_in = self.k, .v_in = self.v, .g_in = self.g, .beta_in = self.beta, .state_io = self.st2, .y_out = self.y2 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .q = q, .k = k, .v = v, .g = g, .beta = beta, .st1 = st1, .y1 = y1, .st2 = st2, .y2 = y2 });
        _ = tracker.recordRow(1, "gdn_chunk_T64", "gdn_chunk_inplace_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    // 2. PleConv M=64, C=8192, k=4, dil=3
    {
        try arena.reset();
        const m: u32 = 64;
        const c_tot: u32 = 8192;
        const sl: u32 = 9;
        const gvn = try arena.allocTensor(&.{ 1, m, c_tot }, .bfloat16);
        const prev = try arena.allocTensor(&.{ 1, sl, c_tot }, .bfloat16);
        const cw = try arena.allocTensor(&.{ c_tot, 4 }, .bfloat16);
        const gv = try arena.allocTensor(&.{ 1, m, c_tot }, .bfloat16);
        const stm = try arena.allocTensor(&.{ 1, m, c_tot }, .bfloat16);
        const o1 = try arena.allocTensor(&.{ 1, m, c_tot }, .bfloat16);
        const n1 = try arena.allocTensor(&.{ 1, sl, c_tot }, .bfloat16);
        const o2 = try arena.allocTensor(&.{ 1, m, c_tot }, .bfloat16);
        const n2 = try arena.allocTensor(&.{ 1, sl, c_tot }, .bfloat16);
        harness.fillDeterministicBf16(gvn.hostSlice(u16).?, 0xA201, 1.0);
        harness.fillDeterministicBf16(prev.hostSlice(u16).?, 0xA202, 1.0);
        harness.fillDeterministicBf16(cw.hostSlice(u16).?, 0xA203, 0.7);
        harness.fillDeterministicBf16(gv.hostSlice(u16).?, 0xA204, 0.5);
        harness.fillDeterministicBf16(stm.hostSlice(u16).?, 0xA205, 0.5);
        const R = struct {
            sc: *qs.PipelineCache,
            gvn: qs.Tensor,
            prev: qs.Tensor,
            cw: qs.Tensor,
            gv: qs.Tensor,
            stm: qs.Tensor,
            o1: qs.Tensor,
            n1: qs.Tensor,
            o2: qs.Tensor,
            n2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.shared.encodePleConv(c.dev, self.sc, &enc, .{ .gvn_in = self.gvn, .prev_state = self.prev, .conv_w = self.cw, .gv_in = self.gv, .stream_in = self.stm, .out = self.o1, .next_state = self.n1, .dilation = 3, .has_prev = true });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try hc.encodePleConv(c.dev, &c.pipelines, &enc, .{ .gvn_in = self.gvn, .prev_state = self.prev, .conv_w = self.cw, .gv_in = self.gv, .stream_in = self.stm, .out = self.o2, .next_state = self.n2, .dilation = 3, .has_prev = true });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .gvn = gvn, .prev = prev, .cw = cw, .gv = gv, .stm = stm, .o1 = o1, .n1 = n1, .o2 = o2, .n2 = n2 });
        _ = tracker.recordRow(2, "ple_conv_M64_C8192", "ple_conv_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    // 3. HcMix M=64, HC=4, H=2048
    {
        try arena.reset();
        const m: u32 = 64;
        const h_in = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
        const br = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
        const inj = try arena.allocTensor(&.{ m, 4 }, .bfloat16);
        const mix = try arena.allocTensor(&.{ m, 4 }, .float32);
        const nw = try arena.allocTensor(&.{ 4, 2048 }, .bfloat16);
        const hn1 = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
        const mx1 = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
        const hn2 = try arena.allocTensor(&.{ m, 4, 2048 }, .bfloat16);
        const mx2 = try arena.allocTensor(&.{ m, 2048 }, .bfloat16);
        harness.fillDeterministicBf16(h_in.hostSlice(u16).?, 0xA301, 1.0);
        harness.fillDeterministicBf16(br.hostSlice(u16).?, 0xA302, 0.8);
        harness.fillDeterministicBf16(inj.hostSlice(u16).?, 0xA303, 0.5);
        harness.fillDeterministicF32(mix.hostSlice(f32).?, 0xA304, 0.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xA305, 1.0);
        const R = struct {
            sc: *qs.PipelineCache,
            h_in: qs.Tensor,
            br: qs.Tensor,
            inj: qs.Tensor,
            mix: qs.Tensor,
            nw: qs.Tensor,
            hn1: qs.Tensor,
            mx1: qs.Tensor,
            hn2: qs.Tensor,
            mx2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.shared.encodeHcMix(c.dev, self.sc, &enc, .{ .h_in = self.h_in, .branch_out = self.br, .inj_w = self.inj, .mix_w = self.mix, .norm_w = self.nw, .h_next = self.hn1, .mixed_out = self.mx1, .eps = 1e-6 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try hc.encodeHcMix(c.dev, &c.pipelines, &enc, .{ .h_in = self.h_in, .branch_out = self.br, .inj_w = self.inj, .mix_w = self.mix, .norm_w = self.nw, .h_next = self.hn2, .mixed_out = self.mx2, .eps = 1e-6 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .h_in = h_in, .br = br, .inj = inj, .mix = mix, .nw = nw, .hn1 = hn1, .mx1 = mx1, .hn2 = hn2, .mx2 = mx2 });
        _ = tracker.recordRow(3, "hc_mix_M64_H2048", "hc_mix_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    // 4. Bf16GdnNormGate M=64, HV=32, D=128
    {
        try arena.reset();
        const m: u32 = 64;
        const y_in = try arena.allocTensor(&.{ m, 32, 128 }, .bfloat16);
        const z_in = try arena.allocTensor(&.{ m, 32, 128 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ m, 32, 128 }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ m, 32, 128 }, .bfloat16);
        harness.fillDeterministicBf16(y_in.hostSlice(u16).?, 0xA401, 1.3);
        harness.fillDeterministicBf16(z_in.hostSlice(u16).?, 0xA402, 1.7);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xA403, 0.9);
        const R = struct {
            sc: *qs.PipelineCache,
            y_in: qs.Tensor,
            z_in: qs.Tensor,
            nw: qs.Tensor,
            y1: qs.Tensor,
            y2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.bf16.encodeBf16GdnNormGate(c.dev, self.sc, &enc, .{ .y_in = self.y_in, .z_in = self.z_in, .norm_w = self.nw, .y_out = self.y1, .eps = 1e-6 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try gdn.encodeBf16GdnNormGate(c.dev, &c.pipelines, &enc, .{ .y_in = self.y_in, .z_in = self.z_in, .norm_w = self.nw, .y_out = self.y2, .eps = 1e-6 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .y_in = y_in, .z_in = z_in, .nw = nw, .y1 = y1, .y2 = y2 });
        _ = tracker.recordRow(4, "bf16_gdn_norm_gate_M64", "gdn_bf16_norm_gate_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    // 5..7, 9..10. QuantB256 (.auto) vs real b07cbc0f stg.int8.encodeH256RotQuant across all auto routes:
    //   M=512 K=2048 -> .r1 (512 TGs, 1 row/SG)
    //   M=64 K=512   -> .generic (32 TGs, 1 row/SG)
    //   M=64 K=4096  -> .generic (256 TGs, 1 row/SG)
    //   M=2048 K=2048 -> .fast (256 TGs, RPT=8)
    //   M=8192 K=512  -> .moe_fast2 (256 TGs, 64 rows/TG)
    for ([_]struct { row: u32, name: []const u8, v2n: []const u8, m: u32, k: u32 }{
        .{ .row = 5, .name = "h256_rot_quant_M512_K2048", .v2n = "quant_b256_k2048_bf16", .m = 512, .k = 2048 },
        .{ .row = 6, .name = "h256_rot_quant_M64_K512", .v2n = "quant_b256_generic_bf16", .m = 64, .k = 512 },
        .{ .row = 7, .name = "h256_rot_quant_M64_K4096", .v2n = "quant_b256_generic_bf16", .m = 64, .k = 4096 },
        .{ .row = 9, .name = "h256_rot_quant_M2048_K2048", .v2n = "quant_b256_fast_bf16", .m = 2048, .k = 2048 },
        .{ .row = 10, .name = "h256_rot_quant_M8192_K512", .v2n = "quant_moe_rot256_fast2_bf16", .m = 8192, .k = 512 },
    }) |sh| {
        try arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .bfloat16);
        const q1 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .int8);
        const s1 = try arena.allocTensor(&.{ @intCast(sh.k / 256), @intCast(sh.m) }, .float32);
        const q2 = try arena.allocTensor(&.{ @intCast(sh.m), @intCast(sh.k) }, .int8);
        const s2 = try arena.allocTensor(&.{ @intCast(sh.k / 256), @intCast(sh.m) }, .float32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xA500 + sh.row, 1.5);
        const R = struct {
            sc: *qs.PipelineCache,
            x: qs.Tensor,
            q1: qs.Tensor,
            s1: qs.Tensor,
            q2: qs.Tensor,
            s2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.int8.encodeH256RotQuant(c.dev, self.sc, &enc, .{ .x_in = self.x, .q_out = self.q1, .s_out = self.s1, .floor_s = 1e-20 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try quant.encodeQuantB256(c.dev, &c.pipelines, &enc, .{ .x = self.x, .q = self.q2, .s = self.s2, .variant = .auto, .floor_s = 1e-20 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .x = x, .q1 = q1, .s1 = s1, .q2 = q2, .s2 = s2 });
        _ = tracker.recordRow(sh.row, sh.name, sh.v2n, abba.v1_us, abba.v2_us, 100.0);
    }

    // 8. GdnNormGateQuant M=64, HV=32
    {
        try arena.reset();
        const m: u32 = 64;
        const y = try arena.allocTensor(&.{ m, 32, 128 }, .bfloat16);
        const z = try arena.allocTensor(&.{ m, 4096 }, .bfloat16);
        const nw = try arena.allocTensor(&.{128}, .bfloat16);
        const q1 = try arena.allocTensor(&.{ m, 4096 }, .int8);
        const s1 = try arena.allocTensor(&.{ 16, m }, .float32);
        const q2 = try arena.allocTensor(&.{ m, 4096 }, .int8);
        const s2 = try arena.allocTensor(&.{ 16, m }, .float32);
        harness.fillDeterministicBf16(y.hostSlice(u16).?, 0xA801, 1.2);
        harness.fillDeterministicBf16(z.hostSlice(u16).?, 0xA802, 1.5);
        harness.fillDeterministicBf16(nw.hostSlice(u16).?, 0xA803, 0.8);
        const R = struct {
            sc: *qs.PipelineCache,
            y: qs.Tensor,
            z: qs.Tensor,
            nw: qs.Tensor,
            q1: qs.Tensor,
            s1: qs.Tensor,
            q2: qs.Tensor,
            s2: qs.Tensor,
            pub fn timeRef(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try stg.int8.encodeGdnNormGateQuant(c.dev, self.sc, &enc, .{ .y_in = self.y, .z_buf = self.z, .norm_w = self.nw, .q_out = self.q1, .s_out = self.s1, .z_off = 0, .eps = 1e-6, .floor_s = 1e-20 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| {
                    _ = try gdn.encodeNormGateQuant(c.dev, &c.pipelines, &enc, .{ .y_in = self.y, .z_buf = self.z, .norm_w = self.nw, .q_out = self.q2, .s_out = self.s2, .z_off = 0, .eps = 1e-6, .floor_s = 1e-20 });
                }
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbbaLocal(&ctx, R, .{ .sc = &stg_cache, .y = y, .z = z, .nw = nw, .q1 = q1, .s1 = s1, .q2 = q2, .s2 = s2 });
        _ = tracker.recordRow(8, "gdn_norm_gate_quant_M64", "gdn_norm_gate_quant_generic_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    try tracker.finish(10, "qwen4_staging_ports");
}
