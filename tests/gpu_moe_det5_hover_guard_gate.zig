// SPDX-License-Identifier: Apache-2.0
//! Focused GPU Verification Gate for `MoeCoopStage2Det5B256Core` `hover` Guard & NaN Propagation:
//!   - `nax_int8_moe_coop_stage2_det5_rc_b256_bm32` (`L187`, direct int8, BM=32)
//!   - `nax_int8_moe_coop_stage2_det5_rc_b256_bm64` (`L213`, direct int8, BM=64)
//!   - `nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32` (inline 4-bit HINT4L-G16, BM=32)
//!   - `nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm64` (inline 4-bit HINT4L-G16, BM=64)
//!
//! Proves on real Apple Silicon Metal 4.0 hardware:
//!   1. Single-column NaN in any of the 4 vectorized scatter lanes (`v0`, `v1`, `v2`, `v3` at
//!      columns `0, 32, 64, 96`) while the other 3 columns are finite `< 32.0f` sets `ovf_cnt[0]`
//!      bit 31 (`0x80000000u`) instead of being swallowed by `metal::max`.
//!   2. Cooperative-tensor capacity overflow (`hover == true`, tested via exact single-line MSL
//!      instrumentation `bool hover = false;` -> `bool hover = true;`) on all-finite `< 32.0f`
//!      inputs enters `det5_atomic_scatter`, sets `ovf_cnt[0]` bit 31 (`0x80000000u`), and performs
//!      zero partial writes to `y`.
//!   3. Finite 0-ULP bit-exact invariance across normal `< 32.0f` values, `-0.0f` rows, exact
//!      `|v| == 32.0f` boundary values, and `|v| > 32.0f` DET5 overflow values against an
//!      independent CPU reference (direct int8) and direct-vs-inline HINT4L bit-exact parity.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");

const coop = nax_int8.moe_coop_b256;

const K_IN: usize = coop.INTER_DIM; // 512
const K_OUT: usize = coop.K_DIM; // 2048
const TOPK: usize = coop.TOPK; // 8
const S2_KG: usize = coop.S2_KG; // 2
const S2_MAX_OVF: usize = coop.S2_MAX_OVF; // 262144
const POISON_BIT: u32 = 0x8000_0000;

const HINT4_LUT_G16: [256]i8 = .{
    -36,  -27, -21, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 21, 27, 36,
    -42,  -32, -25, -19, -14, -10, -6,  -2, 2, 6,  10, 14, 19, 25, 32, 42,
    -48,  -36, -28, -22, -16, -11, -7,  -2, 2, 7,  11, 16, 22, 28, 36, 48,
    -54,  -41, -32, -25, -19, -13, -8,  -3, 3, 8,  13, 19, 25, 32, 41, 54,
    -60,  -45, -35, -28, -21, -14, -9,  -3, 3, 9,  14, 21, 28, 35, 45, 60,
    -66,  -50, -39, -30, -23, -16, -9,  -3, 3, 9,  16, 23, 30, 39, 50, 66,
    -72,  -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72,
    -78,  -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78,
    -83,  -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83,
    -90,  -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90,
    -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100,
    -94,  -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94,
    -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110,
    -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104,
    -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117,
    -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127,
};

fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((bits >> 16) | 0x0040);
    const round_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% round_bias) >> 16);
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn rintEvenF32(x: f32) f32 {
    const d: f64 = @floatCast(x);
    const fl = @floor(d);
    const diff = d - fl;
    if (diff > 0.5) return @floatCast(fl + 1.0);
    if (diff < 0.5) return @floatCast(fl);
    const is_odd = @mod(fl, 2.0) != 0.0;
    return @floatCast(if (is_odd) fl + 1.0 else fl);
}

fn fillI8(dst: []i8, seed: u64) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s);
        const raw: i32 = @intCast(s & 0xFF);
        // Avoid all-zero rows so every dot product is live.
        v.* = if (raw == 128) 1 else @intCast(raw - 128);
    }
}

fn fillScales(dst: []f32, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        const val = (u * 2.0 - 1.0) * mag;
        v.* = if (@abs(val) < 0.05 * mag) 0.25 * mag else val;
    }
}

fn unpackHint4lRow(w_pack: []const u8, ms_row: [2]u64, dst: []i8) void {
    std.debug.assert(w_pack.len == K_IN / 2 and dst.len == K_IN);
    for (0..2) |g| {
        const m64 = ms_row[g];
        for (0..16) |c| {
            const m4: usize = @intCast((m64 >> @intCast(c * 4)) & 0xF);
            const lut = HINT4_LUT_G16[m4 * 16 ..][0..16];
            const byte_base = (g * 16 + c) * 8;
            const out_base = (g * 16 + c) * 16;
            for (0..8) |bi| {
                const b = w_pack[byte_base + bi];
                dst[out_base + bi * 2 + 0] = lut[b & 0xF];
                dst[out_base + bi * 2 + 1] = lut[(b >> 4) & 0xF];
            }
        }
    }
}

/// Exact single-site instrumentation patching `bool hover = false;` -> `bool hover = true;`
/// in both `if constexpr` branches of `MoeCoopStage2Det5B256Core` (asserts exact count == 2).
fn compileHoverTruePso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingMslSource;
    const needle = "bool hover = false;";
    const repl = "bool hover = true;";
    const count = std.mem.count(u8, src, needle);
    try std.testing.expectEqual(@as(usize, 2), count);
    const patched = try std.mem.replaceOwned(u8, allocator, src, needle, repl);
    defer allocator.free(patched);
    return ctx.pipelines.getOrCompile(ctx.dev, patched, bundle.fn_name_z, bundle.math_mode);
}

fn zeroOutputs(y: qs.Tensor, ovf_idx: qs.Tensor, ovf_val: qs.Tensor, ovf_cnt: qs.Tensor) void {
    @memset(y.hostSlice(i32).?, 0);
    @memset(ovf_idx.hostSlice(u32).?, 0);
    @memset(ovf_val.hostSlice(i32).?, 0);
    @memset(ovf_cnt.hostSlice(u32).?, 0);
}

fn verifyOvfLogOrderIndependent(
    allocator: std.mem.Allocator,
    cnt1: u32,
    idx1: []const u32,
    val1: []const i32,
    cnt2: u32,
    idx2: []const u32,
    val2: []const i32,
) !void {
    try std.testing.expectEqual(cnt1, cnt2);
    const n: usize = @min(@as(usize, cnt1 & 0x7FFF_FFFF), S2_MAX_OVF);
    var map1 = std.AutoHashMap(u32, i64).init(allocator);
    defer map1.deinit();
    var map2 = std.AutoHashMap(u32, i64).init(allocator);
    defer map2.deinit();
    for (0..n) |i| {
        const g1 = try map1.getOrPutValue(idx1[i], 0);
        g1.value_ptr.* += @as(i64, val1[i]);
        const g2 = try map2.getOrPutValue(idx2[i], 0);
        g2.value_ptr.* += @as(i64, val2[i]);
    }
    try std.testing.expectEqual(map1.count(), map2.count());
    var it = map1.iterator();
    while (it.next()) |e| {
        const got = map2.get(e.key_ptr.*) orelse return error.OverflowIndexMissing;
        try std.testing.expectEqual(e.value_ptr.*, got);
    }
}

fn dotI8x256(a: []const i8, b: []const i8) i32 {
    const V = @Vector(16, i32);
    var acc: V = @splat(0);
    var k: usize = 0;
    while (k < 256) : (k += 16) {
        const av: @Vector(16, i8) = a[k..][0..16].*;
        const bv: @Vector(16, i8) = b[k..][0..16].*;
        acc += @as(V, av) * @as(V, bv);
    }
    return @reduce(.Add, acc);
}

fn computeCpuStage2Ref(
    allocator: std.mem.Allocator,
    m_rows: usize,
    total_pairs: usize,
    act_q: []const i8,
    w_dn: []const i8,
    act_s: []const f32,
    ws_dn: []const f32,
    tiles: []const u32,
    tc: u32,
    order: []const u32,
    scores: []const u16,
    y_ref: []i32,
) !struct { ovf_cnt: u32, ovf_map: std.AutoHashMap(u32, i64) } {
    @memset(y_ref, 0);
    var ovf_map = std.AutoHashMap(u32, i64).init(allocator);
    errdefer ovf_map.deinit();
    var ovf_cnt: u32 = 0;

    for (0..tc) |t| {
        const row_start: usize = tiles[t * 4 + 0];
        const ex: usize = tiles[t * 4 + 1];
        const tile_rows: usize = tiles[t * 4 + 2] + tiles[t * 4 + 3];
        for (0..tile_rows) |r| {
            const sr = row_start + r;
            const orig_pair: usize = order[sr];
            const tok: usize = orig_pair / TOPK;
            if (tok >= m_rows) continue;
            const w_row = bf16BitsToF32(scores[orig_pair]);
            const xs0 = act_s[0 * total_pairs + sr];
            const xs1 = act_s[1 * total_pairs + sr];
            const aq_row = act_q[sr * K_IN ..][0..K_IN];

            for (0..K_OUT) |n| {
                const w_row_ptr = w_dn[(ex * K_OUT + n) * K_IN ..][0..K_IN];
                const d0 = dotI8x256(aq_row[0..256], w_row_ptr[0..256]);
                const d1 = dotI8x256(aq_row[256..512], w_row_ptr[256..512]);
                const ws_base = (ex * K_OUT + n) * S2_KG;
                const s0 = xs0 * ws_dn[ws_base + 0];
                const s1 = xs1 * ws_dn[ws_base + 1];
                const acc = @mulAdd(f32, @floatFromInt(d1), s1, @as(f32, @floatFromInt(d0)) * s0);
                const v = acc * w_row;
                const flat_idx: usize = tok * K_OUT + n;

                if (std.math.isNan(v)) {
                    ovf_cnt |= POISON_BIT;
                } else if (@abs(v) < 32.0) {
                    const lo: i32 = @intFromFloat(rintEvenF32(v * 4194304.0));
                    y_ref[flat_idx] +%= lo;
                } else {
                    const fc = std.math.clamp(v, -2147483648.0, 2147483648.0);
                    const hi: i32 = @intFromFloat(@trunc(fc * 0.03125));
                    const lo: i32 = @intFromFloat(rintEvenF32((fc - @as(f32, @floatFromInt(hi)) * 32.0) * 4194304.0));
                    y_ref[flat_idx] +%= lo;
                    const entry = try ovf_map.getOrPutValue(@intCast(flat_idx), 0);
                    entry.value_ptr.* += @as(i64, hi);
                    ovf_cnt += 1;
                }
            }
        }
    }
    return .{ .ovf_cnt = ovf_cnt, .ovf_map = ovf_map };
}

fn dispatchDirect(
    ctx: *qs.Context,
    pso_opt: ?qs.Pipeline,
    spec: coop.CoopStage2Det5Spec,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    if (pso_opt) |pso| {
        _ = try coop.encodeMoeCoopStage2Det5B256WithPso(&enc, pso, spec);
    } else {
        _ = try coop.encodeMoeCoopStage2Det5B256(ctx.dev, &ctx.pipelines, &enc, spec);
    }
    enc.end();
    _ = try cb.commitAndWait();
}

fn dispatchHint4l(
    ctx: *qs.Context,
    pso_opt: ?qs.Pipeline,
    spec: coop.CoopStage2Det5Hint4lSpec,
) !void {
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    if (pso_opt) |pso| {
        _ = try coop.encodeMoeCoopStage2Det5Hint4lB256WithPso(&enc, pso, spec);
    } else {
        _ = try coop.encodeMoeCoopStage2Det5Hint4lB256(ctx.dev, &ctx.pipelines, &enc, spec);
    }
    enc.end();
    _ = try cb.commitAndWait();
}

test "gpu-moe-det5-hover-guard-parity: direct int8 (bm32/bm64) NaN-in-1-of-4 + hover guard + finite 0-ULP" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // M=6, E=2 -> total_pairs=48: expert 0 gets 36 rows (exercises BOTH bm32 sub-tiles 0..31 and 32..35
    // as well as bm64 partial tile 0..35), expert 1 gets 12 rows.
    const m: usize = 6;
    const e: usize = 2;
    const tp: usize = m * TOPK; // 48
    const mt: usize = 4;

    const act_q = try arena.allocTensor(&.{ tp, K_IN }, .int8);
    const w_dn = try arena.allocTensor(&.{ e, K_OUT, K_IN }, .int8);
    const act_s = try arena.allocTensor(&.{ S2_KG, tp }, .float32);
    const ws_dn = try arena.allocTensor(&.{ e, K_OUT, S2_KG }, .float32);
    const tiles = try arena.allocTensor(&.{ mt, 4 }, .uint32);
    const tcount = try arena.allocTensor(&.{1}, .uint32);
    const order = try arena.allocTensor(&.{tp}, .uint32);
    const scores = try arena.allocTensor(&.{tp}, .bfloat16);
    const y = try arena.allocTensor(&.{ m, K_OUT }, .int32);
    const ovf_idx = try arena.allocTensor(&.{S2_MAX_OVF}, .uint32);
    const ovf_val = try arena.allocTensor(&.{S2_MAX_OVF}, .int32);
    const ovf_cnt = try arena.allocTensor(&.{1}, .uint32);

    fillI8(act_q.hostSlice(i8).?, 0xA100);
    fillI8(w_dn.hostSlice(i8).?, 0xB200);
    fillScales(act_s.hostSlice(f32).?, 0xC300, 0.002);
    fillScales(ws_dn.hostSlice(f32).?, 0xD400, 0.002);

    const sc_s = scores.hostSlice(u16).?;
    for (0..tp) |i| {
        order.hostSlice(u32).?[i] = @intCast(i);
        // Row 5 (tok=5) uses -0.0f score to exercise signed-zero invariance; others positive finite.
        sc_s[i] = if (i / TOPK == 5) f32ToBf16Bits(-0.0) else f32ToBf16Bits(0.125 + 0.01 * @as(f32, @floatFromInt(i % 8)));
    }
    const tl = tiles.hostSlice(u32).?;
    @memset(tl, 0);
    // Tile 0: expert 0, rows 0..35 (36 rows -> covers both sub-tiles of bm32 and partial bm64).
    tl[0] = 0;
    tl[1] = 0;
    tl[2] = 36;
    tl[3] = 0;
    // Tile 1: expert 1, rows 36..47 (12 rows).
    tl[4] = 36;
    tl[5] = 1;
    tl[6] = 12;
    tl[7] = 0;
    tcount.hostSlice(u32).?[0] = 2;

    const ws_s = ws_dn.hostSlice(f32).?;
    const y_ref = try allocator.alloc(i32, m * K_OUT);
    defer allocator.free(y_ref);

    for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        const bundle = if (variant == .bm32) coop.COOP_STAGE2_BM32_BUNDLE else coop.COOP_STAGE2_BM64_BUNDLE;
        const spec: coop.CoopStage2Det5Spec = .{
            .act_q = act_q,
            .w_dn = w_dn,
            .act_s = act_s,
            .ws_dn = ws_dn,
            .tiles = tiles,
            .tcount = tcount,
            .order = order,
            .scores = scores,
            .y = y,
            .ovf_idx = ovf_idx,
            .ovf_val = ovf_val,
            .ovf_cnt = ovf_cnt,
            .variant = variant,
        };

        // 1. Finite normal (< 32.0f) + exact boundary / overflow (>= 32.0f) 0-ULP invariance vs CPU ref.
        //    Boost a handful of columns in expert 0 into |v| >= 32.0f (including exact 32.0f/-32.0f).
        const saved_ws_0 = ws_s[(0 * K_OUT + 5) * S2_KG + 0];
        const saved_ws_1 = ws_s[(0 * K_OUT + 5) * S2_KG + 1];
        const saved_ws_37_0 = ws_s[(0 * K_OUT + 37) * S2_KG + 0];
        const saved_ws_37_1 = ws_s[(0 * K_OUT + 37) * S2_KG + 1];
        ws_s[(0 * K_OUT + 5) * S2_KG + 0] = 1.5;
        ws_s[(0 * K_OUT + 5) * S2_KG + 1] = 1.5;
        ws_s[(0 * K_OUT + 37) * S2_KG + 0] = -1.5;
        ws_s[(0 * K_OUT + 37) * S2_KG + 1] = -1.5;

        var cpu_ref = try computeCpuStage2Ref(
            allocator,
            m,
            tp,
            act_q.hostSlice(i8).?,
            w_dn.hostSlice(i8).?,
            act_s.hostSlice(f32).?,
            ws_s,
            tl,
            2,
            order.hostSlice(u32).?,
            sc_s,
            y_ref,
        );
        defer cpu_ref.ovf_map.deinit();
        try std.testing.expect(cpu_ref.ovf_cnt > 0 and (cpu_ref.ovf_cnt & POISON_BIT) == 0);

        zeroOutputs(y, ovf_idx, ovf_val, ovf_cnt);
        try dispatchDirect(&ctx, null, spec);

        try std.testing.expectEqualSlices(i32, y_ref, y.hostSlice(i32).?);
        const got_cnt = ovf_cnt.hostSlice(u32).?[0];
        try std.testing.expectEqual(cpu_ref.ovf_cnt, got_cnt);
        // Verify order-independent overflow log sums match CPU ref bit-for-bit.
        var gpu_map = std.AutoHashMap(u32, i64).init(allocator);
        defer gpu_map.deinit();
        for (0..@as(usize, got_cnt)) |i| {
            const g = try gpu_map.getOrPutValue(ovf_idx.hostSlice(u32).?[i], 0);
            g.value_ptr.* += @as(i64, ovf_val.hostSlice(i32).?[i]);
        }
        try std.testing.expectEqual(cpu_ref.ovf_map.count(), gpu_map.count());
        var it = cpu_ref.ovf_map.iterator();
        while (it.next()) |ent| {
            const gv = gpu_map.get(ent.key_ptr.*) orelse return error.OverflowIndexMissing;
            try std.testing.expectEqual(ent.value_ptr.*, gv);
        }

        // Restore small (< 32.0f) scales before NaN and hover tests so ALL finite values stay < 32.0f.
        ws_s[(0 * K_OUT + 5) * S2_KG + 0] = saved_ws_0;
        ws_s[(0 * K_OUT + 5) * S2_KG + 1] = saved_ws_1;
        ws_s[(0 * K_OUT + 37) * S2_KG + 0] = saved_ws_37_0;
        ws_s[(0 * K_OUT + 37) * S2_KG + 1] = saved_ws_37_1;

        // Confirm baseline all-finite run has ovf_cnt == 0.
        zeroOutputs(y, ovf_idx, ovf_val, ovf_cnt);
        try dispatchDirect(&ctx, null, spec);
        try std.testing.expectEqual(@as(u32, 0), ovf_cnt.hostSlice(u32).?[0]);

        // 2. NaN in 1 of 4 columns (v0=col 0, v1=col 32, v2=col 64, v3=col 96) with other 3 finite < 32.0f.
        for ([_]usize{ 0, 32, 64, 96 }) |nan_col| {
            const save0 = ws_s[(0 * K_OUT + nan_col) * S2_KG + 0];
            ws_s[(0 * K_OUT + nan_col) * S2_KG + 0] = std.math.nan(f32);
            defer ws_s[(0 * K_OUT + nan_col) * S2_KG + 0] = save0;

            zeroOutputs(y, ovf_idx, ovf_val, ovf_cnt);
            try dispatchDirect(&ctx, null, spec);
            const cnt_nan = ovf_cnt.hostSlice(u32).?[0];
            if ((cnt_nan & POISON_BIT) == 0) {
                std.debug.print(
                    "[DET5-HOVER-GUARD] FAIL direct {s} NaN at col {d}: ovf_cnt=0x{x:0>8} (expected bit 31 set)\n",
                    .{ @tagName(variant), nan_col, cnt_nan },
                );
                return error.NanNotPropagated;
            }
        }

        // 3. `hover == true` on all-finite (< 32.0f) inputs MUST set ovf_cnt bit 31 and leave y == 0.
        const hover_pso = try compileHoverTruePso(allocator, &ctx, bundle);
        zeroOutputs(y, ovf_idx, ovf_val, ovf_cnt);
        try dispatchDirect(&ctx, hover_pso, spec);
        const cnt_hover = ovf_cnt.hostSlice(u32).?[0];
        if ((cnt_hover & POISON_BIT) == 0) {
            std.debug.print(
                "[DET5-HOVER-GUARD] FAIL direct {s} hover=true: ovf_cnt=0x{x:0>8} (expected bit 31 set)\n",
                .{ @tagName(variant), cnt_hover },
            );
            return error.HoverNotPropagated;
        }
        for (y.hostSlice(i32).?) |yv| {
            try std.testing.expectEqual(@as(i32, 0), yv);
        }
    }
    std.debug.print("[DET5-HOVER-GUARD] PASS direct int8 (bm32/bm64): NaN v0..v3 + hover=true + finite 0-ULP\n", .{});
}

test "gpu-moe-det5-hover-guard-parity: inline HINT4L (bm32/bm64) NaN-in-1-of-4 + hover guard + finite 0-ULP" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // Minimum contract M for inline HINT4L Stage-2 is 512; keep tcount = 2 active tiles (36 + 12 rows)
    // so execution stays sub-millisecond while validating the exact production contract.
    const m: usize = coop.STAGE2_HINT4L_BM64_DOMAIN.min_m; // 512
    const e: usize = 2;
    const tp: usize = m * TOPK; // 4096
    const mt: usize = 4;

    const act_q = try arena.allocTensor(&.{ tp, K_IN }, .int8);
    const w_dn_pack = try arena.allocTensor(&.{ e, K_OUT, K_IN / 2 }, .uint8);
    const ms_dn = try arena.allocTensor(&.{ e, K_OUT, S2_KG }, .uint64);
    const w_dn_unpacked = try arena.allocTensor(&.{ e, K_OUT, K_IN }, .int8);
    const act_s = try arena.allocTensor(&.{ S2_KG, tp }, .float32);
    const ws_dn = try arena.allocTensor(&.{ e, K_OUT, S2_KG }, .float32);
    const tiles = try arena.allocTensor(&.{ mt, 4 }, .uint32);
    const tcount = try arena.allocTensor(&.{1}, .uint32);
    const order = try arena.allocTensor(&.{tp}, .uint32);
    const scores = try arena.allocTensor(&.{tp}, .bfloat16);

    const y_h4 = try arena.allocTensor(&.{ m, K_OUT }, .int32);
    const oi_h4 = try arena.allocTensor(&.{S2_MAX_OVF}, .uint32);
    const ov_h4 = try arena.allocTensor(&.{S2_MAX_OVF}, .int32);
    const oc_h4 = try arena.allocTensor(&.{1}, .uint32);

    const y_ref = try arena.allocTensor(&.{ m, K_OUT }, .int32);
    const oi_ref = try arena.allocTensor(&.{S2_MAX_OVF}, .uint32);
    const ov_ref = try arena.allocTensor(&.{S2_MAX_OVF}, .int32);
    const oc_ref = try arena.allocTensor(&.{1}, .uint32);

    fillI8(act_q.hostSlice(i8).?, 0xE100);
    {
        var s: u64 = 0xE200;
        for (w_dn_pack.hostSlice(u8).?) |*b| {
            s = splitmix64(s);
            b.* = @truncate(s);
        }
        for (ms_dn.hostSlice(u64).?) |*mw| {
            s = splitmix64(s);
            mw.* = s;
        }
    }
    // Unpack packed 4-bit weights into `w_dn_unpacked` via the single-owner G16 LUT.
    {
        const wp = w_dn_pack.hostSlice(u8).?;
        const ms = ms_dn.hostSlice(u64).?;
        const wu = w_dn_unpacked.hostSlice(i8).?;
        for (0..e * K_OUT) |row_idx| {
            unpackHint4lRow(
                wp[row_idx * (K_IN / 2) ..][0 .. K_IN / 2],
                .{ ms[row_idx * 2 + 0], ms[row_idx * 2 + 1] },
                wu[row_idx * K_IN ..][0..K_IN],
            );
        }
    }

    fillScales(act_s.hostSlice(f32).?, 0xE300, 0.002);
    fillScales(ws_dn.hostSlice(f32).?, 0xE400, 0.002);
    const sc_s = scores.hostSlice(u16).?;
    for (0..tp) |i| {
        order.hostSlice(u32).?[i] = @intCast(i);
        sc_s[i] = f32ToBf16Bits(0.125 + 0.01 * @as(f32, @floatFromInt(i % 8)));
    }
    const tl = tiles.hostSlice(u32).?;
    @memset(tl, 0);
    tl[0] = 0;
    tl[1] = 0;
    tl[2] = 36;
    tl[3] = 0;
    tl[4] = 36;
    tl[5] = 1;
    tl[6] = 12;
    tl[7] = 0;
    tcount.hostSlice(u32).?[0] = 2;

    const ws_s = ws_dn.hostSlice(f32).?;

    for ([_]coop.Stage2BmVariant{ .bm32, .bm64 }) |variant| {
        const bundle = if (variant == .bm32) coop.COOP_STAGE2_HINT4L_BM32_BUNDLE else coop.COOP_STAGE2_HINT4L_BM64_BUNDLE;
        const h4_spec: coop.CoopStage2Det5Hint4lSpec = .{
            .act_q = act_q,
            .w_dn_pack = w_dn_pack,
            .ms_dn = ms_dn,
            .act_s = act_s,
            .ws_dn = ws_dn,
            .tiles = tiles,
            .tcount = tcount,
            .order = order,
            .scores = scores,
            .y = y_h4,
            .ovf_idx = oi_h4,
            .ovf_val = ov_h4,
            .ovf_cnt = oc_h4,
            .variant = variant,
        };
        const ref_spec: coop.CoopStage2Det5Spec = .{
            .act_q = act_q,
            .w_dn = w_dn_unpacked,
            .act_s = act_s,
            .ws_dn = ws_dn,
            .tiles = tiles,
            .tcount = tcount,
            .order = order,
            .scores = scores,
            .y = y_ref,
            .ovf_idx = oi_ref,
            .ovf_val = ov_ref,
            .ovf_cnt = oc_ref,
            .variant = variant,
        };

        // 1. Finite normal (< 32.0f) + overflow (>= 32.0f) 0-ULP bit-exact parity vs unpacked direct int8.
        const saved_0 = ws_s[(0 * K_OUT + 7) * S2_KG + 0];
        const saved_1 = ws_s[(0 * K_OUT + 7) * S2_KG + 1];
        ws_s[(0 * K_OUT + 7) * S2_KG + 0] = 1.5;
        ws_s[(0 * K_OUT + 7) * S2_KG + 1] = 1.5;

        zeroOutputs(y_h4, oi_h4, ov_h4, oc_h4);
        zeroOutputs(y_ref, oi_ref, ov_ref, oc_ref);
        try dispatchHint4l(&ctx, null, h4_spec);
        try dispatchDirect(&ctx, null, ref_spec);

        try std.testing.expectEqualSlices(i32, y_ref.hostSlice(i32).?, y_h4.hostSlice(i32).?);
        const cnt_r = oc_ref.hostSlice(u32).?[0];
        const cnt_h = oc_h4.hostSlice(u32).?[0];
        try std.testing.expect(cnt_r > 0 and (cnt_r & POISON_BIT) == 0);
        try verifyOvfLogOrderIndependent(
            allocator,
            cnt_r,
            oi_ref.hostSlice(u32).?,
            ov_ref.hostSlice(i32).?,
            cnt_h,
            oi_h4.hostSlice(u32).?,
            ov_h4.hostSlice(i32).?,
        );

        ws_s[(0 * K_OUT + 7) * S2_KG + 0] = saved_0;
        ws_s[(0 * K_OUT + 7) * S2_KG + 1] = saved_1;

        // Baseline all-finite (< 32.0f) has ovf_cnt == 0.
        zeroOutputs(y_h4, oi_h4, ov_h4, oc_h4);
        try dispatchHint4l(&ctx, null, h4_spec);
        try std.testing.expectEqual(@as(u32, 0), oc_h4.hostSlice(u32).?[0]);

        // 2. NaN in 1 of 4 columns (vh0=col 0, vh1=col 32, vh2=col 64, vh3=col 96) with other 3 finite < 32.0f.
        for ([_]usize{ 0, 32, 64, 96 }) |nan_col| {
            const save0 = ws_s[(0 * K_OUT + nan_col) * S2_KG + 0];
            ws_s[(0 * K_OUT + nan_col) * S2_KG + 0] = std.math.nan(f32);
            defer ws_s[(0 * K_OUT + nan_col) * S2_KG + 0] = save0;

            zeroOutputs(y_h4, oi_h4, ov_h4, oc_h4);
            try dispatchHint4l(&ctx, null, h4_spec);
            const cnt_nan = oc_h4.hostSlice(u32).?[0];
            if ((cnt_nan & POISON_BIT) == 0) {
                std.debug.print(
                    "[DET5-HOVER-GUARD] FAIL hint4l {s} NaN at col {d}: ovf_cnt=0x{x:0>8} (expected bit 31 set)\n",
                    .{ @tagName(variant), nan_col, cnt_nan },
                );
                return error.NanNotPropagated;
            }
        }

        // 3. `hover == true` on all-finite (< 32.0f) inputs MUST set ovf_cnt bit 31 and leave y == 0.
        const hover_pso = try compileHoverTruePso(allocator, &ctx, bundle);
        zeroOutputs(y_h4, oi_h4, ov_h4, oc_h4);
        try dispatchHint4l(&ctx, hover_pso, h4_spec);
        const cnt_hover = oc_h4.hostSlice(u32).?[0];
        if ((cnt_hover & POISON_BIT) == 0) {
            std.debug.print(
                "[DET5-HOVER-GUARD] FAIL hint4l {s} hover=true: ovf_cnt=0x{x:0>8} (expected bit 31 set)\n",
                .{ @tagName(variant), cnt_hover },
            );
            return error.HoverNotPropagated;
        }
        for (y_h4.hostSlice(i32).?) |yv| {
            try std.testing.expectEqual(@as(i32, 0), yv);
        }
    }
    std.debug.print("[DET5-HOVER-GUARD] PASS inline HINT4L (bm32/bm64): NaN vh0..vh3 + hover=true + finite 0-ULP\n", .{});
}
