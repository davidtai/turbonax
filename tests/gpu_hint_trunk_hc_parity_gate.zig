// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Row-Invariance, Zero-JHS-Transpose & Live Mutant Gate for 2D Trunk
//! HINT4v2 / HINT5v2 / HINT6v2 Unified Hyper-Connections (`HcL1UnifiedCore` + `HcL2UnifiedCore`,
//! `M = 1..16`, 18 new pipelines: 12 L1 + 6 L2).

const std = @import("std");
const qs = @import("quicksilver");
const hc = @import("turbonax_hc");
const nax_int8 = @import("turbonax_nax_int8");
const oracle = @import("hint_v2_test_oracle.zig");

const HcQuant = hc.HcQuant;
const HintFmt = nax_int8.HintPromptFormat;

const HC_N: usize = 4;
const HIDDEN: usize = 2048;
const K_DIM: usize = HC_N * HIDDEN; // 8192
const N_DOWN: usize = 256;

const ALL_HINT_HC = [_]HcQuant{ .hint4v2, .hint5v2, .hint6v2 };

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*x| {
        const u = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFFFF)) / 32768.0 - 1.0) * scale;
        x.* = qs.f32ToBf16(u);
    }
}

fn fillF32(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var st = seed;
    for (dst) |*x| {
        const t = @as(f32, @floatFromInt(splitmix64(&st) & 0xFFFF)) / 65535.0;
        x.* = lo + t * (hi - lo);
    }
}

fn plantExhaustiveAndDecode(
    fmt: HintFmt,
    rows: usize,
    k_dim: usize,
    w_pack: []u8,
    w_ms: []u8,
    out_i8: []i8,
    seed: u64,
) void {
    oracle.fillAndDecodeRowMajor(fmt, w_pack, w_ms, rows, k_dim, out_i8, seed);
    // Explicitly overwrite the first `256 * numCodes(fmt)` groups/lanes so EVERY `(sel, code)` pair
    // across all 16 lanes in a G16 group is guaranteed to be exercised on GPU.
    const nc = oracle.numCodes(fmt);
    const w_row_bytes: usize = fmt.weightBytesPerRow(@intCast(k_dim));
    const ms_cols: usize = fmt.msLastDim(@intCast(k_dim));
    const grps_per_row = k_dim / 16;
    for (0..256) |sel| {
        for (0..nc) |code| {
            const flat_g = sel * nc + code;
            const r = flat_g / grps_per_row;
            const g = flat_g % grps_per_row;
            if (r >= rows) continue;
            w_ms[r * ms_cols + g] = @intCast(sel);
            const w_row = w_pack[r * w_row_bytes ..][0..w_row_bytes];
            for (0..16) |lane| {
                const c_lane: u8 = @intCast((code + lane) % nc);
                oracle.writePackedCode(fmt, w_row, g * 16 + lane, c_lane);
            }
        }
    }
    oracle.decodePackedRowMajorToI8(fmt, w_pack, w_ms, rows, k_dim, out_i8);
}

fn patchMslUnique(allocator: std.mem.Allocator, src: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleNotUnique;
    const out = try allocator.alloc(u8, src.len - needle.len + replacement.len);
    @memcpy(out[0..first], src[0..first]);
    @memcpy(out[first..][0..replacement.len], replacement);
    @memcpy(out[first + replacement.len ..], src[first + needle.len ..]);
    return out;
}

fn mutateCachedPsoInPlace(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    needle: []const u8,
    replacement: []const u8,
) !void {
    const src = bundle.msl_source orelse return error.MissingMslSource;
    const mut_src = try patchMslUnique(allocator, src, needle, replacement);
    defer allocator.free(mut_src);

    const target_kid = qs.op_contract.kernelId(bundle.fn_name_z);
    var mutated: usize = 0;
    var it = cache.map.valueIterator();
    while (it.next()) |entry_ptr| {
        const entry = entry_ptr.*;
        if (entry.pipe.kernel_id != target_kid) continue;
        var mut_pso = try dev.compileKernelFc(.msl, mut_src, bundle.fn_name_z, bundle.math_mode, &entry.fn_consts_owned);
        if (entry.fn_consts_owned.len > 0) mut_pso.fn_consts = &entry.fn_consts_owned;
        if (entry.verify_name_owned) |nm| mut_pso.verify_name = nm;
        entry.pipe.deinit();
        entry.pipe = mut_pso;
        mutated += 1;
    }
    if (mutated == 0) return error.MutantCacheEntryMissing;
}

// =============================================================================
// 1. Unified L1 (`HcL1UnifiedCore`): All 12 HINT4/5/6v2 Pipelines, M = 1..16,
//    0-ULP Parity vs HINT8, Row Invariance, Prewarm rt_jit==0, Live Mutant
// =============================================================================

test "hint trunk hc parity: L1 all 12 HINT4/5/6v2 pipelines 0-ULP vs HINT8, row invariance M=1..16, rt_jit=0, mutant" {
    const a = std.testing.allocator;
    var ctx = try qs.Context.init(a);
    defer ctx.deinit();

    const max_m: usize = 16;
    var b_h_in = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_h_in.deinit();
    var b_norm_w = try ctx.allocBuffer(K_DIM * 2);
    defer b_norm_w.deinit();
    var b_inj_w = try ctx.allocBuffer(K_DIM * HC_N * 2);
    defer b_inj_w.deinit();
    var b_prev_out = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_prev_out.deinit();
    var b_prev_inj = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_prev_inj.deinit();

    var b_down_i8 = try ctx.allocBuffer(N_DOWN * K_DIM);
    defer b_down_i8.deinit();
    var b_down_s = try ctx.allocBuffer((K_DIM / 256) * N_DOWN * 4);
    defer b_down_s.deinit();

    var b_h_next_ref = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_h_next_ref.deinit();
    var b_n4_ref = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_n4_ref.deinit();
    var b_dp_ref = try ctx.allocBuffer(max_m * HC_N * N_DOWN * 4);
    defer b_dp_ref.deinit();
    var b_ip_ref = try ctx.allocBuffer(max_m * HC_N * HC_N * 4);
    defer b_ip_ref.deinit();

    var b_h_next_got = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_h_next_got.deinit();
    var b_n4_got = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_n4_got.deinit();
    var b_dp_got = try ctx.allocBuffer(max_m * HC_N * N_DOWN * 4);
    defer b_dp_got.deinit();
    var b_ip_got = try ctx.allocBuffer(max_m * HC_N * HC_N * 4);
    defer b_ip_got.deinit();

    fillBf16(b_h_in.sliceAs(u16, max_m * K_DIM).?, 0x1101, 0.5);
    fillBf16(b_norm_w.sliceAs(u16, K_DIM).?, 0x1102, 1.0);
    fillBf16(b_inj_w.sliceAs(u16, K_DIM * HC_N).?, 0x1103, 0.25);
    fillBf16(b_prev_out.sliceAs(u16, max_m * HIDDEN).?, 0x1104, 0.4);
    fillBf16(b_prev_inj.sliceAs(u16, max_m * HC_N).?, 0x1105, 0.6);
    fillF32(b_down_s.sliceAs(f32, (K_DIM / 256) * N_DOWN).?, 0x1106, 0.002, 0.03);

    const t_norm_w = try b_norm_w.asTensor(&.{ HC_N, HIDDEN }, .bfloat16);
    const t_inj_w = try b_inj_w.asTensor(&.{ K_DIM, HC_N }, .bfloat16);
    const t_down_i8 = try b_down_i8.asTensor(&.{ N_DOWN, K_DIM }, .int8);
    const t_down_s = try b_down_s.asTensor(&.{ K_DIM / 256, N_DOWN }, .float32);

    for (ALL_HINT_HC, 0..) |quant, wi| {
        const fmt = hc.hc_unified.hintFormatFor(quant).?;
        const w_cols: usize = fmt.weightBytesPerRow(K_DIM);
        const ms_cols: usize = fmt.msLastDim(K_DIM);
        var b_down_w = try ctx.allocBuffer(N_DOWN * w_cols);
        defer b_down_w.deinit();
        var b_down_ms = try ctx.allocBuffer(N_DOWN * ms_cols);
        defer b_down_ms.deinit();

        plantExhaustiveAndDecode(
            fmt,
            N_DOWN,
            K_DIM,
            b_down_w.bytes().?[0 .. N_DOWN * w_cols],
            b_down_ms.bytes().?[0 .. N_DOWN * ms_cols],
            b_down_i8.sliceAs(i8, N_DOWN * K_DIM).?,
            0x2201 + wi * 37,
        );

        const t_down_w = try b_down_w.asTensor(&.{ N_DOWN, @intCast(w_cols) }, .uint8);
        const t_down_ms = try b_down_ms.asTensor(&.{ N_DOWN, @intCast(ms_cols) }, .uint8);

        // Single-owner full prewarm (`prewarmHcUnifiedAll`) covers all 4 (write x inj) x M=1..8 -> rt_jit == 0!
        _ = try hc.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, quant);
        _ = try hc.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, .hint8);
        const compiles_after_prewarm = ctx.dev.runtimeCompileCount();

        // Check all 4 (write x inj) variants across EVERY served M = 1..8 plus chunked 9..16 slices!
        for ([_]bool{ false, true }) |wr| {
            for ([_]bool{ false, true }) |inj| {
                const ms_to_test: []const u32 = if (wr and inj)
                    &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 16 }
                else
                    &.{ 1, 2, 3, 4, 5, 6, 7, 8 };
                for (ms_to_test) |m_u| {
                    const m: i32 = @intCast(m_u);
                    const t_h_in = try b_h_in.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
                    const t_po = try b_prev_out.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
                    const t_pi = try b_prev_inj.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);
                    const t_hn_ref = try b_h_next_ref.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
                    const t_n4_ref = try b_n4_ref.asTensor(&.{ 1, m, HC_N, HIDDEN }, .bfloat16);
                    const t_dp_ref = try b_dp_ref.asTensor(&.{ m, HC_N, N_DOWN }, .float32);
                    const t_ip_ref = try b_ip_ref.asTensor(&.{ m, HC_N, HC_N }, .float32);
                    const t_hn_got = try b_h_next_got.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
                    const t_n4_got = try b_n4_got.asTensor(&.{ 1, m, HC_N, HIDDEN }, .bfloat16);
                    const t_dp_got = try b_dp_got.asTensor(&.{ m, HC_N, N_DOWN }, .float32);
                    const t_ip_got = try b_ip_got.asTensor(&.{ m, HC_N, HC_N }, .float32);

                    // C2: poison EVERY output buffer before EVERY launch so stale bytes can never mask a skipped write.
                    @memset(b_h_next_ref.bytes().?, 0x5A);
                    @memset(b_n4_ref.bytes().?, 0x5A);
                    @memset(b_dp_ref.bytes().?, 0x5A);
                    @memset(b_ip_ref.bytes().?, 0x5A);
                    @memset(b_h_next_got.bytes().?, 0xA5);
                    @memset(b_n4_got.bytes().?, 0xA5);
                    @memset(b_dp_got.bytes().?, 0xA5);
                    @memset(b_ip_got.bytes().?, 0xA5);

                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = .hint8,
                        .h_in = t_h_in,
                        .norm_w = t_norm_w,
                        .down_w = t_down_i8,
                        .down_s = t_down_s,
                        .inj_w = if (inj) t_inj_w else null,
                        .prev_out = if (wr) t_po else null,
                        .prev_inj = if (wr) t_pi else null,
                        .h_next = if (wr) t_hn_ref else null,
                        .n4_out = t_n4_ref,
                        .down_part = t_dp_ref,
                        .inj_part = t_ip_ref,
                    });
                    _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                        .quant = quant,
                        .h_in = t_h_in,
                        .norm_w = t_norm_w,
                        .down_w = t_down_w,
                        .down_ms = t_down_ms,
                        .down_s = t_down_s,
                        .inj_w = if (inj) t_inj_w else null,
                        .prev_out = if (wr) t_po else null,
                        .prev_inj = if (wr) t_pi else null,
                        .h_next = if (wr) t_hn_got else null,
                        .n4_out = t_n4_got,
                        .down_part = t_dp_got,
                        .inj_part = t_ip_got,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    try std.testing.expectEqualSlices(u8, t_n4_ref.hostSlice(u8).?, t_n4_got.hostSlice(u8).?);
                    try std.testing.expectEqualSlices(u8, t_dp_ref.hostSlice(u8).?, t_dp_got.hostSlice(u8).?);
                    if (wr) try std.testing.expectEqualSlices(u8, t_hn_ref.hostSlice(u8).?, t_hn_got.hostSlice(u8).?);
                    if (inj) try std.testing.expectEqualSlices(u8, t_ip_ref.hostSlice(u8).?, t_ip_got.hostSlice(u8).?);
                }
            }
        }
        try std.testing.expectEqual(compiles_after_prewarm, ctx.dev.runtimeCompileCount());

        // Row invariance: row 0 of M = 16 equals freshly poisoned M = 1 bit-for-bit across ALL 4 L1 outputs!
        const hn16_row0 = try a.dupe(u8, b_h_next_got.bytes().?[0 .. K_DIM * 2]);
        defer a.free(hn16_row0);
        const n416_row0 = try a.dupe(u8, b_n4_got.bytes().?[0 .. K_DIM * 2]);
        defer a.free(n416_row0);
        const dp16_row0 = try a.dupe(u8, b_dp_got.bytes().?[0 .. HC_N * N_DOWN * 4]);
        defer a.free(dp16_row0);
        const ip16_row0 = try a.dupe(u8, b_ip_got.bytes().?[0 .. HC_N * HC_N * 4]);
        defer a.free(ip16_row0);
        @memset(b_h_next_got.bytes().?, 0xC3);
        @memset(b_n4_got.bytes().?, 0xC3);
        @memset(b_dp_got.bytes().?, 0xC3);
        @memset(b_ip_got.bytes().?, 0xC3);
        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .h_in = try b_h_in.asTensor(&.{ 1, 1, K_DIM }, .bfloat16),
                .norm_w = t_norm_w,
                .down_w = t_down_w,
                .down_ms = t_down_ms,
                .down_s = t_down_s,
                .inj_w = t_inj_w,
                .prev_out = try b_prev_out.asTensor(&.{ 1, 1, HIDDEN }, .bfloat16),
                .prev_inj = try b_prev_inj.asTensor(&.{ 1, 1, HC_N, 1 }, .bfloat16),
                .h_next = try b_h_next_got.asTensor(&.{ 1, 1, K_DIM }, .bfloat16),
                .n4_out = try b_n4_got.asTensor(&.{ 1, 1, HC_N, HIDDEN }, .bfloat16),
                .down_part = try b_dp_got.asTensor(&.{ 1, HC_N, N_DOWN }, .float32),
                .inj_part = try b_ip_got.asTensor(&.{ 1, HC_N, HC_N }, .float32),
            });
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqualSlices(u8, hn16_row0, b_h_next_got.bytes().?[0 .. K_DIM * 2]);
            try std.testing.expectEqualSlices(u8, n416_row0, b_n4_got.bytes().?[0 .. K_DIM * 2]);
            try std.testing.expectEqualSlices(u8, dp16_row0, b_dp_got.bytes().?[0 .. HC_N * N_DOWN * 4]);
            try std.testing.expectEqualSlices(u8, ip16_row0, b_ip_got.bytes().?[0 .. HC_N * HC_N * 4]);
        }
        try std.testing.expectEqual(compiles_after_prewarm, ctx.dev.runtimeCompileCount());
    }

    // Live GPU shader mutant on L1 HINT4v2: mutating scale fetch MUST diverge from golden!
    {
        const w_cols: usize = HintFmt.hint4v2_s16d16.weightBytesPerRow(K_DIM);
        const ms_cols: usize = HintFmt.hint4v2_s16d16.msLastDim(K_DIM);
        var b_dw = try ctx.allocBuffer(N_DOWN * w_cols);
        defer b_dw.deinit();
        var b_dms = try ctx.allocBuffer(N_DOWN * ms_cols);
        defer b_dms.deinit();
        oracle.fillAndDecodeRowMajor(.hint4v2_s16d16, b_dw.bytes().?, b_dms.bytes().?, N_DOWN, K_DIM, b_down_i8.sliceAs(i8, N_DOWN * K_DIM).?, 0x7701);

        var mut_cache = qs.PipelineCache.init(a);
        defer mut_cache.deinit();
        _ = try hc.prewarmHcL1UnifiedFc(ctx.dev, &mut_cache, .hint4v2, false, false, 1);
        const b_l1_h4 = for (hc.hc_unified.L1_TABLE) |r| {
            if (r.quant == .hint4v2 and !r.with_write and !r.with_inj) break r.bundle;
        } else return error.BundleNotFound;
        try mutateCachedPsoInPlace(a, ctx.dev, &mut_cache, b_l1_h4, "dc.ds0 = down_s[(blk << 8u) + n];", "dc.ds0 = down_s[(blk << 8u) + n] * 2.0f;");

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
            .quant = .hint4v2,
            .h_in = try b_h_in.asTensor(&.{ 1, 1, K_DIM }, .bfloat16),
            .norm_w = t_norm_w,
            .down_w = try b_dw.asTensor(&.{ N_DOWN, @intCast(w_cols) }, .uint8),
            .down_ms = try b_dms.asTensor(&.{ N_DOWN, @intCast(ms_cols) }, .uint8),
            .down_s = t_down_s,
            .n4_out = try b_n4_ref.asTensor(&.{ 1, 1, HC_N, HIDDEN }, .bfloat16),
            .down_part = try b_dp_ref.asTensor(&.{ 1, HC_N, N_DOWN }, .float32),
            .inj_part = try b_ip_ref.asTensor(&.{ 1, HC_N, HC_N }, .float32),
        });
        _ = try hc.encodeHcL1Unified(ctx.dev, &mut_cache, &enc, .{
            .quant = .hint4v2,
            .h_in = try b_h_in.asTensor(&.{ 1, 1, K_DIM }, .bfloat16),
            .norm_w = t_norm_w,
            .down_w = try b_dw.asTensor(&.{ N_DOWN, @intCast(w_cols) }, .uint8),
            .down_ms = try b_dms.asTensor(&.{ N_DOWN, @intCast(ms_cols) }, .uint8),
            .down_s = t_down_s,
            .n4_out = try b_n4_got.asTensor(&.{ 1, 1, HC_N, HIDDEN }, .bfloat16),
            .down_part = try b_dp_got.asTensor(&.{ 1, HC_N, N_DOWN }, .float32),
            .inj_part = try b_ip_got.asTensor(&.{ 1, HC_N, HC_N }, .float32),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expect(!std.mem.eql(u8, b_dp_ref.bytes().?[0 .. HC_N * N_DOWN * 4], b_dp_got.bytes().?[0 .. HC_N * N_DOWN * 4]));
    }
}

// =============================================================================
// 2. Unified L2 (`HcL2UnifiedCore`): All 6 HINT4/5/6v2 Pipelines, M = 1..16,
//    ZERO-JHS-Transpose 0-ULP Parity vs JHS HINT8, Row Invariance, Live Mutant
// =============================================================================

test "hint trunk hc parity: L2 all 6 HINT4/5/6v2 pipelines zero-JHS 0-ULP vs JHS HINT8, row invariance M=1..16, rt_jit=0, mutant" {
    const a = std.testing.allocator;
    var ctx = try qs.Context.init(a);
    defer ctx.deinit();

    const max_m: usize = 16;
    var b_dp = try ctx.allocBuffer(max_m * HC_N * N_DOWN * 4);
    defer b_dp.deinit();
    var b_n4 = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_n4.deinit();
    var b_ip = try ctx.allocBuffer(max_m * HC_N * HC_N * 4);
    defer b_ip.deinit();

    var b_up_i8_jhs = try ctx.allocBuffer(K_DIM * N_DOWN);
    defer b_up_i8_jhs.deinit();
    var b_up_s_std = try ctx.allocBuffer(K_DIM * 4);
    defer b_up_s_std.deinit();
    var b_up_s_jhs = try ctx.allocBuffer(K_DIM * 4);
    defer b_up_s_jhs.deinit();

    var b_mix_ref = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_mix_ref.deinit();
    var b_inj_ref = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_inj_ref.deinit();
    var b_mix_got = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_mix_got.deinit();
    var b_inj_got = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_inj_got.deinit();

    fillF32(b_dp.sliceAs(f32, max_m * HC_N * N_DOWN).?, 0x3101, -2.0, 2.0);
    fillBf16(b_n4.sliceAs(u16, max_m * K_DIM).?, 0x3102, 0.5);
    fillF32(b_ip.sliceAs(f32, max_m * HC_N * HC_N).?, 0x3103, -1.5, 1.5);
    fillF32(b_up_s_std.sliceAs(f32, K_DIM).?, 0x3104, 0.002, 0.03);

    // Permute standard [4, 2048] up_s -> JHS [2048, 4] for the HINT8 reference!
    const us_std = b_up_s_std.sliceAs(f32, K_DIM).?;
    const us_jhs = b_up_s_jhs.sliceAs(f32, K_DIM).?;
    for (0..HC_N) |h| {
        for (0..HIDDEN) |j| {
            us_jhs[j * HC_N + h] = us_std[h * HIDDEN + j];
        }
    }

    const tmp_std_i8 = try a.alloc(i8, K_DIM * N_DOWN);
    defer a.free(tmp_std_i8);

    const t_up_i8_jhs = try b_up_i8_jhs.asTensor(&.{ HIDDEN, HC_N, N_DOWN }, .int8);
    const t_up_s_jhs = try b_up_s_jhs.asTensor(&.{ HIDDEN, HC_N }, .float32);

    for (ALL_HINT_HC, 0..) |quant, wi| {
        const fmt = hc.hc_unified.hintFormatFor(quant).?;
        const w_cols: usize = fmt.weightBytesPerRow(N_DOWN);
        const ms_cols: usize = fmt.msLastDim(N_DOWN);
        var b_up_w = try ctx.allocBuffer(K_DIM * w_cols);
        defer b_up_w.deinit();
        var b_up_ms = try ctx.allocBuffer(K_DIM * ms_cols);
        defer b_up_ms.deinit();

        plantExhaustiveAndDecode(
            fmt,
            K_DIM,
            N_DOWN,
            b_up_w.bytes().?[0 .. K_DIM * w_cols],
            b_up_ms.bytes().?[0 .. K_DIM * ms_cols],
            tmp_std_i8,
            0x4201 + wi * 41,
        );
        // Permute decoded standard [4, 2048, 256] -> JHS [2048, 4, 256] for HINT8 reference.
        const dst_jhs = b_up_i8_jhs.sliceAs(i8, K_DIM * N_DOWN).?;
        for (0..HC_N) |h| {
            for (0..HIDDEN) |j| {
                const src_row = tmp_std_i8[(h * HIDDEN + j) * N_DOWN ..][0..N_DOWN];
                const dst_row = dst_jhs[(j * HC_N + h) * N_DOWN ..][0..N_DOWN];
                @memcpy(dst_row, src_row);
            }
        }

        _ = try hc.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, quant);
        _ = try hc.prewarmHcUnifiedAll(ctx.dev, &ctx.pipelines, .hint8);
        const compiles_after_prewarm = ctx.dev.runtimeCompileCount();

        for ([_]bool{ false, true }) |inj| {
            const ms_to_test: []const u32 = if (inj)
                &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 16 }
            else
                &.{ 1, 2, 3, 4, 5, 6, 7, 8 };
            for (ms_to_test, 0..) |m_u, mi| {
                const m: i32 = @intCast(m_u);
                // Exercise all 3 accepted on-disk up_s shapes ([1, 8192], [8192], [4, 2048]) & both up_w/up_ms ranks!
                const t_up_w = if ((mi & 1) == 0)
                    try b_up_w.asTensor(&.{ K_DIM, @intCast(w_cols) }, .uint8)
                else
                    try b_up_w.asTensor(&.{ HC_N, HIDDEN, @intCast(w_cols) }, .uint8);
                const t_up_ms = if ((mi & 1) == 0)
                    try b_up_ms.asTensor(&.{ K_DIM, @intCast(ms_cols) }, .uint8)
                else
                    try b_up_ms.asTensor(&.{ HC_N, HIDDEN, @intCast(ms_cols) }, .uint8);
                const t_up_s = switch (mi % 3) {
                    0 => try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32),
                    1 => try b_up_s_std.asTensor(&.{K_DIM}, .float32),
                    else => try b_up_s_std.asTensor(&.{ HC_N, HIDDEN }, .float32),
                };

                const t_dp = try b_dp.asTensor(&.{ m, HC_N, N_DOWN }, .float32);
                const t_n4 = try b_n4.asTensor(&.{ 1, m, HC_N, HIDDEN }, .bfloat16);
                const t_ip = try b_ip.asTensor(&.{ m, HC_N, HC_N }, .float32);
                const t_mix_ref = try b_mix_ref.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
                const t_inj_ref = try b_inj_ref.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);
                const t_mix_got = try b_mix_got.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
                const t_inj_got = try b_inj_got.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);

                // C2: poison BOTH mixed AND inj outputs before every launch!
                @memset(b_mix_ref.bytes().?, 0x5A);
                @memset(b_inj_ref.bytes().?, 0x5A);
                @memset(b_mix_got.bytes().?, 0xA5);
                @memset(b_inj_got.bytes().?, 0xA5);

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = .hint8,
                    .down_part = t_dp,
                    .up_w = t_up_i8_jhs,
                    .up_s = t_up_s_jhs,
                    .n4 = t_n4,
                    .inj_part = if (inj) t_ip else null,
                    .mixed = t_mix_ref,
                    .inj = if (inj) t_inj_ref else null,
                });
                _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                    .quant = quant,
                    .down_part = t_dp,
                    .up_w = t_up_w,
                    .up_ms = t_up_ms,
                    .up_s = t_up_s,
                    .n4 = t_n4,
                    .inj_part = if (inj) t_ip else null,
                    .mixed = t_mix_got,
                    .inj = if (inj) t_inj_got else null,
                });
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqualSlices(u8, t_mix_ref.hostSlice(u8).?, t_mix_got.hostSlice(u8).?);
                if (inj) try std.testing.expectEqualSlices(u8, t_inj_ref.hostSlice(u8).?, t_inj_got.hostSlice(u8).?);
            }
        }
        try std.testing.expectEqual(compiles_after_prewarm, ctx.dev.runtimeCompileCount());

        // Row invariance across ALL rows of native16 M = 9 and M = 16 vs row-by-row M = 1 (mixed AND inj)!
        const mix_m1_all = try a.alloc(u8, max_m * HIDDEN * 2);
        defer a.free(mix_m1_all);
        const inj_m1_all = try a.alloc(u8, max_m * HC_N * 2);
        defer a.free(inj_m1_all);
        const t_dp_full = try b_dp.asTensor(&.{ @intCast(max_m), HC_N, N_DOWN }, .float32);
        const t_ip_full = try b_ip.asTensor(&.{ @intCast(max_m), HC_N, HC_N }, .float32);
        const t_n4_full = try b_n4.asTensor(&.{ 1, @intCast(max_m), HC_N, HIDDEN }, .bfloat16);
        for (0..max_m) |row_i| {
            @memset(b_mix_got.bytes().?, 0xC3);
            @memset(b_inj_got.bytes().?, 0xC3);
            var t_dp_r = try qs.Tensor.initContiguous(t_dp_full.mtlBuf(), row_i * HC_N * N_DOWN * 4, @ptrCast(b_dp.bytes().?.ptr + row_i * HC_N * N_DOWN * 4), &.{ 1, HC_N, N_DOWN }, .float32);
            t_dp_r.owner = t_dp_full.owner;
            var t_ip_r = try qs.Tensor.initContiguous(t_ip_full.mtlBuf(), row_i * HC_N * HC_N * 4, @ptrCast(b_ip.bytes().?.ptr + row_i * HC_N * HC_N * 4), &.{ 1, HC_N, HC_N }, .float32);
            t_ip_r.owner = t_ip_full.owner;
            var t_n4_r = try qs.Tensor.initContiguous(t_n4_full.mtlBuf(), row_i * K_DIM * 2, @ptrCast(b_n4.bytes().?.ptr + row_i * K_DIM * 2), &.{ 1, 1, HC_N, HIDDEN }, .bfloat16);
            t_n4_r.owner = t_n4_full.owner;
            var cb = try ctx.beginCommandBuffer(true);
            defer cb.release();
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .down_part = t_dp_r,
                .up_w = try b_up_w.asTensor(&.{ K_DIM, @intCast(w_cols) }, .uint8),
                .up_ms = try b_up_ms.asTensor(&.{ K_DIM, @intCast(ms_cols) }, .uint8),
                .up_s = try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32),
                .n4 = t_n4_r,
                .inj_part = t_ip_r,
                .mixed = try b_mix_got.asTensor(&.{ 1, 1, HIDDEN }, .bfloat16),
                .inj = try b_inj_got.asTensor(&.{ 1, 1, HC_N, 1 }, .bfloat16),
            });
            enc.end();
            _ = try cb.commitAndWait();
            @memcpy(mix_m1_all[row_i * HIDDEN * 2 .. (row_i + 1) * HIDDEN * 2], b_mix_got.bytes().?[0 .. HIDDEN * 2]);
            @memcpy(inj_m1_all[row_i * HC_N * 2 .. (row_i + 1) * HC_N * 2], b_inj_got.bytes().?[0 .. HC_N * 2]);
        }
        for ([_]u32{ 9, 16 }) |m_nat| {
            const m_i: i32 = @intCast(m_nat);
            const m_u: usize = @intCast(m_nat);
            @memset(b_mix_got.bytes().?, 0xD4);
            @memset(b_inj_got.bytes().?, 0xD4);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const r_nat = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .down_part = try b_dp.asTensor(&.{ m_i, HC_N, N_DOWN }, .float32),
                .up_w = try b_up_w.asTensor(&.{ K_DIM, @intCast(w_cols) }, .uint8),
                .up_ms = try b_up_ms.asTensor(&.{ K_DIM, @intCast(ms_cols) }, .uint8),
                .up_s = try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32),
                .n4 = try b_n4.asTensor(&.{ 1, m_i, HC_N, HIDDEN }, .bfloat16),
                .inj_part = try b_ip.asTensor(&.{ m_i, HC_N, HC_N }, .float32),
                .mixed = try b_mix_got.asTensor(&.{ 1, m_i, HIDDEN }, .bfloat16),
                .inj = try b_inj_got.asTensor(&.{ 1, m_i, HC_N, 1 }, .bfloat16),
            });
            enc.end();
            _ = try cb.commitAndWait();
            const max_k = hc.hc_unified.l2MaxKernelRows(quant);
            const last_slice_m: u32 = if (m_nat <= max_k) m_nat else ((m_nat - 1) % hc.hc_unified.MAX_KERNEL_M_ROWS) + 1;
            const pol = try hc.hc_unified.l2Policy(quant, last_slice_m);
            try std.testing.expectEqual(pol.grid, r_nat.grid);
            try std.testing.expectEqual(pol.tg, r_nat.tg);
            try std.testing.expectEqualSlices(u8, mix_m1_all[0 .. m_u * HIDDEN * 2], b_mix_got.bytes().?[0 .. m_u * HIDDEN * 2]);
            try std.testing.expectEqualSlices(u8, inj_m1_all[0 .. m_u * HC_N * 2], b_inj_got.bytes().?[0 .. m_u * HC_N * 2]);
        }
        try std.testing.expectEqual(compiles_after_prewarm, ctx.dev.runtimeCompileCount());
    }

    // Live GPU shader mutant on L2 HINT6v2: swapping standard `h * TNX_HC_HIDDEN + j` -> JHS `(j << 2) + h` MUST fail!
    {
        const w_cols: usize = HintFmt.hint6v2_s16d16.weightBytesPerRow(N_DOWN);
        const ms_cols: usize = HintFmt.hint6v2_s16d16.msLastDim(N_DOWN);
        var b_uw = try ctx.allocBuffer(K_DIM * w_cols);
        defer b_uw.deinit();
        var b_ums = try ctx.allocBuffer(K_DIM * ms_cols);
        defer b_ums.deinit();
        oracle.fillAndDecodeRowMajor(.hint6v2_s16d16, b_uw.bytes().?, b_ums.bytes().?, K_DIM, N_DOWN, tmp_std_i8, 0x8801);

        var mut_cache = qs.PipelineCache.init(a);
        defer mut_cache.deinit();
        _ = try hc.prewarmHcL2UnifiedFc(ctx.dev, &mut_cache, .hint6v2, false, 1);
        const b_l2_h6 = for (hc.hc_unified.L2_TABLE) |r| {
            if (r.quant == .hint6v2 and !r.with_inj) break r.bundle;
        } else return error.BundleNotFound;
        try mutateCachedPsoInPlace(a, ctx.dev, &mut_cache, b_l2_h6, "const uint wrow = h * uint(TNX_HC_HIDDEN) + j;", "const uint wrow = (j << 2u) + h;");

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
            .quant = .hint6v2,
            .down_part = try b_dp.asTensor(&.{ 1, HC_N, N_DOWN }, .float32),
            .up_w = try b_uw.asTensor(&.{ K_DIM, @intCast(w_cols) }, .uint8),
            .up_ms = try b_ums.asTensor(&.{ K_DIM, @intCast(ms_cols) }, .uint8),
            .up_s = try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32),
            .n4 = try b_n4.asTensor(&.{ 1, 1, HC_N, HIDDEN }, .bfloat16),
            .mixed = try b_mix_ref.asTensor(&.{ 1, 1, HIDDEN }, .bfloat16),
        });
        _ = try hc.encodeHcL2Unified(ctx.dev, &mut_cache, &enc, .{
            .quant = .hint6v2,
            .down_part = try b_dp.asTensor(&.{ 1, HC_N, N_DOWN }, .float32),
            .up_w = try b_uw.asTensor(&.{ K_DIM, @intCast(w_cols) }, .uint8),
            .up_ms = try b_ums.asTensor(&.{ K_DIM, @intCast(ms_cols) }, .uint8),
            .up_s = try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32),
            .n4 = try b_n4.asTensor(&.{ 1, 1, HC_N, HIDDEN }, .bfloat16),
            .mixed = try b_mix_got.asTensor(&.{ 1, 1, HIDDEN }, .bfloat16),
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expect(!std.mem.eql(u8, b_mix_ref.bytes().?[0 .. HIDDEN * 2], b_mix_got.bytes().?[0 .. HIDDEN * 2]));
    }
}

// =============================================================================
// 3. S2: Order-Sensitive Canceling-Sum Reduction-Order Proof (L1 + L2, HINT4/5/6v2)
// =============================================================================

test "hint trunk hc parity: canceling-sum reduction-order 0-ULP proof across HINT4/5/6v2 (L1 + L2, M=1,4,8,16)" {
    const a = std.testing.allocator;
    var ctx = try qs.Context.init(a);
    defer ctx.deinit();

    const max_m: usize = 16;
    var b_h_in = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_h_in.deinit();
    var b_norm_w = try ctx.allocBuffer(K_DIM * 2);
    defer b_norm_w.deinit();
    var b_inj_w = try ctx.allocBuffer(K_DIM * HC_N * 2);
    defer b_inj_w.deinit();
    var b_prev_out = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_prev_out.deinit();
    var b_prev_inj = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_prev_inj.deinit();

    var b_down_i8 = try ctx.allocBuffer(N_DOWN * K_DIM);
    defer b_down_i8.deinit();
    var b_down_s = try ctx.allocBuffer((K_DIM / 256) * N_DOWN * 4);
    defer b_down_s.deinit();
    var b_up_i8_jhs = try ctx.allocBuffer(K_DIM * N_DOWN);
    defer b_up_i8_jhs.deinit();
    var b_up_s_std = try ctx.allocBuffer(K_DIM * 4);
    defer b_up_s_std.deinit();
    var b_up_s_jhs = try ctx.allocBuffer(K_DIM * 4);
    defer b_up_s_jhs.deinit();

    var b_hn_ref = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_hn_ref.deinit();
    var b_n4_ref = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_n4_ref.deinit();
    var b_dp_ref = try ctx.allocBuffer(max_m * HC_N * N_DOWN * 4);
    defer b_dp_ref.deinit();
    var b_ip_ref = try ctx.allocBuffer(max_m * HC_N * HC_N * 4);
    defer b_ip_ref.deinit();
    var b_mx_ref = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_mx_ref.deinit();
    var b_ij_ref = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_ij_ref.deinit();

    var b_hn_got = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_hn_got.deinit();
    var b_n4_got = try ctx.allocBuffer(max_m * K_DIM * 2);
    defer b_n4_got.deinit();
    var b_dp_got = try ctx.allocBuffer(max_m * HC_N * N_DOWN * 4);
    defer b_dp_got.deinit();
    var b_ip_got = try ctx.allocBuffer(max_m * HC_N * HC_N * 4);
    defer b_ip_got.deinit();
    var b_mx_got = try ctx.allocBuffer(max_m * HIDDEN * 2);
    defer b_mx_got.deinit();
    var b_ij_got = try ctx.allocBuffer(max_m * HC_N * 2);
    defer b_ij_got.deinit();

    // Exact canceling-sum activation pattern matching `gpu_hc_unified_parity_gate.zig:1325-1400`.
    const h_in_sl = b_h_in.sliceAs(u16, max_m * K_DIM).?;
    const po_sl = b_prev_out.sliceAs(u16, max_m * HIDDEN).?;
    const pi_sl = b_prev_inj.sliceAs(u16, max_m * HC_N).?;
    for (0..max_m) |row| {
        const row_f: f32 = @floatFromInt(row + 1);
        var st: u64 = 0xCACC_0001 +% @as(u64, @intCast(row));
        for (0..HC_N) |s| {
            const s_sign: f32 = if ((s & 1) == 0) 1.0 else -1.0;
            for (0..HIDDEN) |j| {
                const pair_sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
                const blk_sign: f32 = if (((j >> 8) & 1) == 0) 1.0 else -1.0;
                const resid: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0 - 0.5) * 0.0625;
                h_in_sl[(row * HC_N + s) * HIDDEN + j] = qs.f32ToBf16(s_sign * pair_sign * blk_sign * (32.0 + 0.5 * row_f) + resid);
            }
        }
        for (0..HIDDEN) |j| {
            const sign: f32 = if ((j & 1) == 0) 1.0 else -1.0;
            const resid: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0 - 0.5) * 0.03125;
            po_sl[row * HIDDEN + j] = qs.f32ToBf16(sign * 16.0 + resid);
        }
        for (0..HC_N) |s| {
            const sign: f32 = if ((s & 1) == 0) 1.0 else -1.0;
            pi_sl[row * HC_N + s] = qs.f32ToBf16(sign * (1.0 + 0.0625 * row_f));
        }
    }
    {
        var st: u64 = 0xCACC_0003;
        for (b_norm_w.sliceAs(u16, K_DIM).?, 0..) |*dst, i| {
            const sign: f32 = if (((i >> 4) & 1) == 0) 1.0 else -1.0;
            const jit: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0x3F)) / 64.0 - 0.5) * 0.0625;
            dst.* = qs.f32ToBf16(sign * 1.0 + jit);
        }
        for (b_inj_w.sliceAs(u16, K_DIM * HC_N).?, 0..) |*dst, idx| {
            const ksign: f32 = if (((idx / HC_N) & 1) == 0) 1.0 else -1.0;
            const resid: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0 - 0.5) * 0.004;
            dst.* = qs.f32ToBf16(ksign * 0.25 + resid);
        }
        const ds_sl = b_down_s.sliceAs(f32, (K_DIM / 256) * N_DOWN).?;
        for (0..(K_DIM / 256)) |blk| {
            const bsign: f32 = if ((blk & 1) == 0) 1.0 else -1.0;
            for (0..N_DOWN) |n| {
                const jit: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0 - 0.5) * 0.0002;
                ds_sl[blk * N_DOWN + n] = bsign * 0.004 + jit;
            }
        }
        const us_std = b_up_s_std.sliceAs(f32, K_DIM).?;
        const us_jhs = b_up_s_jhs.sliceAs(f32, K_DIM).?;
        for (0..HC_N) |h| {
            const base_s: f32 = if ((h & 1) == 0) 0.01 else -0.01;
            for (0..HIDDEN) |j| {
                const jit: f32 = (@as(f32, @floatFromInt(splitmix64(&st) & 0xFF)) / 256.0 - 0.5) * 0.001;
                const v = base_s + jit;
                us_std[h * HIDDEN + j] = v;
                us_jhs[j * HC_N + h] = v;
            }
        }
    }

    const tmp_std_i8 = try a.alloc(i8, K_DIM * N_DOWN);
    defer a.free(tmp_std_i8);
    const t_norm_w = try b_norm_w.asTensor(&.{ HC_N, HIDDEN }, .bfloat16);
    const t_inj_w = try b_inj_w.asTensor(&.{ K_DIM, HC_N }, .bfloat16);
    const t_down_i8 = try b_down_i8.asTensor(&.{ N_DOWN, K_DIM }, .int8);
    const t_down_s = try b_down_s.asTensor(&.{ K_DIM / 256, N_DOWN }, .float32);
    const t_up_i8_jhs = try b_up_i8_jhs.asTensor(&.{ HIDDEN, HC_N, N_DOWN }, .int8);
    const t_up_s_jhs = try b_up_s_jhs.asTensor(&.{ HIDDEN, HC_N }, .float32);

    for (ALL_HINT_HC) |quant| {
        const fmt = hc.hc_unified.hintFormatFor(quant).?;
        const dw_cols: usize = fmt.weightBytesPerRow(K_DIM);
        const dms_cols: usize = fmt.msLastDim(K_DIM);
        const uw_cols: usize = fmt.weightBytesPerRow(N_DOWN);
        const ums_cols: usize = fmt.msLastDim(N_DOWN);

        var b_dw = try ctx.allocBuffer(N_DOWN * dw_cols);
        defer b_dw.deinit();
        var b_dms = try ctx.allocBuffer(N_DOWN * dms_cols);
        defer b_dms.deinit();
        var b_uw = try ctx.allocBuffer(K_DIM * uw_cols);
        defer b_uw.deinit();
        var b_ums = try ctx.allocBuffer(K_DIM * ums_cols);
        defer b_ums.deinit();

        // Uniform constant non-zero weights so opposite-sign +/-32 carriers & alternating scales genuinely cancel!
        _ = oracle.fillUniformNonZeroRowMajor(fmt, b_dw.bytes().?, b_dms.bytes().?, N_DOWN, K_DIM, b_down_i8.sliceAs(i8, N_DOWN * K_DIM).?);
        _ = oracle.fillUniformNonZeroRowMajor(fmt, b_uw.bytes().?, b_ums.bytes().?, K_DIM, N_DOWN, tmp_std_i8);
        const dst_jhs = b_up_i8_jhs.sliceAs(i8, K_DIM * N_DOWN).?;
        for (0..HC_N) |h| {
            for (0..HIDDEN) |j| {
                @memcpy(dst_jhs[(j * HC_N + h) * N_DOWN ..][0..N_DOWN], tmp_std_i8[(h * HIDDEN + j) * N_DOWN ..][0..N_DOWN]);
            }
        }

        const t_dw = try b_dw.asTensor(&.{ N_DOWN, @intCast(dw_cols) }, .uint8);
        const t_dms = try b_dms.asTensor(&.{ N_DOWN, @intCast(dms_cols) }, .uint8);
        const t_uw = try b_uw.asTensor(&.{ K_DIM, @intCast(uw_cols) }, .uint8);
        const t_ums = try b_ums.asTensor(&.{ K_DIM, @intCast(ums_cols) }, .uint8);
        const t_us_std = try b_up_s_std.asTensor(&.{ 1, K_DIM }, .float32);

        for ([_]u32{ 1, 4, 8, 16 }) |m_u| {
            const m: i32 = @intCast(m_u);
            @memset(b_hn_ref.bytes().?, 0x5A);
            @memset(b_n4_ref.bytes().?, 0x5A);
            @memset(b_dp_ref.bytes().?, 0x5A);
            @memset(b_ip_ref.bytes().?, 0x5A);
            @memset(b_mx_ref.bytes().?, 0x5A);
            @memset(b_ij_ref.bytes().?, 0x5A);
            @memset(b_hn_got.bytes().?, 0xA5);
            @memset(b_n4_got.bytes().?, 0xA5);
            @memset(b_dp_got.bytes().?, 0xA5);
            @memset(b_ip_got.bytes().?, 0xA5);
            @memset(b_mx_got.bytes().?, 0xA5);
            @memset(b_ij_got.bytes().?, 0xA5);

            const t_h_in = try b_h_in.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
            const t_po = try b_prev_out.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
            const t_pi = try b_prev_inj.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);
            const t_hn_ref = try b_hn_ref.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
            const t_n4_ref = try b_n4_ref.asTensor(&.{ 1, m, HC_N, HIDDEN }, .bfloat16);
            const t_dp_ref = try b_dp_ref.asTensor(&.{ m, HC_N, N_DOWN }, .float32);
            const t_ip_ref = try b_ip_ref.asTensor(&.{ m, HC_N, HC_N }, .float32);
            const t_mx_ref = try b_mx_ref.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
            const t_ij_ref = try b_ij_ref.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);
            const t_hn_got = try b_hn_got.asTensor(&.{ 1, m, K_DIM }, .bfloat16);
            const t_n4_got = try b_n4_got.asTensor(&.{ 1, m, HC_N, HIDDEN }, .bfloat16);
            const t_dp_got = try b_dp_got.asTensor(&.{ m, HC_N, N_DOWN }, .float32);
            const t_ip_got = try b_ip_got.asTensor(&.{ m, HC_N, HC_N }, .float32);
            const t_mx_got = try b_mx_got.asTensor(&.{ 1, m, HIDDEN }, .bfloat16);
            const t_ij_got = try b_ij_got.asTensor(&.{ 1, m, HC_N, 1 }, .bfloat16);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = .hint8,
                .h_in = t_h_in,
                .norm_w = t_norm_w,
                .down_w = t_down_i8,
                .down_s = t_down_s,
                .inj_w = t_inj_w,
                .prev_out = t_po,
                .prev_inj = t_pi,
                .h_next = t_hn_ref,
                .n4_out = t_n4_ref,
                .down_part = t_dp_ref,
                .inj_part = t_ip_ref,
            });
            _ = try hc.encodeHcL1Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .h_in = t_h_in,
                .norm_w = t_norm_w,
                .down_w = t_dw,
                .down_ms = t_dms,
                .down_s = t_down_s,
                .inj_w = t_inj_w,
                .prev_out = t_po,
                .prev_inj = t_pi,
                .h_next = t_hn_got,
                .n4_out = t_n4_got,
                .down_part = t_dp_got,
                .inj_part = t_ip_got,
            });
            enc.memoryBarrierBuffers();
            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = .hint8,
                .down_part = t_dp_ref,
                .up_w = t_up_i8_jhs,
                .up_s = t_up_s_jhs,
                .n4 = t_n4_ref,
                .inj_part = t_ip_ref,
                .mixed = t_mx_ref,
                .inj = t_ij_ref,
            });
            _ = try hc.encodeHcL2Unified(ctx.dev, &ctx.pipelines, &enc, .{
                .quant = quant,
                .down_part = t_dp_got,
                .up_w = t_uw,
                .up_ms = t_ums,
                .up_s = t_us_std,
                .n4 = t_n4_got,
                .inj_part = t_ip_got,
                .mixed = t_mx_got,
                .inj = t_ij_got,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqualSlices(u8, t_hn_ref.hostSlice(u8).?, t_hn_got.hostSlice(u8).?);
            try std.testing.expectEqualSlices(u8, t_n4_ref.hostSlice(u8).?, t_n4_got.hostSlice(u8).?);
            try std.testing.expectEqualSlices(u8, t_dp_ref.hostSlice(u8).?, t_dp_got.hostSlice(u8).?);
            try std.testing.expectEqualSlices(u8, t_ip_ref.hostSlice(u8).?, t_ip_got.hostSlice(u8).?);
            try std.testing.expectEqualSlices(u8, t_mx_ref.hostSlice(u8).?, t_mx_got.hostSlice(u8).?);
            try std.testing.expectEqualSlices(u8, t_ij_ref.hostSlice(u8).?, t_ij_got.hostSlice(u8).?);
        }
    }
}
