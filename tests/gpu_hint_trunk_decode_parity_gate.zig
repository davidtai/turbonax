// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Exhaustive `#301` Level Pin, Signed-Zero, Order-Sensitive Cancelling-Sum,
//! Prewarm (`rt_jit == 0`), and Live-Mutant Gate for 2D Trunk HINT4v2 / HINT5v2 / HINT6v2 Decode:
//!   1. `NaxInt8GemvCore` (`M = 1..16` BF16 + `lm_head` `fast1`/`nsg4` BF16 & F32, FC & runtime)
//!   2. Q2-G64 LM-Head (`Hint8ToQ2G64Core` quantizer + `Q2Top32RerankBlkCore` LSE/NoLSE F16/BF16 + non-finite)
//!   3. `MoeUnifiedDecodeS1/S1Router/S2` + Verify (`M = 1..16`) `SharedDecoder` on the served
//!      `(H4, H6)` (`HINT6-E4-P4`) and `(H3, H5)` (`HINT5-E3-P4`) pairs.
//!
//! All weights use locked row-major `[N, K/16]` `uint8` `m_scales`, `b256-plane` packed weights
//! (`[N, K*B/8]`), and `[K/256, N]` `f32` `w_s`. Every GPU output is checked bit-for-bit (0-ULP)
//! against served `HINT8` kernels fed `#301`-decoded `int8` weights.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const disp = nax_int8.dispatch;
const q2 = nax_int8.q2_lm_head;
const moe_u = nax_int8.moe_unified;
const harness = @import("gpu_gate_harness.zig");
const oracle = @import("hint_v2_test_oracle.zig");

const HintPromptFormat = nax_int8.HintPromptFormat;
const f32ToBf16Bits = harness.f32ToBf16Bits;

fn fillBf16(sl: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = f32ToBf16Bits((rnd.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF16(sl: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: f16 = @floatCast((rnd.float(f32) * 2.0 - 1.0) * scale);
        x.* = @bitCast(v);
    }
}

fn fillF32Pos(sl: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = lo + rnd.float(f32) * (hi - lo);
}

fn fillF32Signed(sl: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
}

fn fillTopkInds(sl: []u32, m_rows: usize, e_dim: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..m_rows) |m| {
        for (0..8) |slot| {
            var chosen = rnd.uintLessThan(u32, e_dim);
            while (true) {
                var dup = false;
                for (0..slot) |prev| {
                    if (sl[m * 8 + prev] == chosen) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
                chosen = (chosen + 1) % e_dim;
            }
            sl[m * 8 + slot] = chosen;
        }
    }
}

fn fillNormalizedScores(sl: []u16, m_rows: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..m_rows) |m| {
        var raw: [8]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..8) |s| {
            raw[s] = 0.05 + rnd.float(f32);
            sum += raw[s];
        }
        for (0..8) |s| sl[m * 8 + s] = f32ToBf16Bits(raw[s] / sum);
    }
}

fn expectBytesEqual(a: []const u8, b: []const u8) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |x, y, i| {
        if (x != y) {
            std.debug.print("[TRUNK-PARITY] first byte mismatch at {d}: got 0x{x:0>2}, want 0x{x:0>2}\n", .{ i, x, y });
            return error.ParityMismatch;
        }
    }
}

fn expectU16BitsEqual(a: []const u16, b: []const u16) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |x, y, i| {
        if (x != y) {
            std.debug.print("[TRUNK-PARITY] first u16 mismatch at {d}: got 0x{x:0>4}, want 0x{x:0>4}\n", .{ i, x, y });
            return error.ParityMismatch;
        }
    }
}

fn expectF32BitsEqual(a: []const f32, b: []const f32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |x, y, i| {
        const xb: u32 = @bitCast(x);
        const yb: u32 = @bitCast(y);
        if (xb != yb) {
            std.debug.print("[TRUNK-PARITY] first f32 mismatch at {d}: got 0x{x:0>8} ({d}), want 0x{x:0>8} ({d})\n", .{ i, xb, x, yb, y });
            return error.ParityMismatch;
        }
    }
}

fn expectI32Equal(a: []const i32, b: []const i32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |x, y, i| {
        if (x != y) {
            std.debug.print("[TRUNK-PARITY] first i32 mismatch at {d}: got {d}, want {d}\n", .{ i, x, y });
            return error.ParityMismatch;
        }
    }
}

fn expectU32Equal(a: []const u32, b: []const u32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b, 0..) |x, y, i| {
        if (x != y) {
            std.debug.print("[TRUNK-PARITY] first u32 mismatch at {d}: got {d}, want {d}\n", .{ i, x, y });
            return error.ParityMismatch;
        }
    }
}

fn patchMslUnique(
    allocator: std.mem.Allocator,
    src: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleNotFound;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleAmbiguous;
    return std.mem.replaceOwned(u8, allocator, src, needle, replacement);
}

/// Replaces the cached PSO matching `bundle.fn_name_z` inside a private `PipelineCache`
/// with a patched mutant while preserving its exact `FnConstants` and `verify_name`.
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
// 1. Host `#301` Golden SHA-256 + Independent f64 `table()` + Signed-Zero Pin
// =============================================================================

test "hint trunk decode parity: #301 golden SHA-256 + f64 table() + f32 FMA + signed-zero counts" {
    try oracle.verifySha256Hex(oracle.DECODER_301_HINT4_BYTES, oracle.DECODER_301_HINT4_SHA256);
    try oracle.verifySha256Hex(oracle.DECODER_301_HINT5_BYTES, oracle.DECODER_301_HINT5_SHA256);
    try oracle.verifySha256Hex(oracle.DECODER_301_HINT6_BYTES, oracle.DECODER_301_HINT6_SHA256);

    for (oracle.WIDTH_SPECS) |sp| {
        const nc = oracle.numCodes(sp.fmt);
        const half_nc = nc / 2;
        var neg_zero_cnt: usize = 0;
        for (0..256) |sel| {
            const s: f32 = @as(f32, @floatFromInt((sel & 0xF) + sp.b_off)) * sp.k_scale;
            const d: f32 = @mulAdd(f32, @floatFromInt(sel >> 4), 2.0 * sp.k_shift, -15.0 * sp.k_shift);
            for (0..nc) |code| {
                const f64_lvl = try oracle.cpuHalfBitsShiftTableF64(sp.bits, sp.step, sp.off, sp.b_off, sp.dm_bp, sel, code);
                const want_i8 = oracle.cpuHintLevelI8(sp.fmt, sel, code);
                try std.testing.expectEqual(f64_lvl, want_i8);

                const mag: u16 = @intCast(code & (half_nc - 1));
                const sign_bit: u16 = if ((code & half_nc) != 0) 0x8000 else 0;
                const h: f32 = @floatCast(@as(f16, @bitCast((mag * sp.step + sp.off) | sign_bit)));
                const raw: f32 = @round(@mulAdd(f32, h, s, d));
                if (@as(u32, @bitCast(raw)) == 0x8000_0000) neg_zero_cnt += 1;
                const canon: f32 = raw + 0.0;
                const want_f32: f32 = @floatFromInt(want_i8);
                try std.testing.expectEqual(@as(u32, @bitCast(want_f32)), @as(u32, @bitCast(canon)));
            }
        }
        try std.testing.expectEqual(sp.expected_neg_zeros, neg_zero_cnt);
    }
}

// =============================================================================
// 2. NaxInt8GemvCore: Exhaustive `(sel, code)` Pin Across Lanes 0..15 + `-0.0` + Mutant
// =============================================================================

test "hint trunk decode parity: NaxInt8GemvCore exhaustive (sel, code) level pin + lanes 0..15 + -0.0 + live mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ms_cols: usize = k_dim / 16;

    for (oracle.ALL_TRUNK_FMTS) |fmt| {
        try arena.reset();
        const nc = oracle.numCodes(fmt);
        const n_pairs: usize = 256 * nc; // 4096 / 8192 / 16384
        const row_b: usize = fmt.weightBytesPerRow(k_dim);

        const x_in = try arena.allocTensor(&.{ 1, @intCast(k_dim) }, .bfloat16);
        const w_q = try arena.allocTensor(&.{ @intCast(n_pairs), @intCast(row_b) }, .uint8);
        const w_ms = try arena.allocTensor(&.{ @intCast(n_pairs), @intCast(ms_cols) }, .uint8);
        const w_s = try arena.allocTensor(&.{ 1, @intCast(n_pairs) }, .float32);
        const y_out = try arena.allocTensor(&.{ 1, @intCast(n_pairs) }, .bfloat16);

        const x_sl = x_in.hostSlice(u16).?;
        const wq_sl = w_q.hostSlice(u8).?;
        const ms_sl = w_ms.hostSlice(u8).?;
        const ws_sl = w_s.hostSlice(f32).?;
        @memset(wq_sl, 0);
        @memset(ms_sl, 0);
        for (ws_sl) |*v| v.* = 1.0;

        // Pass 1: all `256 * nc` `(sel, code)` pairs at `k = 0` (`x_in[0] = 1.0`) — pins every
        // level and every `-0.0`-producing pair (output MUST be `+0.0` `0x0000`, never `0x8000`).
        @memset(wq_sl, 0);
        @memset(ms_sl, 0);
        for (0..256) |sel| {
            for (0..nc) |code| {
                const r = sel * nc + code;
                ms_sl[r * ms_cols + 0] = @intCast(sel);
                oracle.writePackedCode(fmt, wq_sl[r * row_b ..][0..row_b], 0, @intCast(code));
            }
        }
        @memset(x_sl, 0);
        x_sl[0] = f32ToBf16Bits(1.0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .format = fmt,
                .x_in = x_in,
                .w_q = w_q,
                .w_ms = w_ms,
                .w_s = w_s,
                .y_out = y_out,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const y_sl = y_out.hostSlice(u16).?;
        for (0..256) |sel| {
            for (0..nc) |code| {
                const r = sel * nc + code;
                const want_i8 = oracle.cpuHintLevelI8(fmt, sel, code);
                const want_bits = f32ToBf16Bits(@floatFromInt(want_i8));
                if (y_sl[r] != want_bits) {
                    std.debug.print(
                        "[GEMV-PIN {s}] sel={d} code={d}: got 0x{x:0>4}, want 0x{x:0>4} (i8={d})\n",
                        .{ @tagName(fmt), sel, code, y_sl[r], want_bits, want_i8 },
                    );
                    return error.ParityMismatch;
                }
            }
        }

        // Pass 2: verify ALL 16 lanes `l = 0..15` inside sub-group `sub = 5` (exercises all hi-plane
        // bit/byte positions in `HalfBitsPlaneDecode<{4,5,6}u>`).
        for (0..16) |l| {
            @memset(wq_sl, 0);
            @memset(ms_sl, 0);
            const sub: usize = 5;
            const k_pos: usize = sub * 16 + l;
            for (0..256) |sel| {
                const code = (sel + l * 7) & (nc - 1);
                ms_sl[sel * ms_cols + sub] = @intCast(sel);
                oracle.writePackedCode(fmt, wq_sl[sel * row_b ..][0..row_b], k_pos, @intCast(code));
            }
            @memset(x_sl, 0);
            x_sl[k_pos] = f32ToBf16Bits(1.0);
            // Slice to 256 rows for fast per-lane check.
            const wq_256 = try w_q.sliceDim0(0, 256);
            const ms_256 = try w_ms.sliceDim0(0, 256);
            const ws_256 = try qs.Tensor.initContiguous(w_s.mtlBuf(), w_s.byteOffset(), w_s.hostPtr(), &.{ 1, 256 }, .float32);
            const y_256 = try qs.Tensor.initContiguous(y_out.mtlBuf(), y_out.byteOffset(), y_out.hostPtr(), &.{ 1, 256 }, .bfloat16);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{
                .format = fmt,
                .x_in = x_in,
                .w_q = wq_256,
                .w_ms = ms_256,
                .w_s = ws_256,
                .y_out = y_256,
            });
            enc.end();
            _ = try cb.commitAndWait();
            for (0..256) |sel| {
                const code = (sel + l * 7) & (nc - 1);
                const want_bits = f32ToBf16Bits(@floatFromInt(oracle.cpuHintLevelI8(fmt, sel, code)));
                try std.testing.expectEqual(want_bits, y_sl[sel]);
            }
        }
    }

    // Live 1-level mutant on `Hint4v2GemvWeightLoader` (`kScale` perturbed -> MUST fail parity).
    {
        try arena.reset();
        const fmt: HintPromptFormat = .hint4v2_s16d16;
        const row_b: usize = fmt.weightBytesPerRow(k_dim);
        const x_in = try arena.allocTensor(&.{ 1, @intCast(k_dim) }, .bfloat16);
        const w_q = try arena.allocTensor(&.{ 256, @intCast(row_b) }, .uint8);
        const w_ms = try arena.allocTensor(&.{ 256, @intCast(ms_cols) }, .uint8);
        const w_s = try arena.allocTensor(&.{ 1, 256 }, .float32);
        const y_good = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ 1, 256 }, .bfloat16);
        @memset(x_in.hostSlice(u16).?, 0);
        x_in.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
        @memset(w_q.hostSlice(u8).?, 0);
        @memset(w_ms.hostSlice(u8).?, 0);
        for (w_s.hostSlice(f32).?) |*v| v.* = 1.0;
        for (0..256) |sel| {
            w_ms.hostSlice(u8).?[sel * ms_cols] = @intCast(sel);
            oracle.writePackedCode(fmt, w_q.hostSlice(u8).?[sel * row_b ..][0..row_b], 0, 7);
        }

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .format = fmt,
            .x_in = x_in,
            .w_q = w_q,
            .w_ms = w_ms,
            .w_s = w_s,
            .y_out = y_good,
        });
        enc.end();
        _ = try cb.commitAndWait();

        var mut_cache = qs.PipelineCache.init(allocator);
        defer mut_cache.deinit();
        const b_h4 = disp.allServedHintGemvBundles()[0]; // m1_bf16 hint4v2
        _ = try mut_cache.getOrCompileBundle(ctx.dev, b_h4);
        try mutateCachedPsoInPlace(
            allocator,
            ctx.dev,
            &mut_cache,
            b_h4,
            "constexpr float kScale = 0x1.0f06b0p+14f;",
            "constexpr float kScale = 0x1.0f06b0p+14f * 1.05f;",
        );
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        _ = try disp.encodeHintGemv(ctx.dev, &mut_cache, &enc2, .{
            .format = fmt,
            .x_in = x_in,
            .w_q = w_q,
            .w_ms = w_ms,
            .w_s = w_s,
            .y_out = y_mut,
        });
        enc2.end();
        _ = try cb2.commitAndWait();

        var diffs: usize = 0;
        for (y_good.hostSlice(u16).?, y_mut.hostSlice(u16).?) |g, m| {
            if (g != m) diffs += 1;
        }
        try std.testing.expect(diffs > 0);
    }
}

// =============================================================================
// 3. NaxInt8GemvCore: 0-ULP vs HINT8 and vs single rows across M=1..16 BF16, LM-Head fast1/nsg4,
//    FC Prewarm (`rt_jit == 0`), and `±2^20` Order-Sensitive Cancelling Sum
// =============================================================================

test "hint trunk decode parity: NaxInt8GemvCore 0-ULP vs HINT8 (M=1..16 BF16, LM-head BF16/F32, FC rt_jit==0, 2^20 cancel)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Part A: Medium-N (`N=384, K=2048` + tail `N=259, K=512` + `N=128, K=4096`) across ALL M=1..16 BF16 + FC prewarm.
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const Shape = struct { n: u32, k: u32 };
        const shapes = [_]Shape{
            .{ .n = 384, .k = 2048 },
            .{ .n = 259, .k = 512 },
            .{ .n = 128, .k = 4096 },
        };

        for (oracle.ALL_TRUNK_FMTS, 0..) |fmt, fi| {
            for (shapes, 0..) |sh, si| {
                try arena.reset();
                const row_b: usize = fmt.weightBytesPerRow(sh.k);
                const ms_c: usize = fmt.msLastDim(sh.k);
                const nb: usize = sh.k / 256;

                const x_all = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(sh.k) }, .bfloat16);
                const w_q_h = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(row_b) }, .uint8);
                const w_ms = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(ms_c) }, .uint8);
                const w_q_i8 = try arena.allocTensor(&.{ @intCast(sh.n), @intCast(sh.k) }, .int8);
                const w_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(sh.n) }, .float32);
                const y_one = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(sh.n) }, .bfloat16);
                const y_ref = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(sh.n) }, .bfloat16);
                const y_got = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(sh.n) }, .bfloat16);
                const y_fc = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(sh.n) }, .bfloat16);

                const seed = 0x5100_0001 + @as(u64, fi) * 100 + @as(u64, si) * 17;
                fillBf16(x_all.hostSlice(u16).?, seed, 0.75);
                oracle.fillAndDecodeRowMajor(fmt, w_q_h.hostSlice(u8).?, w_ms.hostSlice(u8).?, sh.n, sh.k, w_q_i8.hostSlice(i8).?, seed + 1);
                fillF32Signed(w_s.hostSlice(f32).?, seed + 2, 0.02);

                // Every row alone: the bits that a row must keep in a launch of any size.
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    for (0..disp.MAX_COMPILED_BM) |r| {
                        _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_in = try x_all.sliceDim0(r, 1),
                            .w_q = w_q_i8,
                            .w_s = w_s,
                            .y_out = try y_one.sliceDim0(r, 1),
                        });
                    }
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const m_list: []const u32 = if (si == 0) &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 } else &.{ 1, 4, 8, 12, 13, 16 };
                for (m_list) |m| {
                    const xm = try x_all.sliceDim0(0, m);
                    const yr = try y_ref.sliceDim0(0, m);
                    const yg = try y_got.sliceDim0(0, m);
                    const yf = try y_fc.sliceDim0(0, m);

                    _ = try disp.prewarmHintGemvFc(ctx.dev, &ctx.pipelines, fmt, m, sh.n, sh.k, .bfloat16);

                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = xm,
                        .w_q = w_q_i8,
                        .w_s = w_s,
                        .y_out = yr,
                    });
                    _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x_in = xm,
                        .w_q = w_q_h,
                        .w_ms = w_ms,
                        .w_s = w_s,
                        .y_out = yg,
                    });
                    const c_before_fc = ctx.pipelines.map.count();
                    _ = try disp.encodeHintGemvFc(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x_in = xm,
                        .w_q = w_q_h,
                        .w_ms = w_ms,
                        .w_s = w_s,
                        .y_out = yf,
                    });
                    try std.testing.expectEqual(c_before_fc, ctx.pipelines.map.count());
                    enc.end();
                    _ = try cb.commitAndWait();

                    const n_elems: usize = @as(usize, m) * @as(usize, sh.n);
                    try expectU16BitsEqual(yr.hostSlice(u16).?[0..n_elems], y_one.hostSlice(u16).?[0..n_elems]);
                    try expectU16BitsEqual(yg.hostSlice(u16).?[0..n_elems], yr.hostSlice(u16).?[0..n_elems]);
                    try expectU16BitsEqual(yf.hostSlice(u16).?[0..n_elems], yr.hostSlice(u16).?[0..n_elems]);
                }
            }

            // Order-sensitive `±2^20` cancelling-sum test (`N=64, K=1024, M in {1, 4, 12, 13, 16}`):
            // Uniform constant non-zero weights (`w_const >= 16`, `w_s = 1.0`) so `+2^20` at `lk=0`
            // and `-2^20` at `lk=1` cancel exactly to `0` on the first `simd_shuffle_xor(off=1)` step,
            // preserving the `+1/64` residual at `lk=2` (which would be swallowed if reduction order differed).
            try arena.reset();
            const cn: u32 = 64;
            const ck: u32 = 1024;
            const row_b: usize = fmt.weightBytesPerRow(ck);
            const ms_c: usize = fmt.msLastDim(ck);
            const x_c = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(ck) }, .bfloat16);
            const wq_h = try arena.allocTensor(&.{ @intCast(cn), @intCast(row_b) }, .uint8);
            const ms_h = try arena.allocTensor(&.{ @intCast(cn), @intCast(ms_c) }, .uint8);
            const wq_i8 = try arena.allocTensor(&.{ @intCast(cn), @intCast(ck) }, .int8);
            const ws_c = try arena.allocTensor(&.{ @intCast(ck / 256), @intCast(cn) }, .float32);
            const yr_c = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(cn) }, .bfloat16);
            const yg_c = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(cn) }, .bfloat16);

            const x_sl = x_c.hostSlice(u16).?;
            for (0..disp.MAX_COMPILED_BM) |r| {
                for (0..ck) |k| {
                    const j = k % 256;
                    const v: f32 = if (j == 0)
                        1048576.0
                    else if (j == 16)
                        -1048576.0
                    else if (j == 32)
                        0.015625 * @as(f32, @floatFromInt(r + 1))
                    else
                        0.0;
                    x_sl[r * ck + k] = f32ToBf16Bits(v);
                }
            }
            const w_const = oracle.fillUniformNonZeroRowMajor(fmt, wq_h.hostSlice(u8).?, ms_h.hostSlice(u8).?, cn, ck, wq_i8.hostSlice(i8).?);
            for (ws_c.hostSlice(f32).?) |*v| v.* = 1.0;

            for ([_]u32{ 1, 4, 12, 13, 16 }) |m| {
                const xm = try x_c.sliceDim0(0, m);
                const yr = try yr_c.sliceDim0(0, m);
                const yg = try yg_c.sliceDim0(0, m);
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = xm, .w_q = wq_i8, .w_s = ws_c, .y_out = yr });
                _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{ .format = fmt, .x_in = xm, .w_q = wq_h, .w_ms = ms_h, .w_s = ws_c, .y_out = yg });
                enc.end();
                _ = try cb.commitAndWait();
                try expectU16BitsEqual(yg.hostSlice(u16).?[0 .. m * cn], yr.hostSlice(u16).?[0 .. m * cn]);
                // Verify in every row that the exact residual survived cancellation (4 blocks * w_const * (r+1)/64).
                for (0..m) |r| {
                    const exp_row = f32ToBf16Bits(4.0 * @as(f32, @floatFromInt(w_const)) * 0.015625 * @as(f32, @floatFromInt(r + 1)));
                    try std.testing.expectEqual(exp_row, yg.hostSlice(u16).?[r * cn]);
                }
            }
        }
    }

    // Part B: Large-N LM-head (`N = 248320, K = 2048`): `fast1` (`M = 1, 4` BF16; `M = 1, 6` F32)
    // and `nsg4` (`M = 7, 9, 12, 13, 16` BF16; `M = 8` F32) 0-ULP bit-for-bit vs served `encodeGemv`.
    {
        const lm_n: u32 = 248320;
        const lm_k: u32 = 2048;
        const nb: u32 = lm_k / 256;
        // ~1.05 GiB scoped arena, freed immediately on scope exit.
        var arena = try ctx.createArena(1152 * 1024 * 1024);
        defer arena.deinit();

        for (oracle.ALL_TRUNK_FMTS, 0..) |fmt, fi| {
            try arena.reset();
            const row_b: usize = fmt.weightBytesPerRow(lm_k);
            const ms_c: usize = fmt.msLastDim(lm_k);

            const x_all = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(lm_k) }, .bfloat16);
            const w_q_h = try arena.allocTensor(&.{ @intCast(lm_n), @intCast(row_b) }, .uint8);
            const w_ms = try arena.allocTensor(&.{ @intCast(lm_n), @intCast(ms_c) }, .uint8);
            const w_q_i8 = try arena.allocTensor(&.{ @intCast(lm_n), @intCast(lm_k) }, .int8);
            const w_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(lm_n) }, .float32);
            const y_bf_ref = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(lm_n) }, .bfloat16);
            const y_bf_got = try arena.allocTensor(&.{ disp.MAX_COMPILED_BM, @intCast(lm_n) }, .bfloat16);
            const y_f32_ref = try arena.allocTensor(&.{ 8, @intCast(lm_n) }, .float32);
            const y_f32_got = try arena.allocTensor(&.{ 8, @intCast(lm_n) }, .float32);

            const seed: u64 = 0x7700_0001 + fi * 13;
            fillBf16(x_all.hostSlice(u16).?, seed, 0.5);
            // Fast deterministic fill across 248320 rows: fill first 1024 rows via PRNG, tile across remaining rows
            // (preserving non-trivial variation across all tiles & tail rows 248304..248319).
            {
                const tile_rows: usize = 1024;
                const w_sl = w_q_h.hostSlice(u8).?;
                const m_sl = w_ms.hostSlice(u8).?;
                const i8_sl = w_q_i8.hostSlice(i8).?;
                oracle.fillAndDecodeRowMajor(fmt, w_sl[0 .. tile_rows * row_b], m_sl[0 .. tile_rows * ms_c], tile_rows, lm_k, i8_sl[0 .. tile_rows * lm_k], seed + 1);
                var r: usize = tile_rows;
                while (r < lm_n) : (r += tile_rows) {
                    const cnt = @min(tile_rows, lm_n - r);
                    @memcpy(w_sl[r * row_b .. (r + cnt) * row_b], w_sl[0 .. cnt * row_b]);
                    @memcpy(m_sl[r * ms_c .. (r + cnt) * ms_c], m_sl[0 .. cnt * ms_c]);
                    @memcpy(i8_sl[r * lm_k .. (r + cnt) * lm_k], i8_sl[0 .. cnt * lm_k]);
                }
            }
            fillF32Signed(w_s.hostSlice(f32).?, seed + 2, 0.015);

            for ([_]u32{ 1, 4, 7, 9, 12, 13, 16 }) |m| {
                const xm = try x_all.sliceDim0(0, m);
                const yr = try y_bf_ref.sliceDim0(0, m);
                const yg = try y_bf_got.sliceDim0(0, m);
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = xm, .w_q = w_q_i8, .w_s = w_s, .y_out = yr });
                _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{ .format = fmt, .x_in = xm, .w_q = w_q_h, .w_ms = w_ms, .w_s = w_s, .y_out = yg });
                enc.end();
                _ = try cb.commitAndWait();
                try expectU16BitsEqual(yg.hostSlice(u16).?[0 .. m * lm_n], yr.hostSlice(u16).?[0 .. m * lm_n]);
            }

            for ([_]u32{ 1, 6, 8 }) |m| {
                const xm = try x_all.sliceDim0(0, m);
                const yr = try y_f32_ref.sliceDim0(0, m);
                const yg = try y_f32_got.sliceDim0(0, m);
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try disp.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{ .x_in = xm, .w_q = w_q_i8, .w_s = w_s, .y_out = yr });
                _ = try disp.encodeHintGemv(ctx.dev, &ctx.pipelines, &enc, .{ .format = fmt, .x_in = xm, .w_q = w_q_h, .w_ms = w_ms, .w_s = w_s, .y_out = yg });
                enc.end();
                _ = try cb.commitAndWait();
                try expectF32BitsEqual(yg.hostSlice(f32).?[0 .. m * lm_n], yr.hostSlice(f32).?[0 .. m * lm_n]);
            }
        }
    }
}

// =============================================================================
// 4. Q2 LM-Head: Quantizer (`Hint8ToQ2G64Core`) + Pass-2 Rerank (`Q2Top32RerankBlkCore`)
//    0-ULP Byte-for-Byte vs HINT8 + Non-Finite Propagation + Live Mutant
// =============================================================================

test "hint trunk decode parity: Q2 LM-head quantizer + Pass-2 rerank 0-ULP vs HINT8 + non-finite + mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(96 * 1024 * 1024);
    defer arena.deinit();

    const vocab: u32 = 1025; // tail rem=1
    const k_dim: u32 = 2048;
    const nb: u32 = k_dim / 256;
    const ng64: u32 = k_dim / 64;
    const m_rows: u32 = 4;
    const num_tgs_sm = q2.numTgsForNaxSmallM(vocab);
    const num_tgs_g1 = q2.numTgsForGemv(vocab);

    const pso_h8_to_q2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.hint8_to_q2_bundle);
    const pso_p1_sm_lse0 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse0_bundle);
    const pso_p1_sm_lse1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_nax_smallm_lse1_bundle);
    const pso_p1_g1_lse0 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_gemv_bm1_lse0_bundle);
    const pso_p1_g1_lse1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_gemv_bm1_lse1_bundle);

    for (oracle.ALL_TRUNK_FMTS, 0..) |fmt, fi| {
        try arena.reset();
        const row_b: usize = fmt.weightBytesPerRow(k_dim);
        const ms_c: usize = fmt.msLastDim(k_dim);

        const w_q_h = try arena.allocTensor(&.{ @intCast(vocab), @intCast(row_b) }, .uint8);
        const w_ms = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ms_c) }, .uint8);
        const w_q_i8 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
        const w_s = try arena.allocTensor(&.{ @intCast(nb), @intCast(vocab) }, .float32);

        const wq_q2_ref = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2_ref = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2_ref = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wq_q2_got = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2_got = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2_got = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);

        const seed: u64 = 0x9200_0001 + fi * 31;
        oracle.fillAndDecodeRowMajor(fmt, w_q_h.hostSlice(u8).?, w_ms.hostSlice(u8).?, vocab, k_dim, w_q_i8.hostSlice(i8).?, seed);
        fillF32Pos(w_s.hostSlice(f32).?, seed + 1, 0.005, 0.05);

        const pso_hv2_to_q2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.hintV2ToQ2BundleFor(fmt));
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeHint8ToQ2WithPso(&enc, pso_h8_to_q2, .{ .n_rows = vocab, .k_dim = k_dim }, w_q_i8, w_s, wq_q2_ref, ws_q2_ref, wb_q2_ref);
            try q2.encodeHintV2ToQ2WithPso(&enc, pso_hv2_to_q2, .{ .format = fmt, .n_rows = vocab, .k_dim = k_dim }, w_q_h, w_ms, w_s, wq_q2_got, ws_q2_got, wb_q2_got);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 1. Quantizer outputs MUST be 0-ULP byte-for-byte identical.
        try expectBytesEqual(wq_q2_got.hostSlice(u8).?, wq_q2_ref.hostSlice(u8).?);
        try expectU16BitsEqual(ws_q2_got.hostSlice(u16).?, ws_q2_ref.hostSlice(u16).?);
        try expectU16BitsEqual(wb_q2_got.hostSlice(u16).?, wb_q2_ref.hostSlice(u16).?);

        // 2. Pass-1 -> Pass-2 Rerank across (M=1 GemvBm1, M=4 NaxSmallM) x (lse=false, true) x (f16, bf16).
        const x_f16 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
        const x_bf16 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
        fillF16(x_f16.hostSlice(u16).?, seed + 2, 0.5);
        fillBf16(x_bf16.hostSlice(u16).?, seed + 3, 0.5);
        const mask = try arena.allocTensor(&.{@intCast(vocab)}, .uint8);
        @memset(mask.hostSlice(u8).?, 0);

        const max_tgs = @max(num_tgs_sm, num_tgs_g1);
        const out_v = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(max_tgs), 4 }, .float32);
        const out_i = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(max_tgs), 4 }, .int32);
        const out_m = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(max_tgs) }, .float32);
        const out_s = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(max_tgs) }, .float32);

        const ids_ref = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .int32);
        const lps_ref = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .float32);
        const ids_got = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .int32);
        const lps_got = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .float32);
        const ids_fc = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .int32);
        const lps_fc = try arena.allocTensor(&.{ @intCast(m_rows), 32 }, .float32);

        for ([_]bool{ false, true }) |use_bm1| {
            const cur_m: u32 = if (use_bm1) 1 else m_rows;
            const cur_tgs: u32 = if (use_bm1) num_tgs_g1 else num_tgs_sm;
            const x_p1 = try x_f16.sliceDim0(0, cur_m);

            for ([_]bool{ false, true }) |need_lse| {
                const topk: u32 = if (need_lse) 16 else 1;
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    const p1_spec: q2.Q2Pass1Spec = .{
                        .m_rows = cur_m,
                        .k_dim = k_dim,
                        .n_tot = vocab,
                        .vocab = vocab,
                        .has_mask = false,
                        .need_lse = need_lse,
                    };
                    if (use_bm1) {
                        try q2.encodeQ2GemvTop32WithPso(&enc, if (need_lse) pso_p1_g1_lse1 else pso_p1_g1_lse0, p1_spec, x_p1, wq_q2_got, ws_q2_got, wb_q2_got, mask, out_v, out_i, if (need_lse) out_m else null, if (need_lse) out_s else null);
                    } else {
                        try q2.encodeQ2NaxSmallMWithPso(&enc, if (need_lse) pso_p1_sm_lse1 else pso_p1_sm_lse0, p1_spec, x_p1, wq_q2_got, ws_q2_got, wb_q2_got, mask, out_v, out_i, if (need_lse) out_m else null, if (need_lse) out_s else null);
                    }
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                for ([_]qs.DType{ .float16, .bfloat16 }) |xdt| {
                    const x_r = if (xdt == .float16) try x_f16.sliceDim0(0, cur_m) else try x_bf16.sliceDim0(0, cur_m);
                    const pso_r_ref = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkBundleFor(need_lse, xdt));
                    const pso_r_got = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkHintV2BundleFor(fmt, need_lse, xdt));

                    if (need_lse) {
                        _ = try q2.prewarmQ2RerankBlkHintV2LseFc(ctx.dev, &ctx.pipelines, fmt, xdt, .{
                            .vocab = vocab,
                            .num_tgs = cur_tgs,
                            .n_tot = vocab,
                            .k_dim = k_dim,
                            .topk = topk,
                        });
                    }
                    const compiles_pre = ctx.pipelines.map.count();

                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2RerankBlkWithPso(&enc, pso_r_ref, .{
                        .m_rows = cur_m,
                        .k_dim = k_dim,
                        .n_tot = vocab,
                        .vocab = vocab,
                        .num_tgs = cur_tgs,
                        .topk = topk,
                        .need_lse = need_lse,
                    }, x_r, w_q_i8, w_s, out_v, out_i, if (need_lse) out_m else null, if (need_lse) out_s else null, ids_ref, if (need_lse) lps_ref else null);
                    try q2.encodeQ2RerankBlkHintV2WithPso(&enc, pso_r_got, .{
                        .format = fmt,
                        .m_rows = cur_m,
                        .k_dim = k_dim,
                        .n_tot = vocab,
                        .vocab = vocab,
                        .num_tgs = cur_tgs,
                        .topk = topk,
                        .need_lse = need_lse,
                    }, x_r, w_q_h, w_ms, w_s, out_v, out_i, if (need_lse) out_m else null, if (need_lse) out_s else null, ids_got, if (need_lse) lps_got else null);
                    if (need_lse) {
                        try q2.encodeQ2RerankBlkHintV2LseFc(ctx.dev, &ctx.pipelines, &enc, .{
                            .format = fmt,
                            .m_rows = cur_m,
                            .k_dim = k_dim,
                            .n_tot = vocab,
                            .vocab = vocab,
                            .num_tgs = cur_tgs,
                            .topk = topk,
                            .need_lse = true,
                        }, x_r, w_q_h, w_ms, w_s, out_v, out_i, out_m, out_s, ids_fc, lps_fc);
                    }
                    enc.end();
                    _ = try cb.commitAndWait();
                    if (need_lse) try std.testing.expectEqual(compiles_pre, ctx.pipelines.map.count());

                    const n_out: usize = @as(usize, cur_m) * @as(usize, topk);
                    try expectI32Equal(ids_got.hostSlice(i32).?[0..n_out], ids_ref.hostSlice(i32).?[0..n_out]);
                    if (need_lse) {
                        try expectF32BitsEqual(lps_got.hostSlice(f32).?[0..n_out], lps_ref.hostSlice(f32).?[0..n_out]);
                        try expectI32Equal(ids_fc.hostSlice(i32).?[0..n_out], ids_ref.hostSlice(i32).?[0..n_out]);
                        try expectF32BitsEqual(lps_fc.hostSlice(f32).?[0..n_out], lps_ref.hostSlice(f32).?[0..n_out]);
                    }
                }
            }
        }

        // 3. Pass-2 non-finite propagation: plant NaN in `w_s` for top candidate -> both HINT8 and HINTv2 emit `VOCAB` sentinel!
        {
            const cand0: usize = @intCast(ids_ref.hostSlice(i32).?[0]);
            const saved_ws = w_s.hostSlice(f32).?[cand0];
            w_s.hostSlice(f32).?[cand0] = std.math.nan(f32);
            defer w_s.hostSlice(f32).?[cand0] = saved_ws;

            const pso_r_ref = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkBundleFor(true, .bfloat16));
            const pso_r_got = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkHintV2BundleFor(fmt, true, .bfloat16));
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc, pso_r_ref, .{
                .m_rows = 1,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs_g1,
                .topk = 16,
                .need_lse = true,
            }, try x_bf16.sliceDim0(0, 1), w_q_i8, w_s, out_v, out_i, out_m, out_s, ids_ref, lps_ref);
            try q2.encodeQ2RerankBlkHintV2WithPso(&enc, pso_r_got, .{
                .format = fmt,
                .m_rows = 1,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs_g1,
                .topk = 16,
                .need_lse = true,
            }, try x_bf16.sliceDim0(0, 1), w_q_h, w_ms, w_s, out_v, out_i, out_m, out_s, ids_got, lps_got);
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqual(@as(i32, @intCast(vocab)), ids_ref.hostSlice(i32).?[0]);
            try std.testing.expectEqual(@as(i32, @intCast(vocab)), ids_got.hostSlice(i32).?[0]);
            try expectI32Equal(ids_got.hostSlice(i32).?[0..16], ids_ref.hostSlice(i32).?[0..16]);
            try expectF32BitsEqual(lps_got.hostSlice(f32).?[0..16], lps_ref.hostSlice(f32).?[0..16]);
        }

        // 4. Live mutant on `Hint4v2` Q2 Rerank (`kScale` perturbed -> MUST differ in `top_lps`).
        if (fmt == .hint4v2_s16d16) {
            var mut_cache = qs.PipelineCache.init(allocator);
            defer mut_cache.deinit();
            const q2_src = q2.q2_rerank_blk_hint4v2_lse_bf16_bundle.msl_source orelse return error.MissingMslSource;
            const q2_mut_src = try patchMslUnique(
                allocator,
                q2_src,
                "constexpr float kScale = 0x1.0f06b0p+14f;",
                "constexpr float kScale = 0x1.0f06b0p+14f * 1.10f;",
            );
            defer allocator.free(q2_mut_src);
            const mut_pso = try harness.compileRuntimeMslWithCache(
                ctx.dev,
                &mut_cache,
                q2_mut_src,
                q2.q2_rerank_blk_hint4v2_lse_bf16_bundle.fn_name_z,
                q2.q2_rerank_blk_hint4v2_lse_bf16_bundle.math_mode,
                &.none,
            );
            const pso_good = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_hint4v2_lse_bf16_bundle);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2RerankBlkHintV2WithPso(&enc, pso_good, .{
                .format = fmt,
                .m_rows = 1,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs_g1,
                .topk = 16,
                .need_lse = true,
            }, try x_bf16.sliceDim0(0, 1), w_q_h, w_ms, w_s, out_v, out_i, out_m, out_s, ids_got, lps_got);
            try q2.encodeQ2RerankBlkHintV2WithPso(&enc, mut_pso, .{
                .format = fmt,
                .m_rows = 1,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .num_tgs = num_tgs_g1,
                .topk = 16,
                .need_lse = true,
            }, try x_bf16.sliceDim0(0, 1), w_q_h, w_ms, w_s, out_v, out_i, out_m, out_s, ids_fc, lps_fc);
            enc.end();
            _ = try cb.commitAndWait();

            var diffs: usize = 0;
            for (lps_got.hostSlice(f32).?[0..16], lps_fc.hostSlice(f32).?[0..16]) |a, b| {
                if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
        }
    }
}

// =============================================================================
// 5. MoeUnifiedDecodeS1/S1Router/S2 + Verify (`M = 1..16`) `SharedDecoder`
//    0-ULP Parity on Served `(H4, H6)`, `(H3, H5)` & `(H2, H4)` + `±2^20` Cancel + `ns=512/1024` + Prewarm + Mutant
// =============================================================================

test "hint trunk decode parity: MoeUnified SharedDecoder 0-ULP on served (H4, H6), (H3, H5), and (H2, H4) (M=1..16, S1/S1Router/S2, ns=512/1024, prewarm, mutant)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const Pair = struct { pack: moe_u.Pack, shared: HintPromptFormat };
    const pairs = [_]Pair{
        .{ .pack = .hint4v2_s16d16, .shared = .hint6v2_s16d16 }, // HINT6-E4-P4
        .{ .pack = .hint3v2_s16d16, .shared = .hint5v2_s16d16 }, // HINT5-E3-P4
        .{ .pack = .hint2v2_g8m5, .shared = .hint4v2_s16d16 }, // HINT4-E2-P4
    };

    const e_dim: u32 = 16;
    const k_dim: u32 = 2048;
    const h_dim: u32 = 2048;
    const inter: u32 = 512;

    for (pairs, 0..) |pr, pi| {
        const routed_fmt = moe_u.packHintFormat(pr.pack).?;
        // Test both `ns = 512` (`nb == 2` fast path in S2) and `ns = 1024` (general loop in S2 on HINT6-E4-P4).
        const ns_list: []const u32 = &.{ 512, 1024 };
        for (ns_list) |ns| {
            try arena.reset();
            const r_gu_b = routed_fmt.weightBytesPerRow(k_dim);
            const r_gu_ms = routed_fmt.msLastDim(k_dim);
            const r_dn_b = routed_fmt.weightBytesPerRow(inter);
            const r_dn_ms = routed_fmt.msLastDim(inter);
            const sh_gu_b = pr.shared.weightBytesPerRow(k_dim);
            const sh_gu_ms = pr.shared.msLastDim(k_dim);
            const sh_dn_b = pr.shared.weightBytesPerRow(ns);
            const sh_dn_ms = pr.shared.msLastDim(ns);
            const nb_k = k_dim / 256;
            const nb_i = inter / 256;
            const nb_ns = ns / 256;

            const x_all = try arena.allocTensor(&.{ 16, @intCast(k_dim) }, .bfloat16);
            const r_logits = try arena.allocTensor(&.{ 16, @intCast(e_dim) }, .bfloat16);
            const inds_in = try arena.allocTensor(&.{16 * 8}, .uint32);
            const scores_in = try arena.allocTensor(&.{16 * 8}, .bfloat16);
            const inds_ref = try arena.allocTensor(&.{16 * 8}, .uint32);
            const scores_ref = try arena.allocTensor(&.{16 * 8}, .bfloat16);
            const inds_got = try arena.allocTensor(&.{16 * 8}, .uint32);
            const scores_got = try arena.allocTensor(&.{16 * 8}, .bfloat16);
            const gate_in = try arena.allocTensor(&.{16}, .bfloat16);

            const w_gu_q = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * inter), @intCast(r_gu_b) }, .uint8);
            const w_gu_ms = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * inter), @intCast(r_gu_ms) }, .uint8);
            const w_gu_s = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(2 * inter), @intCast(nb_k) }, .float32);
            const w_dn_q = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(r_dn_b) }, .uint8);
            const w_dn_ms = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(r_dn_ms) }, .uint8);
            const w_dn_s = try arena.allocTensor(&.{ @intCast(e_dim), @intCast(h_dim), @intCast(nb_i) }, .float32);

            const w_sgu_h = try arena.allocTensor(&.{ @intCast(2 * ns), @intCast(sh_gu_b) }, .uint8);
            const ms_sgu = try arena.allocTensor(&.{ @intCast(2 * ns), @intCast(sh_gu_ms) }, .uint8);
            const w_sgu_i8 = try arena.allocTensor(&.{ @intCast(2 * ns), @intCast(k_dim) }, .int8);
            const ws_sgu = try arena.allocTensor(&.{ @intCast(nb_k), @intCast(2 * ns) }, .float32);

            const w_sdn_h = try arena.allocTensor(&.{ @intCast(h_dim), @intCast(sh_dn_b) }, .uint8);
            const ms_sdn = try arena.allocTensor(&.{ @intCast(h_dim), @intCast(sh_dn_ms) }, .uint8);
            const w_sdn_i8 = try arena.allocTensor(&.{ @intCast(h_dim), @intCast(ns) }, .int8);
            const ws_sdn = try arena.allocTensor(&.{ @intCast(nb_ns), @intCast(h_dim) }, .float32);

            const act_elems: usize = @intCast(moe_u.verifyActScratchElems(pr.pack, 16, inter, ns));
            const sw_elems: usize = @intCast(moe_u.verifySwScratchElems(pr.pack, 16, inter, ns));
            const sw_ref = try arena.allocTensor(&.{@intCast(sw_elems)}, .float32);
            const act_ref = try arena.allocTensor(&.{@intCast(act_elems)}, .bfloat16);
            const out_ref = try arena.allocTensor(&.{ 16, @intCast(h_dim) }, .bfloat16);
            const sw_got = try arena.allocTensor(&.{@intCast(sw_elems)}, .float32);
            const act_got = try arena.allocTensor(&.{@intCast(act_elems)}, .bfloat16);
            const out_got = try arena.allocTensor(&.{ 16, @intCast(h_dim) }, .bfloat16);

            const seed: u64 = 0xA400_0001 + pi * 100 + ns;
            fillBf16(x_all.hostSlice(u16).?, seed, 0.5);
            fillBf16(r_logits.hostSlice(u16).?, seed + 1, 2.0);
            fillTopkInds(inds_in.hostSlice(u32).?, 16, e_dim, seed + 2);
            fillNormalizedScores(scores_in.hostSlice(u16).?, 16, seed + 3);
            fillBf16(gate_in.hostSlice(u16).?, seed + 4, 1.0);
            {
                var prng = std.Random.DefaultPrng.init(seed + 5);
                prng.random().bytes(w_gu_q.hostSlice(u8).?);
                prng.random().bytes(w_gu_ms.hostSlice(u8).?);
                prng.random().bytes(w_dn_q.hostSlice(u8).?);
                prng.random().bytes(w_dn_ms.hostSlice(u8).?);
            }
            fillF32Signed(w_gu_s.hostSlice(f32).?, seed + 6, 0.02);
            fillF32Signed(w_dn_s.hostSlice(f32).?, seed + 7, 0.02);
            oracle.fillAndDecodeRowMajor(pr.shared, w_sgu_h.hostSlice(u8).?, ms_sgu.hostSlice(u8).?, 2 * ns, k_dim, w_sgu_i8.hostSlice(i8).?, seed + 8);
            oracle.fillAndDecodeRowMajor(pr.shared, w_sdn_h.hostSlice(u8).?, ms_sdn.hostSlice(u8).?, h_dim, ns, w_sdn_i8.hostSlice(i8).?, seed + 9);
            fillF32Signed(ws_sgu.hostSlice(f32).?, seed + 10, 0.02);
            fillF32Signed(ws_sdn.hostSlice(f32).?, seed + 11, 0.02);

            // With the served `ns == 512`, also test prewarm `rt_jit == 0` across `M = 1..4`!
            const test_prewarm = ns == 512;
            if (test_prewarm) {
                const cnt = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &ctx.pipelines, pr.pack, .{
                    .k_dim = k_dim,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .max_m = 4,
                    .shared_format = pr.shared,
                });
                // 1 Mid + 3 stages x 4 rows + the M=1 S2 with Mid inside.
                try std.testing.expectEqual(@as(u32, 14), cnt);
            }
            const compiles_after_prewarm = ctx.pipelines.map.count();

            // A. M = 1 Decode (plain S1 -> S2 AND fused-router S1 -> S2)
            {
                const x1 = try x_all.sliceDim0(0, 1);
                const rl1 = try r_logits.sliceDim0(0, 1);
                const inds1 = try inds_in.sliceDim0(0, 8);
                const sc1 = try scores_in.sliceDim0(0, 8);
                const g1 = try gate_in.sliceDim0(0, 1);
                const or1 = try out_ref.sliceDim0(0, 1);
                const og1 = try out_got.sliceDim0(0, 1);

                // Plain S1 -> S2
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pr.pack,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .x_in = x1,
                    .inds = inds1,
                    .w_q = w_gu_q,
                    .w_ms = w_gu_ms,
                    .w_s = w_gu_s,
                    .w_sgu = w_sgu_i8,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = sw_ref,
                    .act_out = act_ref,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pr.pack,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_ref,
                    .inds = inds1,
                    .scores = sc1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_i8,
                    .ws_sdn = ws_sdn,
                    .out = or1,
                });
                const c_before_got = ctx.pipelines.map.count();
                _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .x_in = x1,
                    .inds = inds1,
                    .w_q = w_gu_q,
                    .w_ms = w_gu_ms,
                    .w_s = w_gu_s,
                    .w_sgu = w_sgu_h,
                    .ms_sgu = ms_sgu,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = sw_got,
                    .act_out = act_got,
                });
                enc.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_got,
                    .inds = inds1,
                    .scores = sc1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_h,
                    .ms_sdn = ms_sdn,
                    .ws_sdn = ws_sdn,
                    .out = og1,
                });
                if (test_prewarm) try std.testing.expectEqual(c_before_got, ctx.pipelines.map.count());
                enc.end();
                _ = try cb.commitAndWait();

                const a1_len: usize = 8 * inter + ns;
                try expectU16BitsEqual(act_got.hostSlice(u16).?[0..a1_len], act_ref.hostSlice(u16).?[0..a1_len]);
                try expectU16BitsEqual(og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]);

                // Fused-router M = 1 S1 -> S2
                const ir1 = try inds_ref.sliceDim0(0, 8);
                const sr1 = try scores_ref.sliceDim0(0, 8);
                const ig1 = try inds_got.sliceDim0(0, 8);
                const sg1 = try scores_got.sliceDim0(0, 8);
                var cb_r = try ctx.beginCommandBuffer(false);
                var enc_r = try cb_r.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .pack = pr.pack,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .x_in = x1,
                    .r_logits = rl1,
                    .inds = ir1,
                    .scores = sr1,
                    .w_q = w_gu_q,
                    .w_ms = w_gu_ms,
                    .w_s = w_gu_s,
                    .w_sgu = w_sgu_i8,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = sw_ref,
                    .act_out = act_ref,
                });
                enc_r.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .pack = pr.pack,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_ref,
                    .inds = ir1,
                    .scores = sr1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_i8,
                    .ws_sdn = ws_sdn,
                    .out = or1,
                });
                const c_before_rgot = ctx.pipelines.map.count();
                _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouter(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .k_dim = k_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .x_in = x1,
                    .r_logits = rl1,
                    .inds = ig1,
                    .scores = sg1,
                    .w_q = w_gu_q,
                    .w_ms = w_gu_ms,
                    .w_s = w_gu_s,
                    .w_sgu = w_sgu_h,
                    .ms_sgu = ms_sgu,
                    .ws_sgu = ws_sgu,
                    .sw_scratch_f32 = sw_got,
                    .act_out = act_got,
                });
                enc_r.memoryBarrierBuffers();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc_r, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_got,
                    .inds = ig1,
                    .scores = sg1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_h,
                    .ms_sdn = ms_sdn,
                    .ws_sdn = ws_sdn,
                    .out = og1,
                });
                if (test_prewarm) try std.testing.expectEqual(c_before_rgot, ctx.pipelines.map.count());
                enc_r.end();
                _ = try cb_r.commitAndWait();

                try expectU32Equal(ig1.hostSlice(u32).?[0..8], ir1.hostSlice(u32).?[0..8]);
                try expectU16BitsEqual(sg1.hostSlice(u16).?[0..8], sr1.hostSlice(u16).?[0..8]);
                try expectU16BitsEqual(og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]);

                // Served M = 1 path of the pairs: router S1 without Mid -> S2 with Mid inside.
                try std.testing.expectEqual(ns == 512, moe_u.useFusedMidS2(pr.pack, pr.shared, 1, inter, ns));
                if (ns == 512) {
                    @memset(inds_got.hostSlice(u32).?, 0xA5A5_A5A5);
                    @memset(scores_got.hostSlice(u16).?, 0xA5A5);
                    @memset(sw_got.hostSlice(f32).?, 7.0);
                    @memset(out_got.hostSlice(u16).?, 0x5A5A);
                    const rt_before = ctx.dev.runtimeCompileCount();
                    var cb_f = try ctx.beginCommandBuffer(false);
                    var enc_f = try cb_f.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS1FusedRouterNoMid(ctx.dev, &ctx.pipelines, &enc_f, .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .k_dim = k_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .x_in = x1,
                        .r_logits = rl1,
                        .inds = ig1,
                        .scores = sg1,
                        .w_q = w_gu_q,
                        .w_ms = w_gu_ms,
                        .w_s = w_gu_s,
                        .w_sgu = w_sgu_h,
                        .ms_sgu = ms_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw_got,
                        .act_out = null,
                    });
                    enc_f.memoryBarrierBuffers();
                    var mid_spec: moe_u.MoeUnifiedS2MidFusedSpec = .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .sw_in = sw_got,
                        .inds = ig1,
                        .scores = sg1,
                        .gate = g1,
                        .w_q = w_dn_q,
                        .w_ms = w_dn_ms,
                        .w_s = w_dn_s,
                        .w_sdn = w_sdn_h,
                        .ms_sdn = ms_sdn,
                        .ws_sdn = ws_sdn,
                        .out = og1,
                    };
                    _ = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &ctx.pipelines, &enc_f, mid_spec);

                    // The pair needs its selectors and packed codes; INT8 shared weights are refused.
                    mid_spec.ms_sdn = null;
                    try std.testing.expectError(error.InvalidShape, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &ctx.pipelines, &enc_f, mid_spec));
                    mid_spec.ms_sdn = ms_sdn;
                    mid_spec.w_sdn = w_sdn_i8;
                    try std.testing.expectError(error.InvalidDType, moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &ctx.pipelines, &enc_f, mid_spec));
                    enc_f.end();
                    _ = try cb_f.commitAndWait();

                    try std.testing.expectEqual(rt_before, ctx.dev.runtimeCompileCount());
                    try expectU32Equal(ig1.hostSlice(u32).?[0..8], ir1.hostSlice(u32).?[0..8]);
                    try expectU16BitsEqual(sg1.hostSlice(u16).?[0..8], sr1.hostSlice(u16).?[0..8]);
                    try expectU16BitsEqual(og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]);
                }
            }

            // B. Verify `M in {2, 4, 8, 16}` (both plain & fused-router)
            const verify_ms: []const u32 = if (ns == 512) &.{ 2, 4, 8, 16 } else &.{ 2, 4 };
            for (verify_ms) |m| {
                for ([_]bool{ false, true }) |fused_r| {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .m_rows = m,
                        .k_dim = k_dim,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .x_in = x_all,
                        .r_logits = if (fused_r) r_logits else null,
                        .inds = if (fused_r) inds_ref else inds_in,
                        .scores = if (fused_r) scores_ref else scores_in,
                        .gate = gate_in,
                        .w_gu_q = w_gu_q,
                        .w_gu_ms = w_gu_ms,
                        .w_gu_s = w_gu_s,
                        .w_sgu = w_sgu_i8,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn_q,
                        .w_dn_ms = w_dn_ms,
                        .w_dn_s = w_dn_s,
                        .w_sdn = w_sdn_i8,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = sw_ref,
                        .act_scratch = act_ref,
                        .out = out_ref,
                    });
                    const c_before_v = ctx.pipelines.map.count();
                    _ = try moe_u.encodeMoeUnifiedVerify(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .m_rows = m,
                        .k_dim = k_dim,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .x_in = x_all,
                        .r_logits = if (fused_r) r_logits else null,
                        .inds = if (fused_r) inds_got else inds_in,
                        .scores = if (fused_r) scores_got else scores_in,
                        .gate = gate_in,
                        .w_gu_q = w_gu_q,
                        .w_gu_ms = w_gu_ms,
                        .w_gu_s = w_gu_s,
                        .w_sgu = w_sgu_h,
                        .ms_sgu = ms_sgu,
                        .ws_sgu = ws_sgu,
                        .w_dn_q = w_dn_q,
                        .w_dn_ms = w_dn_ms,
                        .w_dn_s = w_dn_s,
                        .w_sdn = w_sdn_h,
                        .ms_sdn = ms_sdn,
                        .ws_sdn = ws_sdn,
                        .sw_scratch_f32 = sw_got,
                        .act_scratch = act_got,
                        .out = out_got,
                    });
                    if (test_prewarm and m <= 4) {
                        try std.testing.expectEqual(c_before_v, ctx.pipelines.map.count());
                    }
                    enc.end();
                    _ = try cb.commitAndWait();

                    try expectU16BitsEqual(out_got.hostSlice(u16).?[0 .. m * h_dim], out_ref.hostSlice(u16).?[0 .. m * h_dim]);
                }
            }
            _ = compiles_after_prewarm;

            // C. Order-sensitive `±2^20` cancelling-sum test on shared S1 & shared S2 + live mutant!
            // Fill shared gate+up and shared down with uniform constant non-zero weights (`w_const >= 16`,
            // `ws = 1.0`) so `+2^20` at `blk=0, j=0` and `-2^20` at `blk=1, j=0` genuinely cancel in f32!
            if (ns == 512) {
                _ = oracle.fillUniformNonZeroRowMajor(pr.shared, w_sgu_h.hostSlice(u8).?, ms_sgu.hostSlice(u8).?, 2 * ns, k_dim, w_sgu_i8.hostSlice(i8).?);
                _ = oracle.fillUniformNonZeroRowMajor(pr.shared, w_sdn_h.hostSlice(u8).?, ms_sdn.hostSlice(u8).?, h_dim, ns, w_sdn_i8.hostSlice(i8).?);
                for (ws_sgu.hostSlice(f32).?) |*v| v.* = 1.0;
                for (ws_sdn.hostSlice(f32).?) |*v| v.* = 1.0;
                const x1 = try x_all.sliceDim0(0, 1);
                const x1_sl = x1.hostSlice(u16).?;
                for (0..k_dim) |k| {
                    const j = k % 512;
                    x1_sl[k] = f32ToBf16Bits(if (j == 0) 1048576.0 else if (j == 256) -1048576.0 else if (j == 17) 0.015625 else 0.0);
                }
                const inds1 = try inds_in.sliceDim0(0, 8);
                const sc1 = try scores_in.sliceDim0(0, 8);
                const g1 = try gate_in.sliceDim0(0, 1);
                const or1 = try out_ref.sliceDim0(0, 1);
                const og1 = try out_got.sliceDim0(0, 1);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .k_dim = k_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .x_in = x1,
                        .inds = inds1,
                        .w_q = w_gu_q,
                        .w_ms = w_gu_ms,
                        .w_s = w_gu_s,
                        .w_sgu = w_sgu_i8,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw_ref,
                        .act_out = act_ref,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .act_in = act_ref,
                        .inds = inds1,
                        .scores = sc1,
                        .gate = g1,
                        .w_q = w_dn_q,
                        .w_ms = w_dn_ms,
                        .w_s = w_dn_s,
                        .w_sdn = w_sdn_i8,
                        .ws_sdn = ws_sdn,
                        .out = or1,
                    });
                    _ = try moe_u.encodeMoeUnifiedDecodeS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .k_dim = k_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .x_in = x1,
                        .inds = inds1,
                        .w_q = w_gu_q,
                        .w_ms = w_gu_ms,
                        .w_s = w_gu_s,
                        .w_sgu = w_sgu_h,
                        .ms_sgu = ms_sgu,
                        .ws_sgu = ws_sgu,
                        .sw_scratch_f32 = sw_got,
                        .act_out = act_got,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .act_in = act_got,
                        .inds = inds1,
                        .scores = sc1,
                        .gate = g1,
                        .w_q = w_dn_q,
                        .w_ms = w_dn_ms,
                        .w_s = w_dn_s,
                        .w_sdn = w_sdn_h,
                        .ms_sdn = ms_sdn,
                        .ws_sdn = ws_sdn,
                        .out = og1,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                    try expectU16BitsEqual(og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]);
                }

                // Live mutant on the pair's shared decoder (`HintV2Params` kScale of the shared width perturbed
                // -> MUST differ in S2 output!). The experts have another width, so only the shared part changes.
                const mutant: struct { fn_name: []const u8, mid_fn_name: []const u8, k_scale: []const u8 } = switch (pr.shared) {
                    .hint6v2_s16d16 => .{ .fn_name = "nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16", .mid_fn_name = "nax_int8_moe_unified_decode_s2_mid_hint4v2_s16d16_sh_hint6v2_bf16", .k_scale = "0x1.7f7e50p+13f" },
                    .hint5v2_s16d16 => .{ .fn_name = "nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16", .mid_fn_name = "nax_int8_moe_unified_decode_s2_mid_hint3v2_s16d16_sh_hint5v2_bf16", .k_scale = "0x1.7e9caap+13f" },
                    .hint4v2_s16d16 => .{ .fn_name = "nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16", .mid_fn_name = "nax_int8_moe_unified_decode_s2_mid_hint2v2_g8m5_sh_hint4v2_bf16", .k_scale = "0x1.0f06b0p+14f" },
                    else => return error.TestUnexpectedResult,
                };
                var needle_buf: [96]u8 = undefined;
                var replacement_buf: [96]u8 = undefined;
                var mut_cache = qs.PipelineCache.init(allocator);
                defer mut_cache.deinit();
                var b_s2: ?qs.KernelBundle = null;
                var b_s2_mid: ?qs.KernelBundle = null;
                for (moe_u.allServedBundles()) |b| {
                    if (std.mem.endsWith(u8, b.fn_name_z, mutant.fn_name)) b_s2 = b;
                    if (std.mem.endsWith(u8, b.fn_name_z, mutant.mid_fn_name)) b_s2_mid = b;
                }
                _ = try moe_u.prewarmMoeUnifiedPack(ctx.dev, &mut_cache, pr.pack, .{
                    .k_dim = k_dim,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .max_m = 1,
                    .shared_format = pr.shared,
                });
                try mutateCachedPsoInPlace(
                    allocator,
                    ctx.dev,
                    &mut_cache,
                    b_s2.?,
                    try std.fmt.bufPrint(&needle_buf, "constexpr float kScale = {s};", .{mutant.k_scale}),
                    try std.fmt.bufPrint(&replacement_buf, "constexpr float kScale = {s} * 1.15f;", .{mutant.k_scale}),
                );

                // S2 with Mid inside on the same canceling sums: the served kernel equals the reference in `or1`,
                // the kernel with the wrong shared scale does not.
                try mutateCachedPsoInPlace(
                    allocator,
                    ctx.dev,
                    &mut_cache,
                    b_s2_mid.?,
                    try std.fmt.bufPrint(&needle_buf, "constexpr float kScale = {s};", .{mutant.k_scale}),
                    try std.fmt.bufPrint(&replacement_buf, "constexpr float kScale = {s} * 1.15f;", .{mutant.k_scale}),
                );
                for ([_]*qs.PipelineCache{ &ctx.pipelines, &mut_cache }, [_]bool{ false, true }) |cache, is_mutant| {
                    // The mutant changes only the shared part: give it dense activations, and compare it with
                    // the served kernel on the same input.
                    if (is_mutant) for (sw_got.hostSlice(f32).?, 0..) |*v, k| {
                        v.* = if (k % 3 == 0) 0.75 else -0.5;
                    };
                    var cb_f = try ctx.beginCommandBuffer(false);
                    var enc_f = try cb_f.beginCompute();
                    var mid_spec: moe_u.MoeUnifiedS2MidFusedSpec = .{
                        .pack = pr.pack,
                        .shared_format = pr.shared,
                        .h_dim = h_dim,
                        .inter = inter,
                        .ns = ns,
                        .e_dim = e_dim,
                        .sw_in = sw_got,
                        .inds = inds1,
                        .scores = sc1,
                        .gate = g1,
                        .w_q = w_dn_q,
                        .w_ms = w_dn_ms,
                        .w_s = w_dn_s,
                        .w_sdn = w_sdn_h,
                        .ms_sdn = ms_sdn,
                        .ws_sdn = ws_sdn,
                        .out = og1,
                    };
                    _ = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, cache, &enc_f, mid_spec);
                    if (is_mutant) {
                        mid_spec.out = or1;
                        _ = try moe_u.encodeMoeUnifiedDecodeS2MidFused(ctx.dev, &ctx.pipelines, &enc_f, mid_spec);
                    }
                    enc_f.end();
                    _ = try cb_f.commitAndWait();
                    if (!is_mutant) {
                        try expectU16BitsEqual(og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]);
                    } else {
                        try std.testing.expect(!std.mem.eql(u16, og1.hostSlice(u16).?[0..h_dim], or1.hostSlice(u16).?[0..h_dim]));
                    }
                }

                // Reset `act_got` to normal non-zero values for clean mutant diff.
                fillBf16(act_got.hostSlice(u16).?, seed + 77, 0.5);
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &ctx.pipelines, &enc_m, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_got,
                    .inds = inds1,
                    .scores = sc1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_h,
                    .ms_sdn = ms_sdn,
                    .ws_sdn = ws_sdn,
                    .out = or1,
                });
                _ = try moe_u.encodeMoeUnifiedDecodeS2(ctx.dev, &mut_cache, &enc_m, .{
                    .pack = pr.pack,
                    .shared_format = pr.shared,
                    .h_dim = h_dim,
                    .inter = inter,
                    .ns = ns,
                    .e_dim = e_dim,
                    .act_in = act_got,
                    .inds = inds1,
                    .scores = sc1,
                    .gate = g1,
                    .w_q = w_dn_q,
                    .w_ms = w_dn_ms,
                    .w_s = w_dn_s,
                    .w_sdn = w_sdn_h,
                    .ms_sdn = ms_sdn,
                    .ws_sdn = ws_sdn,
                    .out = og1,
                });
                enc_m.end();
                _ = try cb_m.commitAndWait();

                var diffs: usize = 0;
                for (or1.hostSlice(u16).?[0..h_dim], og1.hostSlice(u16).?[0..h_dim]) |a, b| {
                    if (a != b) diffs += 1;
                }
                try std.testing.expect(diffs > 0);
            }
        }
    }
}

// =============================================================================
// 6. Rank-2 2D Trunk Unpack (`encodeHintTrunkUnpack`): 0-ULP Bit-Exact Across
//    HINT4/5/6v2 & Joined/HC/Shared Shapes, Prewarm rt_jit == 0, Rank-3 Refusal
// =============================================================================

test "hint trunk decode parity: rank-2 encodeHintTrunkUnpack 0-ULP across HINT4/5/6v2 trunk shapes & rt_jit=0" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const shapes = [_][2]u32{
        .{ 12288, 2048 }, // in_proj_qkvz (max single trunk tensor = 24 MiB)
        .{ 9856, 2048 }, // joined_qkvi
        .{ 8192, 256 }, // hc.up (standard non-JHS)
        .{ 2048, 512 }, // shared_down
        .{ 259, 512 }, // odd partial last threadgroup (8288 chunks = 1 full 8192-chunk TG + 96-chunk tail)
    };

    for ([_]HintPromptFormat{ .hint4v2_s16d16, .hint5v2_s16d16, .hint6v2_s16d16 }, 0..) |fmt, fi| {
        try nax_int8.prewarmHintTrunkUnpack(ctx.dev, &ctx.pipelines, fmt);
        const compiles_after_prewarm = ctx.dev.runtimeCompileCount();

        for (shapes, 0..) |sh, si| {
            try arena.reset();
            const n: u32 = sh[0];
            const k: u32 = sh[1];
            const w_cols: u32 = fmt.weightBytesPerRow(k);
            const ms_cols: u32 = fmt.msLastDim(k);

            const t_w = try arena.allocTensor(&.{ @intCast(n), @intCast(w_cols) }, .uint8);
            const t_ms = try arena.allocTensor(&.{ @intCast(n), @intCast(ms_cols) }, .uint8);
            const t_out = try arena.allocTensor(&.{ @intCast(n), @intCast(k) }, .int8);
            const ref_i8 = try allocator.alloc(i8, @as(usize, n) * k);
            defer allocator.free(ref_i8);

            oracle.fillAndDecodeRowMajor(fmt, t_w.hostSlice(u8).?, t_ms.hostSlice(u8).?, n, k, ref_i8, 0xD500_0001 + fi * 100 + si);
            @memset(t_out.hostSlice(u8).?, 0x5A);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try nax_int8.encodeHintTrunkUnpack(ctx.dev, &ctx.pipelines, &enc, .{
                .format = fmt,
                .w_pack = t_w,
                .m_scales = t_ms,
                .q_out = t_out,
                .total_rows = n,
                .k_dim = k,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try std.testing.expectEqualSlices(i8, ref_i8, t_out.hostSlice(i8).?);
        }
        try std.testing.expectEqual(compiles_after_prewarm, ctx.dev.runtimeCompileCount());
    }
}
