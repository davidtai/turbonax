// SPDX-License-Identifier: Apache-2.0
//! GPU Non-Finite Propagation & Finite Bit-Parity Test for Family 5 (QSA Indexer ReLU):
//!   1. `groups/qsa/kernels/qsa_score_decode_core.qkh.hpp` (`QsaScoreDecodeCore`, history aligned,
//!      history unaligned, and dynamic extra-block paths)
//!   2. `groups/qsa/kernels/qsa_bf16_core.qkh.hpp` (`SparseBlockScoreCore`)

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");

const BF16_QNAN: u16 = 0x7FC0;
const BF16_POS_INF: u16 = 0x7F80;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @intCast(bits >> 16);
}

fn fillBf16Small(dst: []u16, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (dst) |*x| {
        const v: f32 = (r.float(f32) - 0.5) * 0.5;
        x.* = f32ToBf16(v);
    }
}

test "gpu-qsa-relu-nonfinite: Family 5 QSA indexer ReLU propagates NaN and +Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // ── 1a. QsaScoreDecodeCore history path (n_q=3 aligned + unaligned q_vec=false) ──
    {
        const n_q: usize = 3;
        const nb: usize = 8;
        const d: usize = 128;
        const q = try arena.allocTensor(&.{ 1, 4, @intCast(n_q), @intCast(d) }, .bfloat16);
        const pool = try arena.allocTensor(&.{ 1, @intCast(nb), @intCast(d) }, .bfloat16);
        const out = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(nb) }, .float32);

        fillBf16Small(q.hostSlice(u16).?, 0xF5_1001);
        fillBf16Small(pool.hostSlice(u16).?, 0xF5_1002);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_score_decode.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .pool = pool, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u32, out.hostSlice(u32).?);
        defer allocator.free(base);
        for (out.hostSlice(f32).?) |v| try std.testing.expect(std.math.isFinite(v));

        // Poison pool[blk=5, col=17] = NaN -> all n_q rows at blk=5 MUST be NaN; other blocks bit-identical!
        const p_idx: usize = 5 * d + 17;
        const p_saved = pool.hostSlice(u16).?[p_idx];
        pool.hostSlice(u16).?[p_idx] = BF16_QNAN;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_score_decode.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .pool = pool, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        pool.hostSlice(u16).?[p_idx] = p_saved;

        const got_f = out.hostSlice(f32).?;
        const got_u = out.hostSlice(u32).?;
        for (0..n_q) |r| {
            for (0..nb) |b| {
                const idx = r * nb + b;
                if (b == 5) {
                    if (!std.math.isNan(got_f[idx])) {
                        std.debug.print("[FAIL QsaScoreDecode pool=NaN] r={d} b=5 got={d} (expected NaN)\n", .{ r, got_f[idx] });
                        return error.TestUnexpectedResult;
                    }
                } else {
                    try std.testing.expectEqual(base[idx], got_u[idx]);
                }
            }
        }

        // Unaligned q view (byte_offset += 2 so `q_vec == false`, exercising line 218 scalar path).
        const q_pad = try arena.allocTensor(&.{1 + 4 * n_q * d}, .bfloat16);
        @memcpy(q_pad.hostSlice(u16).?[1..], q.hostSlice(u16).?);
        var q_unaligned = try q_pad.advanceBytes(2);
        q_unaligned.ndim = 4;
        q_unaligned.shape = @splat(0);
        q_unaligned.strides = @splat(0);
        q_unaligned.shape[0] = 1;
        q_unaligned.shape[1] = 4;
        q_unaligned.shape[2] = @intCast(n_q);
        q_unaligned.shape[3] = @intCast(d);
        q_unaligned.strides[0] = @intCast(4 * n_q * d);
        q_unaligned.strides[1] = @intCast(n_q * d);
        q_unaligned.strides[2] = @intCast(d);
        q_unaligned.strides[3] = 1;
        pool.hostSlice(u16).?[p_idx] = BF16_QNAN;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_score_decode.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{ .q = q_unaligned, .pool = pool, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        pool.hostSlice(u16).?[p_idx] = p_saved;
        for (0..n_q) |r| {
            if (!std.math.isNan(out.hostSlice(f32).?[r * nb + 5])) {
                std.debug.print("[FAIL QsaScoreDecode unaligned pool=NaN] r={d} b=5 got={d}\n", .{ r, out.hostSlice(f32).?[r * nb + 5] });
                return error.TestUnexpectedResult;
            }
        }
    }

    // ── 1b. QsaScoreDecodeCore extra-block path (`encodeScoreDecodeExtra`, line 365) ──
    {
        const n_q: usize = 2;
        const nb_hist: usize = 4;
        const n_extra: usize = 2;
        const d: usize = 128;
        const q = try arena.allocTensor(&.{ 1, 4, @intCast(n_q), @intCast(d) }, .bfloat16);
        const pool = try arena.allocTensor(&.{ 1, @intCast(nb_hist), @intCast(d) }, .bfloat16);
        const tail = try arena.allocTensor(&.{ 1, 2, @intCast(d) }, .bfloat16);
        const kraw = try arena.allocTensor(&.{ 1, 8, @intCast(d) }, .bfloat16);
        const knorm = try arena.allocTensor(&.{@intCast(d)}, .bfloat16);
        const gids = try arena.allocTensor(&.{@intCast(n_extra * n_q * 4)}, .int32);
        const vflags = try arena.allocTensor(&.{@intCast(n_extra * n_q)}, .int32);
        const out = try arena.allocTensor(&.{ 1, @intCast(n_q), @intCast(nb_hist + n_extra) }, .float32);

        fillBf16Small(q.hostSlice(u16).?, 0xF5_2001);
        fillBf16Small(pool.hostSlice(u16).?, 0xF5_2002);
        fillBf16Small(tail.hostSlice(u16).?, 0xF5_2003);
        fillBf16Small(kraw.hostSlice(u16).?, 0xF5_2004);
        for (knorm.hostSlice(u16).?) |*x| x.* = f32ToBf16(1.0);
        // n_htail = 0 -> all gids index directly into kraw[0..7].
        for (0..n_extra) |b_idx| {
            for (0..n_q) |r| {
                const vis = b_idx * n_q + r;
                vflags.hostSlice(i32).?[vis] = if (b_idx == 1 and r == 0) 0 else 1;
                for (0..4) |k_i| gids.hostSlice(i32).?[vis * 4 + k_i] = @intCast(b_idx * 4 + k_i);
            }
        }

        // Poison kraw[1, col=9] = NaN -> extra block 0 (visible for r=0,1) MUST be NaN!
        kraw.hostSlice(u16).?[1 * d + 9] = BF16_QNAN;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_score_decode.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q,
                .pool = pool,
                .tail = tail,
                .kraw = kraw,
                .knorm = knorm,
                .gids = gids,
                .vflags = vflags,
                .out = out,
                .nb_hist = nb_hist,
                .n_extra = n_extra,
                .n_htail = 0,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(f32).?;
        const nb_tot = nb_hist + n_extra;
        for (0..n_q) |r| {
            const v = got[r * nb_tot + nb_hist];
            if (!std.math.isNan(v)) {
                std.debug.print("[FAIL QsaScoreDecodeExtra kraw=NaN] r={d} got={d} (expected NaN)\n", .{ r, v });
                return error.TestUnexpectedResult;
            }
        }
        // Masked extra block (b_idx=1, r=0, vflag=0) must remain -Inf.
        try std.testing.expect(std.math.isNegativeInf(got[0 * nb_tot + nb_hist + 1]));
    }

    // ── 2. SparseBlockScoreCore (`qsa_bf16_core.qkh.hpp`, line 106) ──────────
    {
        const s_len: usize = 4;
        const nb: usize = 8;
        const d: usize = 128;
        const q_idx = try arena.allocTensor(&.{ 4, @intCast(s_len), @intCast(d) }, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ @intCast(nb), @intCast(d) }, .bfloat16);
        const scores = try arena.allocTensor(&.{ @intCast(s_len), @intCast(nb) }, .float32);

        fillBf16Small(q_idx.hostSlice(u16).?, 0xF5_3001);
        fillBf16Small(k_pool.hostSlice(u16).?, 0xF5_3002);

        const opts: qsa.bf16.QsaScoreOptions = .{ .blk_size = 4, .q_offset = 24, .is_causal = true };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaScore(ctx.dev, &ctx.pipelines, &enc, .{ .q_idx = q_idx, .k_pool = k_pool, .scores = scores }, opts);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u32, scores.hostSlice(u32).?);
        defer allocator.free(base);

        // Poison k_pool[blk=2] = NaN and k_pool[blk=3] = +Inf -> both MUST propagate non-finite!
        k_pool.hostSlice(u16).?[2 * d + 5] = BF16_QNAN;
        k_pool.hostSlice(u16).?[3 * d + 5] = BF16_POS_INF;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaScore(ctx.dev, &ctx.pipelines, &enc, .{ .q_idx = q_idx, .k_pool = k_pool, .scores = scores }, opts);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got_f = scores.hostSlice(f32).?;
        const got_u = scores.hostSlice(u32).?;
        for (0..s_len) |s| {
            for (0..nb) |b| {
                const idx = s * nb + b;
                if (b == 2) {
                    if (!std.math.isNan(got_f[idx])) {
                        std.debug.print("[FAIL SparseBlockScore k_pool=NaN] s={d} b=2 got={d}\n", .{ s, got_f[idx] });
                        return error.TestUnexpectedResult;
                    }
                } else if (b == 3) {
                    if (std.math.isFinite(got_f[idx])) {
                        std.debug.print("[FAIL SparseBlockScore k_pool=+Inf] s={d} b=3 got={d}\n", .{ s, got_f[idx] });
                        return error.TestUnexpectedResult;
                    }
                } else {
                    try std.testing.expectEqual(base[idx], got_u[idx]);
                }
            }
        }
    }

    std.debug.print("[GPU-QSA-RELU-NONFINITE] all Family 5 QSA indexer ReLU non-finite cases PASS\n", .{});
}
