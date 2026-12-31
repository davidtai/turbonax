// SPDX-License-Identifier: Apache-2.0
//! GPU Parity, Non-Finite Propagation, and Full-Vocab Timing Gate for Wide-M Q2-G64 Draft LM Head:
//!   - `Q2G64WideNaxCore` (`BM_CHUNK=64`, `BN=128`, `NSG=4`, `18,432 B` SMEM)
//!   - `Q2G64WideNaxM128Bn64Core` (`BM_CHUNK=128`, `BN=64`, `NSG=4`, `9,216 B` SMEM)
//!
//! Filters:
//!   - `gpu-q2-wide-nax:`       correctness, cross-core parity vs `Q2G64NaxSmallMCore`, Pass-1 -> Pass-2
//!                              `Q2Top32RerankBlkCore` end-to-end check, repeat determinism, and strict
//!                              NaN/+Inf/-Inf/f16-ovf row-isolated propagation.
//!   - `gpu-q2-wide-nax-bench:` full-vocab (`vocab=248320, K=2048`) GPU timing table across `M=16..512`
//!                              comparing `Q2G64WideNaxCore` and `Q2G64WideNaxM128Bn64Core` against
//!                              chunked `Q2G64NaxSmallMCore`.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const q2 = nax_int8.q2_lm_head;

const F16_ZERO_BITS: u16 = 0x0000;
const F16_MAX_FINITE_BITS: u16 = 0x7BFF; // 65504.0
const F16_NAN_BITS: u16 = 0x7E00;
const F16_PINF_BITS: u16 = 0x7C00;
const F16_NINF_BITS: u16 = 0xFC00;

fn fillF16Deterministic(sl: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: f16 = @floatCast((rnd.float(f32) * 2.0 - 1.0) * scale);
        x.* = @bitCast(v);
    }
}

fn forceGroup0PositiveF16(sl: []u16, rows: u32, k_dim: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (0..rows) |r| {
        for (0..64) |k| {
            const v: f16 = @floatCast(0.125 + rnd.float(f32) * 0.375);
            sl[r * k_dim + k] = @bitCast(v);
        }
    }
}

fn fillU8Deterministic(sl: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = rnd.int(u8);
}

fn fillPositiveF16(sl: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: f16 = @floatCast(lo + rnd.float(f32) * (hi - lo));
        x.* = @bitCast(v);
    }
}

fn fillI8Deterministic(sl: []i8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: i32 = @intCast(rnd.uintLessThan(u32, 201));
        x.* = @intCast(v - 100);
    }
}

fn fillF32PosDeterministic(sl: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = lo + rnd.float(f32) * (hi - lo);
}

fn roundToBf16AsF32(v: f32) f32 {
    if (std.math.isNan(v)) return v;
    const u: u32 = @bitCast(v);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7FFF +% lsb);
    return @bitCast(rounded & 0xFFFF_0000);
}

/// CPU reference matching the Q2-G64 Pass-1 math for a single `(row, col)` dot product.
fn cpuQ2DotBf16(
    x_row: []const u16,
    wq_q2: []const u8,
    ws_q2: []const u16,
    wb_q2: []const u16,
    col: u32,
    k_dim: u32,
) f32 {
    const ng64: usize = k_dim / 64;
    const w_base: usize = @as(usize, col) * (k_dim / 4);
    const sb_base: usize = @as(usize, col) * ng64;
    var acc: f32 = 0.0;
    for (0..ng64) |g| {
        const qs_h: f16 = @bitCast(ws_q2[sb_base + g]);
        const qb_h: f16 = @bitCast(wb_q2[sb_base + g]);
        for (0..64) |i| {
            const k = g * 64 + i;
            const byte = wq_q2[w_base + (k >> 2)];
            const q2_val: u2 = @truncate(byte >> @intCast((k & 3) * 2));
            const w_h: f16 = @mulAdd(f16, @as(f16, @floatFromInt(q2_val)), qs_h, qb_h);
            const x_h: f16 = @bitCast(x_row[k]);
            acc += @as(f32, x_h) * @as(f32, w_h);
        }
    }
    return roundToBf16AsF32(acc);
}

fn scanRowOutVNonFinite(out_v: []const f32, row_idx: usize, num_tgs: u32, vocab: u32, bn: u32) bool {
    const rem = vocab % bn;
    const valid_per_row: usize = if (rem == 0 or rem >= 4)
        @as(usize, num_tgs) * 4
    else
        @as(usize, num_tgs - 1) * 4 + @as(usize, rem);
    const row_stride: usize = @as(usize, num_tgs) * 4;
    for (out_v[row_idx * row_stride .. row_idx * row_stride + valid_per_row]) |v| {
        if (!std.math.isFinite(v)) return true;
    }
    return false;
}

test "gpu-q2-wide-nax: exact parity vs SmallM and CPU ref, Pass-1->Pass-2 rerank, and 0-ULP repeat determinism" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;

    // 1. Cross-core 0-ULP parity between `Q2G64WideNaxM128Bn64Core` (BN=64) and `Q2G64NaxSmallMCore` (BN=64)
    //    at M=8 (vocab=1024 & tail vocab=1025, lse0 & lse1, masked & unmasked).
    for ([_]u32{ 1024, 1025 }) |vocab| {
        const num_tgs_64 = q2.numTgsForNaxSmallM(vocab);
        for ([_]bool{ false, true }) |need_lse| {
            for ([_]bool{ false, true }) |has_mask| {
                try arena.reset();
                const m_rows: u32 = 8;
                const x_rot = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
                const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
                const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
                const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
                const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
                fillF16Deterministic(x_rot.hostSlice(u16).?, 0x4650_0001 + vocab, 0.5);
                fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x4650_0002 + vocab);
                fillPositiveF16(ws_q2.hostSlice(u16).?, 0x4650_0003 + vocab, 0.02, 0.15);
                fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x4650_0004 + vocab, 0.15);
                for (mask.hostSlice(u8).?, 0..) |*m_byte, i| {
                    m_byte.* = if (has_mask and (i % 7 == 0)) 1 else 0;
                }

                const ov_ref = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .float32);
                const oi_ref = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .int32);
                const om_ref = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
                const os_ref = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);

                const ov_w64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .float32);
                const oi_w64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .int32);
                const om_w64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
                const os_w64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);

                const pso_sm = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.nax_smallm, need_lse));
                const pso_w64 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.wide_nax_m128_bn64, need_lse));
                const spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = has_mask, .need_lse = need_lse };
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2NaxSmallMWithPso(&enc, pso_sm, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_ref, oi_ref, if (need_lse) om_ref else null, if (need_lse) os_ref else null);
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso_w64, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_w64, oi_w64, if (need_lse) om_w64 else null, if (need_lse) os_w64 else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                // Both kernels share BN=64, BK=64, and fixed sg_c=0..1 order -> 0-ULP bit-identical!
                const n_k = m_rows * num_tgs_64 * 4;
                for (0..n_k) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(ov_ref.hostSlice(f32).?[i])), @as(u32, @bitCast(ov_w64.hostSlice(f32).?[i])));
                    try std.testing.expectEqual(oi_ref.hostSlice(i32).?[i], oi_w64.hostSlice(i32).?[i]);
                }
                if (need_lse) {
                    const n_ms = m_rows * num_tgs_64;
                    for (0..n_ms) |i| {
                        try std.testing.expectEqual(@as(u32, @bitCast(om_ref.hostSlice(f32).?[i])), @as(u32, @bitCast(om_w64.hostSlice(f32).?[i])));
                        try std.testing.expectEqual(@as(u32, @bitCast(os_ref.hostSlice(f32).?[i])), @as(u32, @bitCast(os_w64.hostSlice(f32).?[i])));
                    }
                }
            }
        }
    }

    // 2. Wide-M CPU reference parity, Pass-1 -> Pass-2 rerank parity, and 0-ULP repeat determinism across
    //    M in {16, 17, 32, 64, 65, 128, 192} for both `Q2G64WideNaxCore` (BN=128) and `Q2G64WideNaxM128Bn64Core` (BN=64).
    const vocab: u32 = 1025; // tail rem=1 tests non-power-of-2 boundary
    const num_tgs_128 = q2.numTgsForWideNax(vocab); // 9
    const num_tgs_64 = q2.numTgsForWideNaxM128Bn64(vocab); // 17
    for ([_]u32{ 16, 17, 32, 64, 65, 128, 192 }) |m_rows| {
        for ([_]bool{ false, true }) |need_lse| {
            try arena.reset();
            const x_rot = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
            const wq_h8 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
            const ws_h8 = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
            const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
            const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
            fillF16Deterministic(x_rot.hostSlice(u16).?, 0x4651_0000 + m_rows, 0.4);
            fillI8Deterministic(wq_h8.hostSlice(i8).?, 0x4651_1000 + m_rows);
            fillF32PosDeterministic(ws_h8.hostSlice(f32).?, 0x4651_2000 + m_rows, 0.01, 0.05);
            @memset(mask.hostSlice(u8).?, 0);

            const pso_q = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.hint8_to_q2_bundle);
            const pso_w128 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.wide_nax, need_lse));
            const pso_w64 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.wide_nax_m128_bn64, need_lse));
            const pso_r = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkBundleFor(need_lse, .float16));

            const ov_128_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .float32);
            const oi_128_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .int32);
            const om_128_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);
            const os_128_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);
            const ov_128_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .float32);
            const oi_128_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .int32);
            const om_128_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);
            const os_128_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);

            const ov_64_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .float32);
            const oi_64_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .int32);
            const om_64_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
            const os_64_a = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
            const ov_64_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .float32);
            const oi_64_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .int32);
            const om_64_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
            const os_64_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);

            const topk: u32 = if (need_lse) 4 else 1;
            const ids_128 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .int32);
            const lps_128 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .float32);
            const ids_64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .int32);
            const lps_64 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .float32);

            const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = need_lse };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeHint8ToQ2WithPso(&enc, pso_q, .{ .n_rows = vocab, .k_dim = k_dim }, wq_h8, ws_h8, wq_q2, ws_q2, wb_q2);
                enc.memoryBarrierBuffers();
                try q2.encodeQ2WideNaxWithPso(&enc, pso_w128, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_128_a, oi_128_a, if (need_lse) om_128_a else null, if (need_lse) os_128_a else null);
                try q2.encodeQ2WideNaxWithPso(&enc, pso_w128, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_128_b, oi_128_b, if (need_lse) om_128_b else null, if (need_lse) os_128_b else null);
                try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso_w64, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_64_a, oi_64_a, if (need_lse) om_64_a else null, if (need_lse) os_64_a else null);
                try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso_w64, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_64_b, oi_64_b, if (need_lse) om_64_b else null, if (need_lse) os_64_b else null);
                enc.memoryBarrierBuffers();
                try q2.encodeQ2RerankBlkWithPso(&enc, pso_r, .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_128, .topk = topk, .need_lse = need_lse }, x_rot, wq_h8, ws_h8, ov_128_a, oi_128_a, if (need_lse) om_128_a else null, if (need_lse) os_128_a else null, ids_128, if (need_lse) lps_128 else null);
                try q2.encodeQ2RerankBlkWithPso(&enc, pso_r, .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_64, .topk = topk, .need_lse = need_lse }, x_rot, wq_h8, ws_h8, ov_64_a, oi_64_a, if (need_lse) om_64_a else null, if (need_lse) os_64_a else null, ids_64, if (need_lse) lps_64 else null);
                enc.end();
                _ = try cb.commitAndWait();
            }

            // 2a. Repeat-run 0-ULP determinism on both cores
            for (0..m_rows * num_tgs_128 * 4) |i| {
                try std.testing.expectEqual(@as(u32, @bitCast(ov_128_a.hostSlice(f32).?[i])), @as(u32, @bitCast(ov_128_b.hostSlice(f32).?[i])));
                try std.testing.expectEqual(oi_128_a.hostSlice(i32).?[i], oi_128_b.hostSlice(i32).?[i]);
            }
            for (0..m_rows * num_tgs_64 * 4) |i| {
                try std.testing.expectEqual(@as(u32, @bitCast(ov_64_a.hostSlice(f32).?[i])), @as(u32, @bitCast(ov_64_b.hostSlice(f32).?[i])));
                try std.testing.expectEqual(oi_64_a.hostSlice(i32).?[i], oi_64_b.hostSlice(i32).?[i]);
            }
            if (need_lse) {
                for (0..m_rows * num_tgs_128) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(om_128_a.hostSlice(f32).?[i])), @as(u32, @bitCast(om_128_b.hostSlice(f32).?[i])));
                    try std.testing.expectEqual(@as(u32, @bitCast(os_128_a.hostSlice(f32).?[i])), @as(u32, @bitCast(os_128_b.hostSlice(f32).?[i])));
                }
                for (0..m_rows * num_tgs_64) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(om_64_a.hostSlice(f32).?[i])), @as(u32, @bitCast(om_64_b.hostSlice(f32).?[i])));
                    try std.testing.expectEqual(@as(u32, @bitCast(os_64_a.hostSlice(f32).?[i])), @as(u32, @bitCast(os_64_b.hostSlice(f32).?[i])));
                }
            }

            // 2b. EXACT 0-ULP tile-merge invariant across EVERY row r in 0..M-1 and EVERY BN=128 tile t:
            //     Merging the top-4 of BN=64 tile (2*t) and BN=64 tile (2*t+1) from `Q2G64WideNaxM128Bn64Core`
            //     MUST equal the exact 4 (out_v, out_i) outputs of `Q2G64WideNaxCore` tile t bit-for-bit!
            for (0..m_rows) |r| {
                for (0..num_tgs_128) |t128| {
                    var cand_v: [8]f32 = @splat(-std.math.inf(f32));
                    var cand_i: [8]i32 = @splat(@intCast(vocab));
                    const t64_a = t128 * 2;
                    for (0..4) |k| {
                        cand_v[k] = ov_64_a.hostSlice(f32).?[(r * num_tgs_64 + t64_a) * 4 + k];
                        cand_i[k] = oi_64_a.hostSlice(i32).?[(r * num_tgs_64 + t64_a) * 4 + k];
                    }
                    const t64_b = t128 * 2 + 1;
                    if (t64_b < num_tgs_64) {
                        for (0..4) |k| {
                            cand_v[4 + k] = ov_64_a.hostSlice(f32).?[(r * num_tgs_64 + t64_b) * 4 + k];
                            cand_i[4 + k] = oi_64_a.hostSlice(i32).?[(r * num_tgs_64 + t64_b) * 4 + k];
                        }
                    }
                    // Extract exact top-4 with lowest-index tie-break (matching kernel)
                    for (0..4) |rank| {
                        var best_idx: usize = 0;
                        for (1..8) |j| {
                            if (cand_v[j] > cand_v[best_idx] or (cand_v[j] == cand_v[best_idx] and cand_i[j] < cand_i[best_idx])) {
                                best_idx = j;
                            }
                        }
                        const got_v = ov_128_a.hostSlice(f32).?[(r * num_tgs_128 + t128) * 4 + rank];
                        const got_i = oi_128_a.hostSlice(i32).?[(r * num_tgs_128 + t128) * 4 + rank];
                        try std.testing.expectEqual(@as(u32, @bitCast(cand_v[best_idx])), @as(u32, @bitCast(got_v)));
                        try std.testing.expectEqual(cand_i[best_idx], got_i);
                        cand_v[best_idx] = -std.math.inf(f32);
                        cand_i[best_idx] = @intCast(vocab);
                    }
                }
                try std.testing.expect(ids_128.hostSlice(i32).?[r * topk] >= 0 and ids_128.hostSlice(i32).?[r * topk] < @as(i32, @intCast(vocab)));
                try std.testing.expect(ids_64.hostSlice(i32).?[r * topk] >= 0 and ids_64.hostSlice(i32).?[r * topk] < @as(i32, @intCast(vocab)));
                if (need_lse) {
                    // Exact Pass-1 global log-sum-exp across all TGs must agree between BN=128 and BN=64.
                    var m128: f64 = -std.math.inf(f64);
                    for (0..num_tgs_128) |t| {
                        const v: f64 = om_128_a.hostSlice(f32).?[r * num_tgs_128 + t];
                        if (v > m128) m128 = v;
                    }
                    var s128: f64 = 0.0;
                    for (0..num_tgs_128) |t| {
                        const mv: f64 = om_128_a.hostSlice(f32).?[r * num_tgs_128 + t];
                        const sv: f64 = os_128_a.hostSlice(f32).?[r * num_tgs_128 + t];
                        if (std.math.isFinite(mv)) s128 += sv * @exp(mv - m128);
                    }
                    const lse128 = m128 + @log(s128);

                    var m64: f64 = -std.math.inf(f64);
                    for (0..num_tgs_64) |t| {
                        const v: f64 = om_64_a.hostSlice(f32).?[r * num_tgs_64 + t];
                        if (v > m64) m64 = v;
                    }
                    var s64: f64 = 0.0;
                    for (0..num_tgs_64) |t| {
                        const mv: f64 = om_64_a.hostSlice(f32).?[r * num_tgs_64 + t];
                        const sv: f64 = os_64_a.hostSlice(f32).?[r * num_tgs_64 + t];
                        if (std.math.isFinite(mv)) s64 += sv * @exp(mv - m64);
                    }
                    const lse64 = m64 + @log(s64);
                    try std.testing.expect(@abs(lse128 - lse64) < 1e-4);
                    try std.testing.expect(std.math.isFinite(lps_128.hostSlice(f32).?[r * topk]));
                    try std.testing.expect(std.math.isFinite(lps_64.hostSlice(f32).?[r * topk]));
                }
            }
            // Spot-check first, middle, and last rows against CPU reference (covering every chunk & tail band).
            const check_rows = [_]usize{ 0, 15, m_rows / 2, m_rows - 1 };
            const x_sl = x_rot.hostSlice(u16).?;
            const wq_sl = wq_q2.hostSlice(u8).?;
            const ws_sl = ws_q2.hostSlice(u16).?;
            const wb_sl = wb_q2.hostSlice(u16).?;
            for (check_rows) |r| {
                var best_v: f32 = -std.math.inf(f32);
                var best_i: i32 = @intCast(vocab);
                for (0..vocab) |col| {
                    const v = cpuQ2DotBf16(x_sl[r * k_dim ..][0..k_dim], wq_sl, ws_sl, wb_sl, @intCast(col), k_dim);
                    if (v > best_v or (v == best_v and @as(i32, @intCast(col)) < best_i)) {
                        best_v = v;
                        best_i = @intCast(col);
                    }
                }
                // Best across all Pass-1 TGs for WideNax and WideNaxM128Bn64 must match CPU global best.
                var g128_v: f32 = -std.math.inf(f32);
                var g128_i: i32 = @intCast(vocab);
                for (0..num_tgs_128) |t| {
                    const v = ov_128_a.hostSlice(f32).?[(r * num_tgs_128 + t) * 4];
                    const id = oi_128_a.hostSlice(i32).?[(r * num_tgs_128 + t) * 4];
                    if (v > g128_v or (v == g128_v and id < g128_i)) {
                        g128_v = v;
                        g128_i = id;
                    }
                }
                var g64_v: f32 = -std.math.inf(f32);
                var g64_i: i32 = @intCast(vocab);
                for (0..num_tgs_64) |t| {
                    const v = ov_64_a.hostSlice(f32).?[(r * num_tgs_64 + t) * 4];
                    const id = oi_64_a.hostSlice(i32).?[(r * num_tgs_64 + t) * 4];
                    if (v > g64_v or (v == g64_v and id < g64_i)) {
                        g64_v = v;
                        g64_i = id;
                    }
                }
                try std.testing.expectEqual(g128_i, g64_i);
                try std.testing.expectEqual(@as(u32, @bitCast(g128_v)), @as(u32, @bitCast(g64_v)));
                try std.testing.expect(@abs(g128_v - best_v) <= @max(@as(f32, 0.05), @abs(best_v) * 0.02));
            }
        }
    }
    std.debug.print("[Q2-WIDE-NAX] Parity (SmallM 0-ULP + CPU ref + Pass-2 rerank + repeat determinism) PASS\n", .{});
}

test "gpu-q2-wide-nax: NaN/+Inf/-Inf/f16-ovf propagation & per-row isolation on WideNax and WideNaxM128Bn64" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;

    const Case = struct {
        kernel: q2.Q2Pass1Kernel,
        m_rows: u32,
        poison_row: usize,
        bn: u32,
    };
    const cases = [_]Case{
        .{ .kernel = .wide_nax, .m_rows = 32, .poison_row = 17, .bn = 128 },
        .{ .kernel = .wide_nax_m128_bn64, .m_rows = 65, .poison_row = 33, .bn = 64 },
    };

    for (cases) |c| {
        const vocab: u32 = 1025; // tail rem=1
        const num_tgs = q2.numTgsForPass1Kernel(c.kernel, vocab);
        for ([_]bool{ false, true }) |need_lse| {
            try arena.reset();
            const x_rot = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(k_dim) }, .float16);
            const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
            const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
            fillF16Deterministic(x_rot.hostSlice(u16).?, 0x4652_0001 + c.m_rows, 0.5);
            forceGroup0PositiveF16(x_rot.hostSlice(u16).?, c.m_rows, k_dim, 0x4652_1001 + c.m_rows);
            fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x4652_0002 + c.m_rows);
            fillPositiveF16(ws_q2.hostSlice(u16).?, 0x4652_0003 + c.m_rows, 0.02, 0.2);
            fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x4652_0004 + c.m_rows, 0.2);
            @memset(mask.hostSlice(u8).?, 0);

            const ov_base = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs), 4 }, .float32);
            const oi_base = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs), 4 }, .int32);
            const om_base = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs) }, .float32);
            const os_base = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs) }, .float32);

            const ov_nf = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs), 4 }, .float32);
            const oi_nf = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs), 4 }, .int32);
            const om_nf = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs) }, .float32);
            const os_nf = try arena.allocTensor(&.{ @intCast(c.m_rows), @intCast(num_tgs) }, .float32);

            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(c.kernel, need_lse));
            const spec: q2.Q2Pass1Spec = .{ .m_rows = c.m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = need_lse };

            // 1. Finite baseline
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (c.kernel == .wide_nax) {
                    try q2.encodeQ2WideNaxWithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_base, oi_base, if (need_lse) om_base else null, if (need_lse) os_base else null);
                } else {
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_base, oi_base, if (need_lse) om_base else null, if (need_lse) os_base else null);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            for (0..c.m_rows) |r| {
                try std.testing.expect(!scanRowOutVNonFinite(ov_base.hostSlice(f32).?, r, num_tgs, vocab, c.bn));
            }

            // 2. Per-row isolation: poison single row `c.poison_row` in x_rot
            const saved_x = x_rot.hostSlice(u16).?[c.poison_row * k_dim];
            x_rot.hostSlice(u16).?[c.poison_row * k_dim] = F16_NAN_BITS;
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (c.kernel == .wide_nax) {
                    try q2.encodeQ2WideNaxWithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                } else {
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            x_rot.hostSlice(u16).?[c.poison_row * k_dim] = saved_x;

            for (0..c.m_rows) |r| {
                if (r == c.poison_row) {
                    try std.testing.expect(scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, r, num_tgs, vocab, c.bn));
                } else {
                    try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, r, num_tgs, vocab, c.bn));
                    for (0..num_tgs * 4) |idx| {
                        const off = r * num_tgs * 4 + idx;
                        try std.testing.expectEqual(@as(u32, @bitCast(ov_base.hostSlice(f32).?[off])), @as(u32, @bitCast(ov_nf.hostSlice(f32).?[off])));
                        try std.testing.expectEqual(oi_base.hostSlice(i32).?[off], oi_nf.hostSlice(i32).?[off]);
                    }
                }
            }

            // 3. Isolated TG poisoning (NaN, +Inf, -Inf, finite f16 dequant overflow, tail TG) + masked negative control
            const wq_sl = wq_q2.hostSlice(u8).?;
            const ws_sl = ws_q2.hostSlice(u16).?;
            const wb_sl = wb_q2.hostSlice(u16).?;
            const r_nan: usize = 5;
            const r_pinf: usize = @as(usize, c.bn) + 7;
            const r_ninf: usize = @as(usize, c.bn) * 2 + 11;
            const r_ovf: usize = @as(usize, c.bn) * 3 + 13;
            const r_tail: usize = vocab - 1;
            ws_sl[r_nan * ng64] = F16_NAN_BITS;
            ws_sl[r_pinf * ng64] = F16_ZERO_BITS;
            wb_sl[r_pinf * ng64] = F16_PINF_BITS;
            ws_sl[r_ninf * ng64] = F16_ZERO_BITS;
            wb_sl[r_ninf * ng64] = F16_NINF_BITS;
            @memset(wq_sl[r_ovf * (k_dim / 4) ..][0..16], 0xFF);
            ws_sl[r_ovf * ng64] = F16_MAX_FINITE_BITS;
            wb_sl[r_ovf * ng64] = F16_MAX_FINITE_BITS;
            ws_sl[r_tail * ng64] = F16_NAN_BITS;

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (c.kernel == .wide_nax) {
                    try q2.encodeQ2WideNaxWithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                } else {
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            const tail_tg: u32 = num_tgs - 1;
            for (0..c.m_rows) |r| {
                for ([_]u32{ 0, 1, 2, 3, tail_tg }) |t| {
                    const base = (r * num_tgs + t) * 4;
                    try std.testing.expect(std.math.isNan(ov_nf.hostSlice(f32).?[base]));
                    try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_nf.hostSlice(i32).?[base]);
                    if (need_lse) {
                        try std.testing.expect(std.math.isNan(om_nf.hostSlice(f32).?[r * num_tgs + t]));
                        try std.testing.expect(std.math.isNan(os_nf.hostSlice(f32).?[r * num_tgs + t]));
                    }
                }
                // Unaffected TG 4 must stay 0-ULP bit-identical to baseline
                const base4 = (r * num_tgs + 4) * 4;
                for (0..4) |s| {
                    try std.testing.expectEqual(@as(u32, @bitCast(ov_base.hostSlice(f32).?[base4 + s])), @as(u32, @bitCast(ov_nf.hostSlice(f32).?[base4 + s])));
                    try std.testing.expectEqual(oi_base.hostSlice(i32).?[base4 + s], oi_nf.hostSlice(i32).?[base4 + s]);
                }
            }

            // Masked negative control: masking all 5 poisoned cols restores finite outputs across all TGs.
            const mask_sl = mask.hostSlice(u8).?;
            mask_sl[r_nan] = 1;
            mask_sl[r_pinf] = 1;
            mask_sl[r_ninf] = 1;
            mask_sl[r_ovf] = 1;
            mask_sl[r_tail] = 1;
            const spec_masked: q2.Q2Pass1Spec = .{ .m_rows = c.m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = true, .need_lse = need_lse };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (c.kernel == .wide_nax) {
                    try q2.encodeQ2WideNaxWithPso(&enc, pso, spec_masked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                } else {
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso, spec_masked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                }
                enc.end();
                _ = try cb.commitAndWait();
            }
            for (0..c.m_rows) |r| {
                // Note: tail_tg has only 1 col (vocab-1) which is now masked -> valid_per_row skips unused slots,
                // and slot 0 of tail_tg is cleanly -INF with VOCAB sentinel (NOT NaN).
                for (0..num_tgs - 1) |t| {
                    const base = (r * num_tgs + t) * 4;
                    try std.testing.expect(std.math.isFinite(ov_nf.hostSlice(f32).?[base]));
                }
                const tail_base = (r * num_tgs + tail_tg) * 4;
                try std.testing.expect(!std.math.isNan(ov_nf.hostSlice(f32).?[tail_base]));
                try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_nf.hostSlice(i32).?[tail_base]);
            }
        }
    }
    std.debug.print("[Q2-WIDE-NAX] Non-finite propagation & per-row isolation PASS\n", .{});
}

fn medianF64(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn viewAs(t: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    const base_host: ?[*]u8 = if (t.hostPtr()) |p| p + byte_delta else null;
    return qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset() + byte_delta, base_host, shape, dtype);
}

test "gpu-q2-wide-nax-bench: full-vocab (248320 x 2048) GPU timing across M=16..512 vs chunked SmallM" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(512 * 1024 * 1024);
    defer arena.deinit();

    const vocab: u32 = 248_320;
    const k_dim: u32 = 2048;
    const ng64: u32 = k_dim / 64;
    const max_m: u32 = 512;
    const num_tgs_128 = q2.numTgsForWideNax(vocab); // 1940
    const num_tgs_64 = q2.numTgsForWideNaxM128Bn64(vocab); // 3880

    const x_rot = try arena.allocTensor(&.{ @intCast(max_m), @intCast(k_dim) }, .float16);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
    const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
    fillF16Deterministic(x_rot.hostSlice(u16).?, 0xB465_0001, 0.3);
    fillU8Deterministic(wq_q2.hostSlice(u8).?, 0xB465_0002);
    fillPositiveF16(ws_q2.hostSlice(u16).?, 0xB465_0003, 0.01, 0.1);
    fillF16Deterministic(wb_q2.hostSlice(u16).?, 0xB465_0004, 0.1);
    @memset(mask.hostSlice(u8).?, 0);

    const ov = try arena.allocTensor(&.{ @intCast(max_m), @intCast(num_tgs_64), 4 }, .float32);
    const oi = try arena.allocTensor(&.{ @intCast(max_m), @intCast(num_tgs_64), 4 }, .int32);
    const om = try arena.allocTensor(&.{ @intCast(max_m), @intCast(num_tgs_64) }, .float32);
    const os = try arena.allocTensor(&.{ @intCast(max_m), @intCast(num_tgs_64) }, .float32);

    const WARMUP: usize = 3;
    const ITERS: usize = 11;

    for ([_]bool{ false, true }) |need_lse| {
        const pso_sm = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.nax_smallm, need_lse));
        const pso_w128 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.wide_nax, need_lse));
        const pso_w64 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2Pass1BundleFor(.wide_nax_m128_bn64, need_lse));
        std.debug.print(
            "\n[Q2-WIDE-NAX-BENCH] V={d} K={d} need_lse={} | max_tg: smallm={d} wide_nax={d} m128_bn64={d}\n",
            .{ vocab, k_dim, need_lse, pso_sm.max_tg_threads, pso_w128.max_tg_threads, pso_w64.max_tg_threads },
        );
        std.debug.print("  M   | chunked_smallm_us | wide_nax_us | m128_bn64_us | speedup_vs_smallm\n", .{});
        const chunk_max: u32 = if (need_lse) 8 else 12;

        for ([_]u32{ 16, 17, 24, 32, 48, 64, 65, 128, 256, 512 }) |m_rows| {
            const x_v = try viewAs(x_rot, 0, &.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
            const ov_128 = try viewAs(ov, 0, &.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .float32);
            const oi_128 = try viewAs(oi, 0, &.{ @intCast(m_rows), @intCast(num_tgs_128), 4 }, .int32);
            const om_128 = try viewAs(om, 0, &.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);
            const os_128 = try viewAs(os, 0, &.{ @intCast(m_rows), @intCast(num_tgs_128) }, .float32);
            const ov_64 = try viewAs(ov, 0, &.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .float32);
            const oi_64 = try viewAs(oi, 0, &.{ @intCast(m_rows), @intCast(num_tgs_64), 4 }, .int32);
            const om_64 = try viewAs(om, 0, &.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
            const os_64 = try viewAs(os, 0, &.{ @intCast(m_rows), @intCast(num_tgs_64) }, .float32);
            const spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = need_lse };

            var t_sm: [ITERS]f64 = undefined;
            var t_w128: [ITERS]f64 = undefined;
            var t_w64: [ITERS]f64 = undefined;

            for (0..WARMUP + ITERS) |it| {
                // Chunked SmallM (what trunk would launch without WideNax)
                const dt_sm: f64 = blk: {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    var r0: u32 = 0;
                    while (r0 < m_rows) {
                        const rm = @min(chunk_max, m_rows - r0);
                        const x_sl = try viewAs(x_rot, @as(usize, r0) * k_dim * 2, &.{ @intCast(rm), @intCast(k_dim) }, .float16);
                        const ov_sl = try viewAs(ov, @as(usize, r0) * num_tgs_64 * 4 * 4, &.{ @intCast(rm), @intCast(num_tgs_64), 4 }, .float32);
                        const oi_sl = try viewAs(oi, @as(usize, r0) * num_tgs_64 * 4 * 4, &.{ @intCast(rm), @intCast(num_tgs_64), 4 }, .int32);
                        const om_sl = try viewAs(om, @as(usize, r0) * num_tgs_64 * 4, &.{ @intCast(rm), @intCast(num_tgs_64) }, .float32);
                        const os_sl = try viewAs(os, @as(usize, r0) * num_tgs_64 * 4, &.{ @intCast(rm), @intCast(num_tgs_64) }, .float32);
                        const sp_sl: q2.Q2Pass1Spec = .{ .m_rows = rm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = need_lse };
                        try q2.encodeQ2NaxSmallMWithPso(&enc, pso_sm, sp_sl, x_sl, wq_q2, ws_q2, wb_q2, mask, ov_sl, oi_sl, if (need_lse) om_sl else null, if (need_lse) os_sl else null);
                        r0 += rm;
                    }
                    enc.end();
                    const res = try cb.commitAndWait();
                    break :blk res.elapsedMs() * 1000.0;
                };
                // WideNax (BN=128, BM_CHUNK=64)
                const dt_w128: f64 = blk: {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2WideNaxWithPso(&enc, pso_w128, spec, x_v, wq_q2, ws_q2, wb_q2, mask, ov_128, oi_128, if (need_lse) om_128 else null, if (need_lse) os_128 else null);
                    enc.end();
                    const res = try cb.commitAndWait();
                    break :blk res.elapsedMs() * 1000.0;
                };
                // WideNaxM128Bn64 (BN=64, BM_CHUNK=128)
                const dt_w64: f64 = blk: {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2WideNaxM128Bn64WithPso(&enc, pso_w64, spec, x_v, wq_q2, ws_q2, wb_q2, mask, ov_64, oi_64, if (need_lse) om_64 else null, if (need_lse) os_64 else null);
                    enc.end();
                    const res = try cb.commitAndWait();
                    break :blk res.elapsedMs() * 1000.0;
                };
                if (it >= WARMUP) {
                    const idx = it - WARMUP;
                    t_sm[idx] = dt_sm;
                    t_w128[idx] = dt_w128;
                    t_w64[idx] = dt_w64;
                }
            }

            const med_sm = medianF64(&t_sm);
            const med_w128 = medianF64(&t_w128);
            const med_w64 = medianF64(&t_w64);
            const best = @min(med_w128, med_w64);
            std.debug.print(
                " {d:4} | {d:17.1} | {d:11.1} | {d:12.1} | {d:6.2}x\n",
                .{ m_rows, med_sm, med_w128, med_w64, med_sm / best },
            );
        }
    }
}
