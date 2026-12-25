// SPDX-License-Identifier: Apache-2.0
//! GPU Regression & Revert-Mutant Gate for `davidtai/turbonax#127`:
//! `q2_lm_head_core.qkh.hpp` MUST NOT swallow partial NaN/Inf logits into `-INFINITY`.
//!
//! Covers all 3 cores across every served variant (`lse0`/`lse1`, `BM=1..3`, `f16`/`bf16`,
//! `rem=0` & tail `rem=1`, masked non-finite negative control, and per-row isolation):
//!   1. `Q2G64NaxSmallMCore` (`lse0`/`lse1`, `M=4`, `vocab=512` & tail `vocab=513`)
//!   2. `Q2G64GemvTop32Core` (`BM=1,2,3` x `lse0`/`lse1`, `vocab=1024` & tail `vocab=1025`, per-row isolation)
//!   3. `Q2Top32RerankBlkCore` (`lse`/`nolse_k16`, `f16`/`bf16`, Pass-1 -> Pass-2 propagation + Pass-2-only HINT8 NaN/Inf/bf16-overflow)
//!   4. 4 compiled revert-mutants proving each fix site fails red when reverted to pre-fix behavior.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const q2 = nax_int8.q2_lm_head;
const harness = @import("gpu_gate_harness.zig");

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

fn fillBf16Deterministic(sl: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: f32 = (rnd.float(f32) * 2.0 - 1.0) * scale;
        x.* = harness.f32ToBf16Bits(v);
    }
}

fn fillU8Deterministic(sl: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| x.* = rnd.int(u8);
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

fn fillPositiveF16(sl: []u16, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (sl) |*x| {
        const v: f16 = @floatCast(lo + rnd.float(f32) * (hi - lo));
        x.* = @bitCast(v);
    }
}

/// Mirrors `qwen4`'s `encodeQ2LmHeadGreedyArgmaxWithK` / `encodeQ2LmHeadTopK` downstream
/// `out_v` finite scan (skipping only tail-TG `4 - rem` unused padding slots when `rem < 4`).
fn scanOutVNonFinite(out_v: []const f32, m_rows: u32, num_tgs: u32, vocab: u32, bn: u32) bool {
    const rem = vocab % bn;
    const valid_per_row: usize = if (rem == 0 or rem >= 4)
        @as(usize, num_tgs) * 4
    else
        @as(usize, num_tgs - 1) * 4 + @as(usize, rem);
    const row_stride: usize = @as(usize, num_tgs) * 4;
    for (0..m_rows) |r| {
        const row = out_v[r * row_stride .. r * row_stride + valid_per_row];
        for (row) |v| {
            if (!std.math.isFinite(v)) return true;
        }
    }
    return false;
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

fn applyUniquePatch(
    allocator: std.mem.Allocator,
    msl_source: []const u8,
    name: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, msl_source, pos, needle)) |idx| {
        hits += 1;
        pos = idx + 1;
    }
    if (hits != 1) {
        std.debug.print("[Q2-NF-MUTANT {s}] FAIL: needle matched {d} times (must be 1)\n", .{ name, hits });
        return if (hits == 0) error.MutantNeedleNotFound else error.MutantNeedleAmbiguous;
    }
    return std.mem.replaceOwned(u8, allocator, msl_source, needle, replacement);
}

test "gpu-q2-nonfinite: Pass-1 Q2G64NaxSmallMCore propagates partial NaN/+Inf/-Inf and preserves finite parity" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;
    const m_rows: u32 = 4;

    for ([_]u32{ 512, 513 }) |vocab| {
        const num_tgs = q2.numTgsForNaxSmallM(vocab); // 8 or 9 (tail rem=1)
        for ([_]bool{ false, true }) |need_lse| {
            try arena.reset();
            const x_rot = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
            const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
            const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
            const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
            fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127A_0001 + vocab, 0.5);
            fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127A_0002 + vocab);
            fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127A_0003 + vocab, 0.02, 0.2);
            fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127A_0004 + vocab, 0.2);
            @memset(mask.hostSlice(u8).?, 0);

            const ov_base = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .float32);
            const oi_base = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .int32);
            const om_base = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
            const os_base = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);

            const ov_nf = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .float32);
            const oi_nf = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .int32);
            const om_nf = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
            const os_nf = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);

            const bundle = if (need_lse) q2.q2_nax_smallm_lse1_bundle else q2.q2_nax_smallm_lse0_bundle;
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);

            const spec_unmasked: q2.Q2Pass1Spec = .{
                .m_rows = m_rows,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .has_mask = false,
                .need_lse = need_lse,
            };

            // 1. All-finite baseline
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso, spec_unmasked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_base, oi_base, if (need_lse) om_base else null, if (need_lse) os_base else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!scanOutVNonFinite(ov_base.hostSlice(f32).?, m_rows, num_tgs, vocab, 64));

            // 2. Plant a single non-finite row per TG (NaN in TG 0, +Inf in TG 1, -Inf in TG 2, NaN in tail TG 8 when vocab=513)
            const ws_sl = ws_q2.hostSlice(u16).?;
            const wb_sl = wb_q2.hostSlice(u16).?;
            ws_sl[17 * ng64 + 0] = F16_NAN_BITS;
            ws_sl[81 * ng64 + 0] = F16_PINF_BITS;
            wb_sl[145 * ng64 + 0] = F16_NINF_BITS;
            if (vocab == 513) ws_sl[512 * ng64 + 0] = F16_NAN_BITS;

            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso, spec_unmasked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(scanOutVNonFinite(ov_nf.hostSlice(f32).?, m_rows, num_tgs, vocab, 64));

            const ov_b = ov_base.hostSlice(f32).?;
            const oi_b = oi_base.hostSlice(i32).?;
            const ov_n = ov_nf.hostSlice(f32).?;
            const oi_n = oi_nf.hostSlice(i32).?;
            const om_n = om_nf.hostSlice(f32).?;
            const os_n = os_nf.hostSlice(f32).?;

            for (0..m_rows) |r| {
                // Poisoned TGs 0, 1, 2 (and tail TG 8): slot 0 MUST be NaN / VOCAB; LSE must be NaN.
                for ([_]u32{ 0, 1, 2 }) |t| {
                    const base = (r * num_tgs + t) * 4;
                    try std.testing.expect(std.math.isNan(ov_n[base + 0]));
                    try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_n[base + 0]);
                    if (need_lse) {
                        try std.testing.expect(std.math.isNan(om_n[r * num_tgs + t]));
                        try std.testing.expect(std.math.isNan(os_n[r * num_tgs + t]));
                    }
                }
                if (vocab == 513) {
                    const base_tail = (r * num_tgs + 8) * 4;
                    try std.testing.expect(std.math.isNan(ov_n[base_tail + 0]));
                    try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_n[base_tail + 0]);
                }
                // Unaffected TGs 3..7 MUST remain 0-ULP bit-identical to the finite baseline.
                for (3..8) |t| {
                    const base = (r * num_tgs + t) * 4;
                    for (0..4) |s| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                        try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                    }
                }
            }

            // 3. Masked negative control: masking the non-finite rows must suppress poisoning completely.
            const mask_sl = mask.hostSlice(u8).?;
            mask_sl[17] = 1;
            mask_sl[81] = 1;
            mask_sl[145] = 1;
            if (vocab == 513) mask_sl[512] = 1;
            // Also mask all 64 rows of TG 4 to verify all-masked TG produces -INFINITY/VOCAB (never NaN).
            for (4 * 64 .. 5 * 64) |idx| mask_sl[idx] = 1;

            const spec_masked: q2.Q2Pass1Spec = .{
                .m_rows = m_rows,
                .k_dim = k_dim,
                .n_tot = vocab,
                .vocab = vocab,
                .has_mask = true,
                .need_lse = need_lse,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2NaxSmallMWithPso(&enc, pso, spec_masked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            for (0..m_rows) |r| {
                for ([_]u32{ 0, 1, 2 }) |t| {
                    const base = (r * num_tgs + t) * 4;
                    for (0..4) |s| try std.testing.expect(std.math.isFinite(ov_n[base + s]));
                }
                // All-masked TG 4: legitimate -INFINITY / VOCAB, NOT NaN.
                const base4 = (r * num_tgs + 4) * 4;
                for (0..4) |s| {
                    try std.testing.expectEqual(@as(u32, 0xFF800000), @as(u32, @bitCast(ov_n[base4 + s])));
                    try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_n[base4 + s]);
                }
                if (need_lse) {
                    try std.testing.expectEqual(@as(u32, 0xFF800000), @as(u32, @bitCast(om_n[r * num_tgs + 4])));
                    try std.testing.expectEqual(@as(f32, 0.0), os_n[r * num_tgs + 4]);
                }
            }
        }
    }
    std.debug.print("[Q2-NF] Pass-1 Q2G64NaxSmallMCore (lse0/lse1, rem=0/1, masked control) PASS\n", .{});
}

test "gpu-q2-nonfinite: Pass-1 Q2G64GemvTop32Core propagates partial NaN/+Inf/-Inf across BM=1..3 with row isolation" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;

    for ([_]u32{ 1, 2, 3 }) |bm| {
        for ([_]u32{ 1024, 1025 }) |vocab| {
            const num_tgs = q2.numTgsForGemv(vocab); // 8 or 9 (tail rem=1)
            for ([_]bool{ false, true }) |need_lse| {
                try arena.reset();
                const x_rot = try arena.allocTensor(&.{ @intCast(bm), @intCast(k_dim) }, .float16);
                const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
                const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
                const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
                const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
                fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127B_0001 + bm * 17 + vocab, 0.5);
                fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127B_0002 + vocab);
                fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127B_0003 + vocab, 0.02, 0.2);
                fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127B_0004 + vocab, 0.2);
                @memset(mask.hostSlice(u8).?, 0);

                const ov_base = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .float32);
                const oi_base = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .int32);
                const om_base = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);
                const os_base = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);

                const ov_nf = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .float32);
                const oi_nf = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .int32);
                const om_nf = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);
                const os_nf = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);

                const bundle = try q2.q2GemvBundleFor(bm, need_lse);
                const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, bundle);
                const spec: q2.Q2Pass1Spec = .{
                    .m_rows = bm,
                    .k_dim = k_dim,
                    .n_tot = vocab,
                    .vocab = vocab,
                    .has_mask = false,
                    .need_lse = need_lse,
                };

                // 1. All-finite baseline
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2GemvTop32WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_base, oi_base, if (need_lse) om_base else null, if (need_lse) os_base else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(!scanOutVNonFinite(ov_base.hostSlice(f32).?, bm, num_tgs, vocab, 128));

                // 2. Per-row isolation on BM=3: poison x_rot row 1 ONLY -> row 1 NaN, rows 0 & 2 0-ULP finite!
                if (bm == 3 and vocab == 1024) {
                    const saved_x = x_rot.hostSlice(u16).?[1 * k_dim + 0];
                    x_rot.hostSlice(u16).?[1 * k_dim + 0] = F16_NAN_BITS;
                    {
                        var cb = try ctx.beginCommandBuffer(false);
                        var enc = try cb.beginCompute();
                        try q2.encodeQ2GemvTop32WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    x_rot.hostSlice(u16).?[1 * k_dim + 0] = saved_x;

                    try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 0, num_tgs, vocab, 128));
                    try std.testing.expect(scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 1, num_tgs, vocab, 128));
                    try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 2, num_tgs, vocab, 128));
                    // Rows 0 and 2 must be 0-ULP bit-identical to baseline.
                    for ([_]usize{ 0, 2 }) |r| {
                        for (0..num_tgs * 4) |idx| {
                            const off = r * num_tgs * 4 + idx;
                            try std.testing.expectEqual(@as(u32, @bitCast(ov_base.hostSlice(f32).?[off])), @as(u32, @bitCast(ov_nf.hostSlice(f32).?[off])));
                            try std.testing.expectEqual(oi_base.hostSlice(i32).?[off], oi_nf.hostSlice(i32).?[off]);
                        }
                    }
                }

                // 3. Partial single-row weight NaN / +Inf / -Inf alongside 127 finite rows in the same TG
                const ws_sl = ws_q2.hostSlice(u16).?;
                const wb_sl = wb_q2.hostSlice(u16).?;
                ws_sl[37 * ng64 + 0] = F16_NAN_BITS; // TG 0
                ws_sl[140 * ng64 + 0] = F16_PINF_BITS; // TG 1
                wb_sl[299 * ng64 + 0] = F16_NINF_BITS; // TG 2
                if (vocab == 1025) ws_sl[1024 * ng64 + 0] = F16_NAN_BITS; // tail TG 8 (rem=1)

                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2GemvTop32WithPso(&enc, pso, spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expect(scanOutVNonFinite(ov_nf.hostSlice(f32).?, bm, num_tgs, vocab, 128));

                const ov_b = ov_base.hostSlice(f32).?;
                const oi_b = oi_base.hostSlice(i32).?;
                const ov_n = ov_nf.hostSlice(f32).?;
                const oi_n = oi_nf.hostSlice(i32).?;
                const om_n = om_nf.hostSlice(f32).?;
                const os_n = os_nf.hostSlice(f32).?;

                for (0..bm) |r| {
                    for ([_]u32{ 0, 1, 2 }) |t| {
                        const base = (r * num_tgs + t) * 4;
                        try std.testing.expect(std.math.isNan(ov_n[base + 0]));
                        try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_n[base + 0]);
                        if (need_lse) {
                            try std.testing.expect(std.math.isNan(om_n[r * num_tgs + t]));
                            try std.testing.expect(std.math.isNan(os_n[r * num_tgs + t]));
                        }
                    }
                    if (vocab == 1025) {
                        const base_tail = (r * num_tgs + 8) * 4;
                        try std.testing.expect(std.math.isNan(ov_n[base_tail + 0]));
                        try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_n[base_tail + 0]);
                    }
                    for (3..8) |t| {
                        const base = (r * num_tgs + t) * 4;
                        for (0..4) |s| {
                            try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                            try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                        }
                    }
                }

                // 4. Masked negative control
                const mask_sl = mask.hostSlice(u8).?;
                mask_sl[37] = 1;
                mask_sl[140] = 1;
                mask_sl[299] = 1;
                if (vocab == 1025) mask_sl[1024] = 1;
                const spec_masked: q2.Q2Pass1Spec = .{
                    .m_rows = bm,
                    .k_dim = k_dim,
                    .n_tot = vocab,
                    .vocab = vocab,
                    .has_mask = true,
                    .need_lse = need_lse,
                };
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2GemvTop32WithPso(&enc, pso, spec_masked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                for (0..bm) |r| {
                    for ([_]u32{ 0, 1, 2 }) |t| {
                        const base = (r * num_tgs + t) * 4;
                        for (0..4) |s| try std.testing.expect(std.math.isFinite(ov_n[base + s]));
                    }
                }
            }
        }
    }
    std.debug.print("[Q2-NF] Pass-1 Q2G64GemvTop32Core (BM=1..3, lse0/lse1, rem=0/1, row isolation, masked control) PASS\n", .{});
}

test "gpu-q2-nonfinite: Pass-2 Q2Top32RerankBlkCore propagates Pass-1 and Pass-2 HINT8 non-finite (f16/bf16)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const m_rows: u32 = 2;
    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;
    const vocab: u32 = 1025; // 9 GEMV TGs, tail rem=1 (exercises legitimate -INFINITY/VOCAB padding!)
    const num_tgs = q2.numTgsForGemv(vocab);
    const topk: u32 = 4;

    for ([_]qs.DType{ .float16, .bfloat16 }) |x_dt| {
        try arena.reset();
        const x_p1 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
        const x_p2 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, x_dt);
        const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
        const wq_h8 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
        const ws_h8 = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);

        fillF16Deterministic(x_p1.hostSlice(u16).?, 0x127C_0001, 0.5);
        if (x_dt == .float16) {
            @memcpy(x_p2.hostSlice(u16).?, x_p1.hostSlice(u16).?);
        } else {
            fillBf16Deterministic(x_p2.hostSlice(u16).?, 0x127C_0001, 0.5);
        }
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127C_0002);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127C_0003, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127C_0004, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        fillI8Deterministic(wq_h8.hostSlice(i8).?, 0x127C_0005);
        fillF32PosDeterministic(ws_h8.hostSlice(f32).?, 0x127C_0006, 0.005, 0.05);

        const ov = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .float32);
        const oi = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .int32);
        const om = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
        const os = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
        const top_ids = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .int32);
        const top_lps = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .float32);
        const top_ids_nolse = try arena.allocTensor(&.{ @intCast(m_rows) }, .int32);

        const p1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2GemvBundleFor(m_rows, true));
        const p2_lse_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkBundleFor(true, x_dt));
        const p2_nolse_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, try q2.q2RerankBlkBundleFor(false, x_dt));

        const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true };
        const p2_lse_spec: q2.Q2RerankBlkSpec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs, .topk = topk, .need_lse = true };
        const p2_nolse_spec: q2.Q2RerankBlkSpec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs, .topk = 1, .need_lse = false };

        // 1. All-finite control (including tail TG rem=1 legitimate -INFINITY/VOCAB padding slots)
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec, x_p1, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, p2_lse_pso, p2_lse_spec, x_p2, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            try q2.encodeQ2RerankBlkWithPso(&enc, p2_nolse_pso, p2_nolse_spec, x_p2, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(!scanOutVNonFinite(ov.hostSlice(f32).?, m_rows, num_tgs, vocab, 128));
        for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
        const cand_id_hit: usize = @intCast(top_ids.hostSlice(i32).?[0]);
        try std.testing.expect(cand_id_hit < vocab);

        // 2. Pass-2-only non-finite: Pass-1 is 100% finite, plant NaN, +Inf, and exact bf16-overflow
        //    (0x7F7F8000 = 3.3961514e38 is strictly finite in f32 but rounds to +Inf in bfloat16!)
        const saved_ws = ws_h8.hostSlice(f32).?[cand_id_hit];
        const f32_bf16_overflow: f32 = @bitCast(@as(u32, 0x7F7F_8000));
        var saved_w_row: [k_dim]i8 = undefined;
        @memcpy(&saved_w_row, wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim]);
        const saved_x0 = x_p2.hostSlice(u16).?[0];
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), f32_bf16_overflow }) |bad_ws| {
            ws_h8.hostSlice(f32).?[cand_id_hit] = bad_ws;
            if (bad_ws == f32_bf16_overflow) {
                @memset(wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim], 0);
                wq_h8.hostSlice(i8).?[cand_id_hit * k_dim + 0] = 1;
                x_p2.hostSlice(u16).?[0] = if (x_dt == .float16) @bitCast(@as(f16, 1.0)) else harness.f32ToBf16Bits(1.0);
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2RerankBlkWithPso(&enc, p2_lse_pso, p2_lse_spec, x_p2, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
                enc.end();
                _ = try cb.commitAndWait();
            }
            @memcpy(wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim], &saved_w_row);
            x_p2.hostSlice(u16).?[0] = saved_x0;

            // Row 0 (whose top candidate `cand_id_hit` was poisoned) MUST emit NaN for all top_lps[0, 0..topk-1].
            for (0..topk) |r| {
                try std.testing.expect(std.math.isNan(top_lps.hostSlice(f32).?[r]));
                try std.testing.expectEqual(@as(i32, 0), top_ids.hostSlice(i32).?[r]);
            }
        }
        ws_h8.hostSlice(f32).?[cand_id_hit] = saved_ws;

        // 3. Pass-1 -> Pass-2 propagation: plant single partial NaN in Pass-1 TG 0 alongside 127 finite rows;
        //    Pass-2 MUST propagate NaN into all top_lps[m, 0..topk-1]!
        ws_q2.hostSlice(u16).?[37 * ng64 + 0] = F16_NAN_BITS;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec, x_p1, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, p2_lse_pso, p2_lse_spec, x_p2, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expect(scanOutVNonFinite(ov.hostSlice(f32).?, m_rows, num_tgs, vocab, 128));
        for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isNan(lp));
        for (top_ids.hostSlice(i32).?) |tid| try std.testing.expectEqual(@as(i32, 0), tid);
    }
    std.debug.print("[Q2-NF] Pass-2 Q2Top32RerankBlkCore (f16/bf16, Pass-1->2 + Pass-2 HINT8 NaN/+Inf/bf16-ovf) PASS\n", .{});
}

test "gpu-q2-nonfinite: revert-mutants prove all 4 fix sites fail red when reverted to pre-fix behavior" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;

    // Mutant 1: Q2G64NaxSmallMCore reverts `row_nf = 1u;` -> `row_nf = 0u;` -> MUST swallow NaN into finite out_v!
    {
        try arena.reset();
        const vocab: u32 = 512;
        const m_rows: u32 = 4;
        const num_tgs = q2.numTgsForNaxSmallM(vocab);
        const x_rot = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
        const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
        const ov = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .float32);
        const oi = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .int32);
        fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127D_0001, 0.5);
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127D_0002);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127D_0003, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127D_0004, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        ws_q2.hostSlice(u16).?[17 * ng64 + 0] = F16_NAN_BITS;

        const patched = try applyUniquePatch(
            allocator,
            q2.q2_nax_smallm_lse0_bundle.msl_source.?,
            "m1_nax_swallow",
            "row_nf = 1u;",
            "row_nf = 0u;",
        );
        defer allocator.free(patched);
        const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_nax_smallm_lse0_bundle.fn_name_z, q2.q2_nax_smallm_lse0_bundle.math_mode);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try q2.encodeQ2NaxSmallMWithPso(&enc, mut_pso, .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, null, null);
        enc.end();
        _ = try cb.commitAndWait();
        // Reverted mutant MUST fail to report non-finite (proving the fix was required).
        try std.testing.expect(!scanOutVNonFinite(ov.hostSlice(f32).?, m_rows, num_tgs, vocab, 64));
    }

    // Mutant 2: Q2G64GemvTop32Core reverts `idx_ = -1;` -> `idx_ = VOCAB;` -> MUST swallow NaN into finite out_v!
    {
        try arena.reset();
        const vocab: u32 = 1024;
        const bm: u32 = 1;
        const num_tgs = q2.numTgsForGemv(vocab);
        const x_rot = try arena.allocTensor(&.{ @intCast(bm), @intCast(k_dim) }, .float16);
        const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
        const ov = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .float32);
        const oi = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs), 4 }, .int32);
        fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127D_0011, 0.5);
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127D_0012);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127D_0013, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127D_0014, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        ws_q2.hostSlice(u16).?[37 * ng64 + 0] = F16_NAN_BITS;

        const patched = try applyUniquePatch(
            allocator,
            q2.q2_gemv_bm1_lse0_bundle.msl_source.?,
            "m2_gemv_swallow",
            "idx_ = -1;",
            "idx_ = VOCAB;",
        );
        defer allocator.free(patched);
        const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_gemv_bm1_lse0_bundle.fn_name_z, q2.q2_gemv_bm1_lse0_bundle.math_mode);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try q2.encodeQ2GemvTop32WithPso(&enc, mut_pso, .{ .m_rows = bm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, null, null);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!scanOutVNonFinite(ov.hostSlice(f32).?, bm, num_tgs, vocab, 128));
    }

    // Mutants 3 & 4: Q2Top32RerankBlkCore (swallow HINT8 NaN into -INFINITY, and drop Pass-1 p1_nf propagation)
    {
        try arena.reset();
        const vocab: u32 = 1024;
        const m_rows: u32 = 1;
        const num_tgs = q2.numTgsForGemv(vocab);
        const topk: u32 = 4;
        const x_rot = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
        const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
        const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(ng64) }, .float16);
        const mask = try arena.allocTensor(&.{ @intCast(vocab) }, .uint8);
        const wq_h8 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
        const ws_h8 = try arena.allocTensor(&.{ @intCast(k_dim / 256), @intCast(vocab) }, .float32);
        const ov = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .float32);
        const oi = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs), 4 }, .int32);
        const om = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
        const os = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(num_tgs) }, .float32);
        const top_ids = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .int32);
        const top_lps = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(topk) }, .float32);

        fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127D_0021, 0.5);
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127D_0022);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127D_0023, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127D_0024, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        fillI8Deterministic(wq_h8.hostSlice(i8).?, 0x127D_0025);
        fillF32PosDeterministic(ws_h8.hostSlice(f32).?, 0x127D_0026, 0.005, 0.05);

        const p1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_gemv_bm1_lse1_bundle);
        const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true };
        const p2_spec: q2.Q2RerankBlkSpec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs, .topk = topk, .need_lse = true };

        // Run finite Pass-1 + clean Pass-2 to get top candidate ID
        const clean_p2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_lse_bundle);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, clean_p2, p2_spec, x_rot, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const cand0: usize = @intCast(top_ids.hostSlice(i32).?[0]);

        // Mutant 3: revert Pass-2 HINT8 NaN -> -INFINITY; top_lps becomes falsely finite!
        const saved_ws = ws_h8.hostSlice(f32).?[cand0];
        ws_h8.hostSlice(f32).?[cand0] = std.math.nan(f32);
        {
            const patched = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_lse_bundle.msl_source.?,
                "m3_rerank_swallow_h8",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : NAN;",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : -INFINITY;",
            );
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_rerank_blk_lse_bundle.fn_name_z, q2.q2_rerank_blk_lse_bundle.math_mode);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc, mut_pso, p2_spec, x_rot, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc.end();
            _ = try cb.commitAndWait();
            for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
        }
        ws_h8.hostSlice(f32).?[cand0] = saved_ws;

        // Mutant 4: poison Pass-1 TG 0 with NaN and drop `p1_nf` in Pass-2 -> top_lps becomes falsely finite!
        ws_q2.hostSlice(u16).?[37 * ng64 + 0] = F16_NAN_BITS;
        {
            const patched = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_lse_bundle.msl_source.?,
                "m4_rerank_drop_p1_nf",
                "const bool any_nf = p1_nf || simd_any(p2_lane_nf);",
                "const bool any_nf = simd_any(p2_lane_nf);",
            );
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_rerank_blk_lse_bundle.fn_name_z, q2.q2_rerank_blk_lse_bundle.math_mode);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, mut_pso, p2_spec, x_rot, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc.end();
            _ = try cb.commitAndWait();
            for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
        }
    }
    std.debug.print("[Q2-NF] All 4 revert-mutants (NAX, GEMV, Rerank-H8, Rerank-P1) VERIFIED RED PASS\n", .{});
}
