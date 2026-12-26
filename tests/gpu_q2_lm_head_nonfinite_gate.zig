// SPDX-License-Identifier: Apache-2.0
//! GPU Regression & Single-Site Revert-Mutant Gate for `davidtai/turbonax#127`:
//! `q2_lm_head_core.qkh.hpp` MUST NOT swallow partial NaN/Inf logits into `-INFINITY`
//! and MUST emit the out-of-range `VOCAB` sentinel (never token `0`) on Pass-2 non-finite.
//!
//! Finite-path parity against `main`'s reference kernel is verified by `gpu-issue38-parity`
//! (`tests/gpu_issue38_q2_lm_head_parity.zig`).
//!
//! Covers all 3 cores across every served variant (`lse0`/`lse1`, `BM=1..3`, `f16`/`bf16`,
//! `rem=0` & tail `rem=1`, direct active `-Inf`, finite `f16` dequant overflow, `f32`-to-`bf16`
//! overflow, masked Pass-1+Pass-2 negative controls, and per-row isolation):
//!   1. `Q2G64NaxSmallMCore` (`lse0`/`lse1`, `M=4`, `vocab=512` & tail `vocab=513`, per-row isolation)
//!   2. `Q2G64GemvTop32Core` (`BM=1,2,3` x `lse0`/`lse1`, `vocab=1024` & tail `vocab=1025`, per-row isolation)
//!   3. `Q2Top32RerankBlkCore` (`lse`/`nolse_k16`, `f16`/`bf16`, Pass-1 -> Pass-2 + Pass-2-only NaN/+Inf/-Inf/bf16-ovf, `top_ids == vocab`, masked Pass-1+Pass-2 control)
//!   4. 10 single-site compiled revert-mutants covering every detection and output-poisoning site.

const std = @import("std");
const qs = @import("quicksilver");
const nax_int8 = @import("turbonax_nax_int8");
const q2 = nax_int8.q2_lm_head;
const harness = @import("gpu_gate_harness.zig");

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

/// Set group 0 (`k = 0..63`) of every row in `x_rot [rows, k_dim]` to strictly positive `f16`
/// values (`[0.125, 0.5]`) so planting `ws = 0.0, wb = -Inf` (or `+Inf`) produces an exact
/// `-Inf` (or `+Inf`) dot-product logit rather than accidental `NaN` from mixed-sign sums.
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

test "gpu-q2-nonfinite: Pass-1 Q2G64NaxSmallMCore propagates NaN/+Inf/-Inf/f16-ovf with row isolation" {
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
            forceGroup0PositiveF16(x_rot.hostSlice(u16).?, m_rows, k_dim, 0x127A_1001 + vocab);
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

            // 2. Per-row isolation on M=4: poison x_rot row 1 ONLY -> row 1 is non-finite while
            //    rows 0, 2, 3 remain 0-ULP bit-identical to the finite baseline.
            if (vocab == 512) {
                const saved_x = x_rot.hostSlice(u16).?[1 * k_dim + 0];
                x_rot.hostSlice(u16).?[1 * k_dim + 0] = F16_NAN_BITS;
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try q2.encodeQ2NaxSmallMWithPso(&enc, pso, spec_unmasked, x_rot, wq_q2, ws_q2, wb_q2, mask, ov_nf, oi_nf, if (need_lse) om_nf else null, if (need_lse) os_nf else null);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                x_rot.hostSlice(u16).?[1 * k_dim + 0] = saved_x;

                try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 0, num_tgs, vocab, 64));
                try std.testing.expect(scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 1, num_tgs, vocab, 64));
                try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 2, num_tgs, vocab, 64));
                try std.testing.expect(!scanRowOutVNonFinite(ov_nf.hostSlice(f32).?, 3, num_tgs, vocab, 64));
                for ([_]usize{ 0, 2, 3 }) |r| {
                    for (0..num_tgs * 4) |idx| {
                        const off = r * num_tgs * 4 + idx;
                        try std.testing.expectEqual(@as(u32, @bitCast(ov_base.hostSlice(f32).?[off])), @as(u32, @bitCast(ov_nf.hostSlice(f32).?[off])));
                        try std.testing.expectEqual(oi_base.hostSlice(i32).?[off], oi_nf.hostSlice(i32).?[off]);
                    }
                    if (need_lse) {
                        for (0..num_tgs) |t| {
                            const off = r * num_tgs + t;
                            try std.testing.expectEqual(@as(u32, @bitCast(om_base.hostSlice(f32).?[off])), @as(u32, @bitCast(om_nf.hostSlice(f32).?[off])));
                            try std.testing.expectEqual(@as(u32, @bitCast(os_base.hostSlice(f32).?[off])), @as(u32, @bitCast(os_nf.hostSlice(f32).?[off])));
                        }
                    }
                }
            }

            // 3. Plant isolated non-finite rows across TGs 0..3 (and tail TG 8 when vocab=513):
            //    - TG 0 (row 17):  NaN via ws = NaN
            //    - TG 1 (row 81):  direct active +Inf via ws = 0, wb = +Inf, x_g0 > 0
            //    - TG 2 (row 145): direct active -Inf via ws = 0, wb = -Inf, x_g0 > 0 (never NaN)
            //    - TG 3 (row 209): purely finite f16 dequant overflow (`3 * 65504 + 65504 -> half(+Inf)`)
            //    (Note: f32-to-bf16 overflow >= 3.396e38 is unreachable from finite f16 Pass-1 inputs
            //     and is tested directly in Pass 2 where ws_h8 is f32.)
            const wq_sl = wq_q2.hostSlice(u8).?;
            const ws_sl = ws_q2.hostSlice(u16).?;
            const wb_sl = wb_q2.hostSlice(u16).?;
            ws_sl[17 * ng64 + 0] = F16_NAN_BITS;
            ws_sl[81 * ng64 + 0] = F16_ZERO_BITS;
            wb_sl[81 * ng64 + 0] = F16_PINF_BITS;
            ws_sl[145 * ng64 + 0] = F16_ZERO_BITS;
            wb_sl[145 * ng64 + 0] = F16_NINF_BITS;
            @memset(wq_sl[209 * (k_dim / 4) ..][0..16], 0xFF); // q = 3 for all 64 elems in group 0
            ws_sl[209 * ng64 + 0] = F16_MAX_FINITE_BITS;
            wb_sl[209 * ng64 + 0] = F16_MAX_FINITE_BITS;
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
            const om_b = om_base.hostSlice(f32).?;
            const os_b = os_base.hostSlice(f32).?;
            const ov_n = ov_nf.hostSlice(f32).?;
            const oi_n = oi_nf.hostSlice(i32).?;
            const om_n = om_nf.hostSlice(f32).?;
            const os_n = os_nf.hostSlice(f32).?;

            for (0..m_rows) |r| {
                // Poisoned TGs 0, 1, 2, 3 (and tail TG 8): slot 0 MUST be +Inf (never NaN) / 0; LSE must be +Inf.
                for ([_]u32{ 0, 1, 2, 3 }) |t| {
                    const base = (r * num_tgs + t) * 4;
                    try std.testing.expect(std.math.isPositiveInf(ov_n[base + 0]));
                    try std.testing.expect(!std.math.isNan(ov_n[base + 0]));
                    try std.testing.expectEqual(@as(i32, 0), oi_n[base + 0]);
                    if (need_lse) {
                        try std.testing.expect(std.math.isPositiveInf(om_n[r * num_tgs + t]));
                        try std.testing.expect(std.math.isPositiveInf(os_n[r * num_tgs + t]));
                    }
                }
                if (vocab == 513) {
                    const base_tail = (r * num_tgs + 8) * 4;
                    try std.testing.expect(std.math.isPositiveInf(ov_n[base_tail + 0]));
                    try std.testing.expect(!std.math.isNan(ov_n[base_tail + 0]));
                    try std.testing.expectEqual(@as(i32, 0), oi_n[base_tail + 0]);
                }
                // Unaffected TGs 4..7 MUST remain 0-ULP bit-identical to the finite baseline.
                for (4..8) |t| {
                    const base = (r * num_tgs + t) * 4;
                    for (0..4) |s| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                        try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                    }
                    if (need_lse) {
                        try std.testing.expectEqual(@as(u32, @bitCast(om_b[r * num_tgs + t])), @as(u32, @bitCast(om_n[r * num_tgs + t])));
                        try std.testing.expectEqual(@as(u32, @bitCast(os_b[r * num_tgs + t])), @as(u32, @bitCast(os_n[r * num_tgs + t])));
                    }
                }
            }

            // 4. Masked negative control: masking the non-finite rows suppresses poisoning completely.
            const mask_sl = mask.hostSlice(u8).?;
            mask_sl[17] = 1;
            mask_sl[81] = 1;
            mask_sl[145] = 1;
            mask_sl[209] = 1;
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
                for ([_]u32{ 0, 1, 2, 3 }) |t| {
                    const base = (r * num_tgs + t) * 4;
                    for (0..4) |s| try std.testing.expect(std.math.isFinite(ov_n[base + s]));
                    if (need_lse) {
                        try std.testing.expect(std.math.isFinite(om_n[r * num_tgs + t]));
                        try std.testing.expect(std.math.isFinite(os_n[r * num_tgs + t]));
                    }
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
                // Unaffected TGs 5..7 match baseline 0-ULP including LSE.
                for (5..8) |t| {
                    const base = (r * num_tgs + t) * 4;
                    for (0..4) |s| {
                        try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                        try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                    }
                    if (need_lse) {
                        try std.testing.expectEqual(@as(u32, @bitCast(om_b[r * num_tgs + t])), @as(u32, @bitCast(om_n[r * num_tgs + t])));
                        try std.testing.expectEqual(@as(u32, @bitCast(os_b[r * num_tgs + t])), @as(u32, @bitCast(os_n[r * num_tgs + t])));
                    }
                }
            }
        }
    }
    std.debug.print("[Q2-NF] Pass-1 Q2G64NaxSmallMCore (lse0/lse1, rem=0/1, direct -Inf, f16-ovf, row isolation, masked control) PASS\n", .{});
}

test "gpu-q2-nonfinite: Pass-1 Q2G64GemvTop32Core propagates NaN/+Inf/-Inf across BM=1..3 with row isolation" {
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
                // Strictly positive group-0 x_rot guarantees `sx = sum(x_g0) > 0` for every row `0..bm-1`,
                // so `ws = 0, wb = -Inf` produces an exact active `-Inf` logit (never `+Inf` or `NaN`).
                forceGroup0PositiveF16(x_rot.hostSlice(u16).?, bm, k_dim, 0x127B_2001 + bm * 17 + vocab);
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
                    for ([_]usize{ 0, 2 }) |r| {
                        for (0..num_tgs * 4) |idx| {
                            const off = r * num_tgs * 4 + idx;
                            try std.testing.expectEqual(@as(u32, @bitCast(ov_base.hostSlice(f32).?[off])), @as(u32, @bitCast(ov_nf.hostSlice(f32).?[off])));
                            try std.testing.expectEqual(oi_base.hostSlice(i32).?[off], oi_nf.hostSlice(i32).?[off]);
                        }
                    }
                }

                // 3. Partial single-row weight NaN, direct +Inf, and direct -Inf alongside 127 finite rows per TG
                const ws_sl = ws_q2.hostSlice(u16).?;
                const wb_sl = wb_q2.hostSlice(u16).?;
                ws_sl[37 * ng64 + 0] = F16_NAN_BITS; // TG 0: NaN
                ws_sl[140 * ng64 + 0] = F16_ZERO_BITS; // TG 1: direct +Inf (sx > 0)
                wb_sl[140 * ng64 + 0] = F16_PINF_BITS;
                ws_sl[299 * ng64 + 0] = F16_ZERO_BITS; // TG 2: direct -Inf (sx > 0)
                wb_sl[299 * ng64 + 0] = F16_NINF_BITS;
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
                const om_b = om_base.hostSlice(f32).?;
                const os_b = os_base.hostSlice(f32).?;
                const ov_n = ov_nf.hostSlice(f32).?;
                const oi_n = oi_nf.hostSlice(i32).?;
                const om_n = om_nf.hostSlice(f32).?;
                const os_n = os_nf.hostSlice(f32).?;

                for (0..bm) |r| {
                    for ([_]u32{ 0, 1, 2 }) |t| {
                        const base = (r * num_tgs + t) * 4;
                        try std.testing.expect(std.math.isPositiveInf(ov_n[base + 0]));
                        try std.testing.expect(!std.math.isNan(ov_n[base + 0]));
                        try std.testing.expectEqual(@as(i32, 0), oi_n[base + 0]);
                        if (need_lse) {
                            try std.testing.expect(std.math.isPositiveInf(om_n[r * num_tgs + t]));
                            try std.testing.expect(std.math.isPositiveInf(os_n[r * num_tgs + t]));
                        }
                    }
                    if (vocab == 1025) {
                        const base_tail = (r * num_tgs + 8) * 4;
                        try std.testing.expect(std.math.isPositiveInf(ov_n[base_tail + 0]));
                        try std.testing.expect(!std.math.isNan(ov_n[base_tail + 0]));
                        try std.testing.expectEqual(@as(i32, 0), oi_n[base_tail + 0]);
                    }
                    for (3..8) |t| {
                        const base = (r * num_tgs + t) * 4;
                        for (0..4) |s| {
                            try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                            try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                        }
                        if (need_lse) {
                            try std.testing.expectEqual(@as(u32, @bitCast(om_b[r * num_tgs + t])), @as(u32, @bitCast(om_n[r * num_tgs + t])));
                            try std.testing.expectEqual(@as(u32, @bitCast(os_b[r * num_tgs + t])), @as(u32, @bitCast(os_n[r * num_tgs + t])));
                        }
                    }
                }

                // 4. Masked negative control: masked rows stay finite AND unaffected TGs 3..7 match
                //    baseline 0-ULP including out_max and out_sum.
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
                        if (need_lse) {
                            try std.testing.expect(std.math.isFinite(om_n[r * num_tgs + t]));
                            try std.testing.expect(std.math.isFinite(os_n[r * num_tgs + t]));
                        }
                    }
                    for (3..8) |t| {
                        const base = (r * num_tgs + t) * 4;
                        for (0..4) |s| {
                            try std.testing.expectEqual(@as(u32, @bitCast(ov_b[base + s])), @as(u32, @bitCast(ov_n[base + s])));
                            try std.testing.expectEqual(oi_b[base + s], oi_n[base + s]);
                        }
                        if (need_lse) {
                            try std.testing.expectEqual(@as(u32, @bitCast(om_b[r * num_tgs + t])), @as(u32, @bitCast(om_n[r * num_tgs + t])));
                            try std.testing.expectEqual(@as(u32, @bitCast(os_b[r * num_tgs + t])), @as(u32, @bitCast(os_n[r * num_tgs + t])));
                        }
                    }
                }
            }
        }
    }
    std.debug.print("[Q2-NF] Pass-1 Q2G64GemvTop32Core (BM=1..3, lse0/lse1, rem=0/1, direct -Inf, row isolation, masked LSE match) PASS\n", .{});
}

test "gpu-q2-nonfinite: Pass-2 Q2Top32RerankBlkCore propagates Pass-1 and Pass-2 HINT8 non-finite (lse & nolse_k16, f16/bf16)" {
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
        forceGroup0PositiveF16(x_p1.hostSlice(u16).?, m_rows, k_dim, 0x127C_1001);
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
        for (top_ids.hostSlice(i32).?) |tid| try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(vocab)));
        for (top_ids_nolse.hostSlice(i32).?) |tid| try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(vocab)));
        // Pick from nolse_k16's winner so the candidate is guaranteed to be in both Pass-1 top-16 and top-32.
        const cand_id_hit: usize = @intCast(top_ids_nolse.hostSlice(i32).?[0]);

        // 2. Pass-2-only non-finite: Pass-1 is 100% finite; plant NaN, +Inf, direct active -Inf,
        //    and exact f32-to-bf16 overflow (0x7F7F8000 = 3.3961514e38, finite f32 -> bf16 +Inf).
        //    Assert BOTH LSE (`top_lps == NaN`, `top_ids == VOCAB`) AND `nolse_k16` (`top_ids_nolse == VOCAB`)!
        const saved_ws = ws_h8.hostSlice(f32).?[cand_id_hit];
        const f32_bf16_overflow: f32 = @bitCast(@as(u32, 0x7F7F_8000));
        var saved_w_row: [k_dim]i8 = undefined;
        @memcpy(&saved_w_row, wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim]);
        const saved_x0 = x_p2.hostSlice(u16).?[0];
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), f32_bf16_overflow }) |bad_ws| {
            ws_h8.hostSlice(f32).?[cand_id_hit] = bad_ws;
            // For +Inf, -Inf, and bf16 overflow, force dot(x_p2[0], w_h8[cand_id_hit]) == +1.0
            // so `fma(+1.0, bad_ws, 0.0)` produces exact `+Inf`, `-Inf`, or `0x7F7F8000`.
            if (!std.math.isNan(bad_ws)) {
                @memset(wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim], 0);
                wq_h8.hostSlice(i8).?[cand_id_hit * k_dim + 0] = 1;
                x_p2.hostSlice(u16).?[0] = if (x_dt == .float16) @bitCast(@as(f16, 1.0)) else harness.f32ToBf16Bits(1.0);
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2RerankBlkWithPso(&enc, p2_lse_pso, p2_lse_spec, x_p2, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
                try q2.encodeQ2RerankBlkWithPso(&enc, p2_nolse_pso, p2_nolse_spec, x_p2, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
                enc.end();
                _ = try cb.commitAndWait();
            }
            @memcpy(wq_h8.hostSlice(i8).?[cand_id_hit * k_dim .. (cand_id_hit + 1) * k_dim], &saved_w_row);
            x_p2.hostSlice(u16).?[0] = saved_x0;

            for (0..topk) |r| {
                try std.testing.expect(std.math.isNan(top_lps.hostSlice(f32).?[r]));
                try std.testing.expectEqual(@as(i32, @intCast(vocab)), top_ids.hostSlice(i32).?[r]);
            }
            try std.testing.expectEqual(@as(i32, @intCast(vocab)), top_ids_nolse.hostSlice(i32).?[0]);
        }
        ws_h8.hostSlice(f32).?[cand_id_hit] = saved_ws;

        // 3. Pass-1 -> Pass-2 propagation: plant single partial NaN in Pass-1 TG 0 alongside 127 finite rows;
        //    BOTH LSE (`top_lps == NaN`, `top_ids == VOCAB`) AND `nolse_k16` (`top_ids_nolse == VOCAB`) must fail closed!
        ws_q2.hostSlice(u16).?[37 * ng64 + 0] = F16_NAN_BITS;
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
        try std.testing.expect(scanOutVNonFinite(ov.hostSlice(f32).?, m_rows, num_tgs, vocab, 128));
        for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isNan(lp));
        for (top_ids.hostSlice(i32).?) |tid| try std.testing.expectEqual(@as(i32, @intCast(vocab)), tid);
        for (top_ids_nolse.hostSlice(i32).?) |tid| try std.testing.expectEqual(@as(i32, @intCast(vocab)), tid);

        // 4. Combined Pass-1 + Pass-2 masked negative control: mask poisoned row 37 AND all 128 rows
        //    of TG 4 (emitting legitimate -INFINITY/VOCAB); Pass-2 (LSE and nolse_k16) must stay finite
        //    with valid token IDs < vocab.
        const mask_sl = mask.hostSlice(u8).?;
        mask_sl[37] = 1;
        for (4 * 128 .. 5 * 128) |idx| mask_sl[idx] = 1;
        const p1_spec_masked: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = true, .need_lse = true };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec_masked, x_p1, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, p2_lse_pso, p2_lse_spec, x_p2, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            try q2.encodeQ2RerankBlkWithPso(&enc, p2_nolse_pso, p2_nolse_spec, x_p2, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // TG 4 (all 128 rows masked) and tail-TG padding slots (`rem=1`, slots 1..3) MUST emit
        // legitimate -INFINITY / vocab; every other valid slot (including TG 0 where only poisoned
        // row 37 is masked) MUST remain strictly finite across all `m_rows`.
        const ov_sl = ov.hostSlice(f32).?;
        const oi_sl = oi.hostSlice(i32).?;
        const rem = vocab % 128;
        const row_stride: usize = @as(usize, num_tgs) * 4;
        for (0..m_rows) |r| {
            for (0..num_tgs) |tg| {
                const valid_slots: usize = if (tg + 1 == num_tgs and rem > 0 and rem < 4) @as(usize, rem) else 4;
                for (0..4) |slot| {
                    const idx = r * row_stride + tg * 4 + slot;
                    if (tg == 4 or slot >= valid_slots) {
                        try std.testing.expect(std.math.isNegativeInf(ov_sl[idx]));
                        try std.testing.expectEqual(@as(i32, @intCast(vocab)), oi_sl[idx]);
                    } else {
                        try std.testing.expect(std.math.isFinite(ov_sl[idx]));
                    }
                }
            }
        }
        for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
        for (top_ids.hostSlice(i32).?) |tid| try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(vocab)));
        for (top_ids_nolse.hostSlice(i32).?) |tid| try std.testing.expect(tid >= 0 and tid < @as(i32, @intCast(vocab)));
    }
    std.debug.print("[Q2-NF] Pass-2 Q2Top32RerankBlkCore (lse & nolse_k16, f16/bf16, direct -Inf, VOCAB sentinel, masked P1+P2) PASS\n", .{});
}

test "gpu-q2-nonfinite: 10 single-site revert-mutants prove every detection and poison site fails red" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const k_dim: u32 = 256;
    const ng64: u32 = k_dim / 64;

    // Mutants 1 & 2: Q2G64NaxSmallMCore — (M1) `row_nf = 1u;` and (M2) `:468` `poison_slot` store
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

        const nax_patches = [_][3][]const u8{
            .{ "m1_nax_row_nf", "row_nf = 1u;", "row_nf = 0u;" },
            .{
                "m2_nax_poison_slot",
                "const bool poison_slot = tg_row_nonfinite && (lane == 0u);\n                b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? INFINITY : top_v;",
                "const bool poison_slot = false;\n                b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? INFINITY : top_v;",
            },
        };
        for (nax_patches) |mp| {
            const patched = try applyUniquePatch(allocator, q2.q2_nax_smallm_lse0_bundle.msl_source.?, mp[0], mp[1], mp[2]);
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_nax_smallm_lse0_bundle.fn_name_z, q2.q2_nax_smallm_lse0_bundle.math_mode);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2NaxSmallMWithPso(&enc, mut_pso, .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = false }, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, null, null);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expect(!scanOutVNonFinite(ov.hostSlice(f32).?, m_rows, num_tgs, vocab, 64));
        }
    }

    // Mutants 3 & 4: Q2G64GemvTop32Core — (M3) `val_ = fin_ ? cval_ : INFINITY;`, (M4) `is_nf` Pass-1 NaN/LSE poison contract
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
        const om = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);
        const os = try arena.allocTensor(&.{ @intCast(bm), @intCast(num_tgs) }, .float32);
        fillF16Deterministic(x_rot.hostSlice(u16).?, 0x127D_0011, 0.5);
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127D_0012);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127D_0013, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127D_0014, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        ws_q2.hostSlice(u16).?[37 * ng64 + 0] = F16_NAN_BITS;

        // M3: replacing in-band +Inf sentinel with -Inf silently swallows the NaN in TG 0.
        {
            const patched = try applyUniquePatch(
                allocator,
                q2.q2_gemv_bm1_lse0_bundle.msl_source.?,
                "m3_gemv_inf_sentinel",
                "val_ = fin_ ? cval_ : INFINITY;",
                "val_ = fin_ ? cval_ : -INFINITY;",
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

        // M4: exact Pass-1 contract on lse1 — clean kernel stores +Inf in ov[0]/om[0]/os[0] and 0 in oi[0];
        //     forcing is_nf=false leaves finite (wrong) om[0]/os[0].
        {
            const clean_lse1 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_gemv_bm1_lse1_bundle);
            const lse1_spec: q2.Q2Pass1Spec = .{ .m_rows = bm, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try q2.encodeQ2GemvTop32WithPso(&enc, clean_lse1, lse1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expect(std.math.isPositiveInf(ov.hostSlice(f32).?[0]));
                try std.testing.expect(!std.math.isNan(ov.hostSlice(f32).?[0]));
                try std.testing.expectEqual(@as(i32, 0), oi.hostSlice(i32).?[0]);
                try std.testing.expect(std.math.isPositiveInf(om.hostSlice(f32).?[0]));
                try std.testing.expect(std.math.isPositiveInf(os.hostSlice(f32).?[0]));
            }
            const patched = try applyUniquePatch(
                allocator,
                q2.q2_gemv_bm1_lse1_bundle.msl_source.?,
                "m4_gemv_poison_slot",
                "const bool is_nf = (as_type<uint>(top_v_0) == 0x7F800000u);\n            if constexpr (NEED_LSE) {",
                "const bool is_nf = false;\n            if constexpr (NEED_LSE) {",
            );
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_gemv_bm1_lse1_bundle.fn_name_z, q2.q2_gemv_bm1_lse1_bundle.math_mode);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, mut_pso, lse1_spec, x_rot, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expect(std.math.isPositiveInf(ov.hostSlice(f32).?[0]));
            try std.testing.expect(std.math.isFinite(om.hostSlice(f32).?[0]));
            try std.testing.expect(std.math.isFinite(os.hostSlice(f32).?[0]));
        }
    }

    // Mutants 6..10: Q2Top32RerankBlkCore single-site mutants
    {
        try arena.reset();
        const vocab: u32 = 1024;
        const m_rows: u32 = 1;
        const num_tgs = q2.numTgsForGemv(vocab);
        const topk: u32 = 4;
        const x_f16 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .float16);
        const x_bf16 = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(k_dim) }, .bfloat16);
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
        const top_ids_nolse = try arena.allocTensor(&.{ @intCast(m_rows) }, .int32);

        fillF16Deterministic(x_f16.hostSlice(u16).?, 0x127D_0021, 0.5);
        fillBf16Deterministic(x_bf16.hostSlice(u16).?, 0x127D_0021, 0.5);
        fillU8Deterministic(wq_q2.hostSlice(u8).?, 0x127D_0022);
        fillPositiveF16(ws_q2.hostSlice(u16).?, 0x127D_0023, 0.02, 0.2);
        fillF16Deterministic(wb_q2.hostSlice(u16).?, 0x127D_0024, 0.2);
        @memset(mask.hostSlice(u8).?, 0);
        fillI8Deterministic(wq_h8.hostSlice(i8).?, 0x127D_0025);
        fillF32PosDeterministic(ws_h8.hostSlice(f32).?, 0x127D_0026, 0.005, 0.05);

        const p1_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_gemv_bm1_lse1_bundle);
        const p1_spec: q2.Q2Pass1Spec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true };
        const p2_lse_spec: q2.Q2RerankBlkSpec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs, .topk = topk, .need_lse = true };
        const p2_nolse_spec: q2.Q2RerankBlkSpec = .{ .m_rows = m_rows, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs, .topk = 1, .need_lse = false };

        const clean_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_lse_bundle);
        const clean_k16_init = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_nolse_k16_bundle);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2GemvTop32WithPso(&enc, p1_pso, p1_spec, x_f16, wq_q2, ws_q2, wb_q2, mask, ov, oi, om, os);
            enc.memoryBarrierBuffers();
            try q2.encodeQ2RerankBlkWithPso(&enc, clean_lse, p2_lse_spec, x_f16, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            try q2.encodeQ2RerankBlkWithPso(&enc, clean_k16_init, p2_nolse_spec, x_f16, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const cand0: usize = @intCast(top_ids_nolse.hostSlice(i32).?[0]);

        // Mutant 6: single-site final `q2_gm` +Inf check (poison ONLY `om[0] = +Inf, os[0] = +Inf`
        //           while `ov` stays 100% finite so candidate path does not fire; clean catches it, mutant misses it!)
        const saved_om0 = om.hostSlice(f32).?[0];
        const saved_os0 = os.hostSlice(f32).?[0];
        om.hostSlice(f32).?[0] = std.math.inf(f32);
        os.hostSlice(f32).?[0] = std.math.inf(f32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc, clean_lse, p2_lse_spec, x_f16, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(@as(i32, @intCast(vocab)), top_ids.hostSlice(i32).?[0]);
            try std.testing.expect(std.math.isNan(top_lps.hostSlice(f32).?[0]));

            const patched = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_lse_bundle.msl_source.?,
                "m6_rerank_lse_q2_gm_check",
                "if (as_type<uint>(h8_max) == 0x7F800000u || as_type<uint>(q2_gm) == 0x7F800000u) {",
                "if (as_type<uint>(h8_max) == 0x7F800000u || false) {",
            );
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_rerank_blk_lse_bundle.fn_name_z, q2.q2_rerank_blk_lse_bundle.math_mode);
            var cb2 = try ctx.beginCommandBuffer(false);
            var enc2 = try cb2.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc2, mut_pso, p2_lse_spec, x_f16, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc2.end();
            _ = try cb2.commitAndWait();
            try std.testing.expect(top_ids.hostSlice(i32).?[0] < @as(i32, @intCast(vocab)));
            try std.testing.expect(std.math.isFinite(top_lps.hostSlice(f32).?[0]));
        }
        om.hostSlice(f32).?[0] = saved_om0;
        os.hostSlice(f32).?[0] = saved_os0;

        // Mutant 7: single-site candidate-loop `+Inf` passthrough in `nolse_k16` (restoring the old
        //           `isfinite(fv)` filter drops Pass-1's `(+Inf, 0)` poison and returns a valid token id < vocab!)
        const saved_ov0 = ov.hostSlice(f32).?[0];
        const saved_oi0 = oi.hostSlice(i32).?[0];
        ov.hostSlice(f32).?[0] = std.math.inf(f32);
        oi.hostSlice(i32).?[0] = 0;
        {
            const clean_k16 = try ctx.pipelines.getOrCompileBundle(ctx.dev, q2.q2_rerank_blk_nolse_k16_bundle);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc, clean_k16, p2_nolse_spec, x_f16, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(@as(i32, @intCast(vocab)), top_ids_nolse.hostSlice(i32).?[0]);

            const patched = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_nolse_k16_bundle.msl_source.?,
                "m7_rerank_k16_accept_inf",
                "if (uint(iv) < uint(VOCAB)) {\n                if (fv > lv7 || (fv == lv7 && iv < li7)) {",
                "if (isfinite(fv) && uint(iv) < uint(VOCAB)) {\n                if (fv > lv7 || (fv == lv7 && iv < li7)) {",
            );
            defer allocator.free(patched);
            const mut_pso = try ctx.pipelines.getOrCompile(ctx.dev, patched, q2.q2_rerank_blk_nolse_k16_bundle.fn_name_z, q2.q2_rerank_blk_nolse_k16_bundle.math_mode);
            var cb2 = try ctx.beginCommandBuffer(false);
            var enc2 = try cb2.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc2, mut_pso, p2_nolse_spec, x_f16, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc2.end();
            _ = try cb2.commitAndWait();
            try std.testing.expect(top_ids_nolse.hostSlice(i32).?[0] < @as(i32, @intCast(vocab)));

            // Mutant 5: single-site Phase-4 in-band `+Inf` candidate sentinel handoff in `nolse_k16`
            const p5 = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_nolse_k16_bundle.msl_source.?,
                "m5_rerank_cand_inf_sentinel",
                "const bool is_nf = (as_type<uint>(best) == 0x7F800000u);",
                "const bool is_nf = false;",
            );
            defer allocator.free(p5);
            const mut5 = try ctx.pipelines.getOrCompile(ctx.dev, p5, q2.q2_rerank_blk_nolse_k16_bundle.fn_name_z, q2.q2_rerank_blk_nolse_k16_bundle.math_mode);
            var cb5 = try ctx.beginCommandBuffer(false);
            var enc5 = try cb5.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc5, mut5, p2_nolse_spec, x_f16, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc5.end();
            _ = try cb5.commitAndWait();
            try std.testing.expect(top_ids_nolse.hostSlice(i32).?[0] < @as(i32, @intCast(vocab)));
        }
        ov.hostSlice(f32).?[0] = saved_ov0;
        oi.hostSlice(i32).?[0] = saved_oi0;

        // Mutants 8, 9 & 10: Pass-2 HINT8 NaN in (M8) f16 LSE, (M9) bf16 LSE, and (M10) f16 nolse_k16
        const saved_ws = ws_h8.hostSlice(f32).?[cand0];
        ws_h8.hostSlice(f32).?[cand0] = std.math.nan(f32);
        {
            // M8: f16 LSE Pass-2 HINT8 swallow
            const p8 = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_lse_bundle.msl_source.?,
                "m8_rerank_f16_h8_swallow",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : INFINITY;",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : -INFINITY;",
            );
            defer allocator.free(p8);
            const mut8 = try ctx.pipelines.getOrCompile(ctx.dev, p8, q2.q2_rerank_blk_lse_bundle.fn_name_z, q2.q2_rerank_blk_lse_bundle.math_mode);
            var cb8 = try ctx.beginCommandBuffer(false);
            var enc8 = try cb8.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc8, mut8, p2_lse_spec, x_f16, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc8.end();
            _ = try cb8.commitAndWait();
            for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
            try std.testing.expect(top_ids.hostSlice(i32).?[0] < @as(i32, @intCast(vocab)));

            // M9: bf16 LSE Pass-2 HINT8 swallow
            const p9 = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_lse_bf16_bundle.msl_source.?,
                "m9_rerank_bf16_h8_swallow",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : INFINITY;",
                "tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : -INFINITY;",
            );
            defer allocator.free(p9);
            const mut9 = try ctx.pipelines.getOrCompile(ctx.dev, p9, q2.q2_rerank_blk_lse_bf16_bundle.fn_name_z, q2.q2_rerank_blk_lse_bf16_bundle.math_mode);
            var cb9 = try ctx.beginCommandBuffer(false);
            var enc9 = try cb9.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc9, mut9, p2_lse_spec, x_bf16, wq_h8, ws_h8, ov, oi, om, os, top_ids, top_lps);
            enc9.end();
            _ = try cb9.commitAndWait();
            for (top_lps.hostSlice(f32).?) |lp| try std.testing.expect(std.math.isFinite(lp));
            try std.testing.expect(top_ids.hostSlice(i32).?[0] < @as(i32, @intCast(vocab)));

            // M10: nolse_k16 Pass-2 VOCAB sentinel reverted -> emits valid token id < vocab instead of VOCAB
            const p10 = try applyUniquePatch(
                allocator,
                q2.q2_rerank_blk_nolse_k16_bundle.msl_source.?,
                "m10_rerank_k16_vocab_sentinel",
                "b.qs__op_top_ids[m] = VOCAB;",
                "b.qs__op_top_ids[m] = 0;",
            );
            defer allocator.free(p10);
            const mut10 = try ctx.pipelines.getOrCompile(ctx.dev, p10, q2.q2_rerank_blk_nolse_k16_bundle.fn_name_z, q2.q2_rerank_blk_nolse_k16_bundle.math_mode);
            var cb10 = try ctx.beginCommandBuffer(false);
            var enc10 = try cb10.beginCompute();
            try q2.encodeQ2RerankBlkWithPso(&enc10, mut10, p2_nolse_spec, x_f16, wq_h8, ws_h8, ov, oi, null, null, top_ids_nolse, null);
            enc10.end();
            _ = try cb10.commitAndWait();
            try std.testing.expectEqual(@as(i32, 0), top_ids_nolse.hostSlice(i32).?[0]);
        }
        ws_h8.hostSlice(f32).?[cand0] = saved_ws;
    }
    std.debug.print("[Q2-NF] All 10 single-site revert-mutants (M1..M10) VERIFIED RED PASS\n", .{});
}
