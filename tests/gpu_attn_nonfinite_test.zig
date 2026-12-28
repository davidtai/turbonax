// SPDX-License-Identifier: Apache-2.0
//! GPU Non-Finite Propagation & Finite Bit-Parity Tests for Family 4 (Attention Split-Merge & Softmax):
//!   1. `QsaDecodeMergeCore` (`qsa_decode_core.qkh.hpp`)
//!   2. `QsaDecodePartsCore` + `QsaDecodeMergeCore` (`K=NaN` and all-scores `-Inf` via `Q=-Inf, K>0`)
//!   3. `QsaSmallSMergeCore` (`qsa_small_s_merge_core.qkh.hpp`, `NS=8` fast path and `NS=136` general path)
//!   4. `SparseDecodeMergeCore` (`qsa_bf16_decode_select_core.qkh.hpp`, `NS=65`)
//!   5. `SparseDecodePartsCore` + `SparseDecodeMergeCore` (`K=NaN` and `Q=-Inf, K>0`)
//!   6. `SparseGatherSdpaPrefillCore` (`qsa_bf16_core.qkh.hpp`, `K=NaN` and `Q=-Inf, K>0`)
//!   7. `Dflash2AttnMergeLoader` (`dflash2_map_hooks.qkh.hpp`)
//!   8. `Dflash2AttnPartCore` single-pass & split-K (`dflash2_attn_core.qkh.hpp`, `kb=NaN/+Inf` and `Q=-Inf, K>0`)
//!
//! Split into independent `test` blocks so each core and each Q=-Inf check can be verified RED on base
//! and GREEN on the fix independently.

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");

const BF16_QNAN: u16 = 0x7FC0;
const BF16_POS_INF: u16 = 0x7F80;
const BF16_NEG_INF: u16 = 0xFF80;
const BF16_POS_QUARTER: u16 = 0x3E80; // +0.25
const BF16_POS_ONE: u16 = 0x3F80; // +1.0

fn isBf16NonFinite(bits: u16) bool {
    return (bits & 0x7F80) == 0x7F80;
}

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

fn fillPaccPml(pacc: []f32, pml: []f32, rows: usize, ns: usize, d: usize, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (0..rows) |row| {
        for (0..ns) |sp| {
            const off = row * ns + sp;
            if ((sp & 3) == 0) {
                pml[off * 2 + 0] = -2.0 + r.float(f32) * 4.0;
                pml[off * 2 + 1] = 0.5 + r.float(f32) * 3.0;
                for (0..d) |c| pacc[off * d + c] = (r.float(f32) - 0.5) * 2.0;
            } else {
                pml[off * 2 + 0] = -3.0e38;
                pml[off * 2 + 1] = 0.0;
                for (0..d) |c| pacc[off * d + c] = 0.0;
            }
        }
    }
}

fn expectRowNonFinite(buf: []const u16, row_off: usize, d: usize, label: []const u8) !void {
    for (buf[row_off .. row_off + d], 0..) |bits, c| {
        if (!isBf16NonFinite(bits)) {
            std.debug.print("[FAIL {s}] c={d} got bf16=0x{x:0>4} (expected non-finite)\n", .{ label, c, bits });
            return error.TestUnexpectedResult;
        }
    }
}

const BAD_PML_CASES = [_]struct { label: []const u8, slot: usize, val: f32 }{
    .{ .label = "l=NaN", .slot = 1, .val = std.math.nan(f32) },
    .{ .label = "m=NaN", .slot = 0, .val = std.math.nan(f32) },
    .{ .label = "m=+Inf", .slot = 0, .val = std.math.inf(f32) },
    .{ .label = "l=+Inf", .slot = 1, .val = std.math.inf(f32) },
};

test "gpu-attn-nonfinite: QsaDecodeMergeCore propagates NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const plan = try qsa.decode.QsaDecodeSplitPlan.init(2048, 512, 4);
    const hq: usize = 16;
    const ns: usize = plan.n_splits;
    const d: usize = 256;
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);

    fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xF4_1001);
    const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
    defer allocator.free(pml_clean);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);
    for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

    for (BAD_PML_CASES) |tc| {
        @memcpy(pml.hostSlice(f32).?, pml_clean);
        pml.hostSlice(f32).?[(3 * ns + 16) * 2 + tc.slot] = tc.val;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 3) {
                try expectRowNonFinite(got, h * d, d, tc.label);
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaDecodeParts+Merge propagates K=NaN and Q=-Inf all-scores -Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const plan = try qsa.decode.QsaDecodeSplitPlan.init(2048, 512, 4);
    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const kv_len: usize = 2048;
    const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF4_1101);
    fillBf16Small(k.hostSlice(u16).?, 0xF4_1102);
    fillBf16Small(v.hostSlice(u16).?, 0xF4_1103);
    // Keep col=3 strictly positive across all keys so Q[h, col=3] = -Inf makes EVERY score -Inf.
    for (0..hkv * kv_len) |row| k.hostSlice(u16).?[row * d + 3] = BF16_POS_QUARTER;
    for (blocks.hostSlice(i32).?, 0..) |*bi, idx| bi.* = @intCast(idx);

    const runE2E = struct {
        fn go(c: *qs.Context, q_t: qs.Tensor, k_t: qs.Tensor, v_t: qs.Tensor, bl_t: qs.Tensor, pa_t: qs.Tensor, pm_t: qs.Tensor, o_t: qs.Tensor, pl: qsa.decode.QsaDecodeSplitPlan) !void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeParts(c.dev, &c.pipelines, &enc, .{ .q = q_t, .k = k_t, .v = v_t, .blocks = bl_t, .pacc = pa_t, .pml = pm_t, .scale = 1.0 / 16.0, .plan = pl });
            enc.memoryBarrierBuffers();
            _ = try qsa.decode.encodeDecodeMerge(c.dev, &c.pipelines, &enc, .{ .pacc = pa_t, .pml = pm_t, .out = o_t, .plan = pl });
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.go;

    try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, plan);
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);
    for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

    // Sub-case A: single visible key K=NaN in kvh=1 -> heads 8..15 non-finite, heads 0..7 bit-identical.
    {
        const k_idx: usize = (1 * kv_len + 137) * d + 5;
        const k_saved = k.hostSlice(u16).?[k_idx];
        k.hostSlice(u16).?[k_idx] = BF16_QNAN;
        try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, plan);
        k.hostSlice(u16).?[k_idx] = k_saved;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h >= 8) {
                try expectRowNonFinite(got, h * d, d, "QsaDecodeParts+Merge K=NaN");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }

    // Sub-case B: Q[h=2, col=3] = -Inf with K[..., col=3] > 0 -> all scores -Inf -> MUST be non-finite (proves Q check!).
    {
        const q_idx: usize = 2 * d + 3;
        const q_saved = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
        try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, plan);
        q.hostSlice(u16).?[q_idx] = q_saved;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 2) {
                try expectRowNonFinite(got, h * d, d, "QsaDecodeParts+Merge Q=-Inf all-scores -Inf");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaSmallSMergeCore NS=8 fast path propagates NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
    const ns: usize = 8;
    const hq: usize = 16;
    const ql: usize = 2;
    const d: usize = 256;
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

    fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_2008);
    const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
    defer allocator.free(pml_clean);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);

    for (BAD_PML_CASES) |tc| {
        @memcpy(pml.hostSlice(f32).?, pml_clean);
        const target_row: usize = 5 * ql + 1;
        pml.hostSlice(f32).?[(target_row * ns + 4) * 2 + tc.slot] = tc.val;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..(hq * ql)) |r| {
            if (r == target_row) {
                try expectRowNonFinite(got, r * d, d, tc.label);
            } else {
                try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaSmallSMergeCore NS=136 general path propagates NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
    const ns: usize = 136;
    const hq: usize = 16;
    const ql: usize = 2;
    const d: usize = 256;
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

    fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_2136);
    const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
    defer allocator.free(pml_clean);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);

    for (BAD_PML_CASES) |tc| {
        @memcpy(pml.hostSlice(f32).?, pml_clean);
        const target_row: usize = 5 * ql + 1;
        pml.hostSlice(f32).?[(target_row * ns + 132) * 2 + tc.slot] = tc.val;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..(hq * ql)) |r| {
            if (r == target_row) {
                try expectRowNonFinite(got, r * d, d, tc.label);
            } else {
                try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: SparseDecodeMergeCore propagates NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const ns: usize = 65;
    const d: usize = 256;
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);

    fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xF4_3001);
    const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
    defer allocator.free(pml_clean);

    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);

    for (BAD_PML_CASES) |tc| {
        @memcpy(pml.hostSlice(f32).?, pml_clean);
        pml.hostSlice(f32).?[(7 * ns + 64) * 2 + tc.slot] = tc.val;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 7) {
                try expectRowNonFinite(got, h * d, d, tc.label);
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: SparseDecodeParts+Merge propagates K=NaN and Q=-Inf all-scores -Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const kv_len: usize = 2049;
    const ns: usize = 65;
    const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, 1, 512 }, .int32);
    const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF4_3101);
    fillBf16Small(k.hostSlice(u16).?, 0xF4_3102);
    fillBf16Small(v.hostSlice(u16).?, 0xF4_3103);
    for (0..hkv * kv_len) |row| k.hostSlice(u16).?[row * d + 3] = BF16_POS_QUARTER;
    for (blocks.hostSlice(i32).?, 0..) |*bi, idx| bi.* = @intCast(idx);

    const opts: qsa.bf16.QsaGatherDecodePartialOptions = .{ .ratio = 4, .k_len = kv_len, .n_splits = ns, .scale = 1.0 / 16.0 };
    const runE2E = struct {
        fn go(c: *qs.Context, q_t: qs.Tensor, k_t: qs.Tensor, v_t: qs.Tensor, bl_t: qs.Tensor, pa_t: qs.Tensor, pm_t: qs.Tensor, o_t: qs.Tensor, op: qsa.bf16.QsaGatherDecodePartialOptions) !void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodePartial(c.dev, &c.pipelines, &enc, .{ .q = q_t, .k = k_t, .v = v_t, .blocks = bl_t, .pacc = pa_t, .pml = pm_t }, op);
            enc.memoryBarrierBuffers();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(c.dev, &c.pipelines, &enc, .{ .pacc = pa_t, .pml = pm_t, .out = o_t });
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.go;

    try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, opts);
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);
    for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

    // Sub-case A: K=NaN in kvh=1 -> heads 8..15 non-finite, heads 0..7 bit-identical.
    {
        const k_idx: usize = (1 * kv_len + 137) * d + 5;
        const k_saved = k.hostSlice(u16).?[k_idx];
        k.hostSlice(u16).?[k_idx] = BF16_QNAN;
        try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, opts);
        k.hostSlice(u16).?[k_idx] = k_saved;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h >= 8) {
                try expectRowNonFinite(got, h * d, d, "SparseDecodeParts+Merge K=NaN");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }

    // Sub-case B: Q[h=4, col=3] = -Inf with K[..., col=3] > 0 -> all scores -Inf -> MUST be non-finite (proves Q check!).
    {
        const q_idx: usize = 4 * d + 3;
        const q_saved = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
        try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, opts);
        q.hostSlice(u16).?[q_idx] = q_saved;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 4) {
                try expectRowNonFinite(got, h * d, d, "SparseDecodeParts+Merge Q=-Inf all-scores -Inf");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: SparseGatherSdpaPrefillCore propagates K=NaN and Q=-Inf all-scores -Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 8;
    const hkv: usize = 1;
    const s_len: usize = 4;
    const kv_len: usize = 16;
    const d: usize = 128;
    const ktop: usize = 2;
    const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(s_len), @intCast(d) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_len), @intCast(d) }, .bfloat16);
    const blk_ids = try arena.allocTensor(&.{ @intCast(s_len), @intCast(ktop) }, .int32);
    const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(s_len), @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF4_4001);
    fillBf16Small(k.hostSlice(u16).?, 0xF4_4002);
    fillBf16Small(v.hostSlice(u16).?, 0xF4_4003);
    for (0..kv_len) |pos| k.hostSlice(u16).?[pos * d + 2] = BF16_POS_QUARTER;
    for (0..s_len) |s| {
        blk_ids.hostSlice(i32).?[s * ktop + 0] = 0;
        blk_ids.hostSlice(i32).?[s * ktop + 1] = 1;
    }
    const opts: qsa.bf16.QsaGatherPrefillOptions = .{ .blk_size = 4, .q_offset = 12, .local_tail = true, .scale = 1.0 / 11.3137 };
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blk_ids = blk_ids, .out = out }, opts);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);
    for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

    // Sub-case A: K=NaN on future tail key pos=13 -> s=0 bit-identical, s=1..3 non-finite.
    {
        const saved_k = k.hostSlice(u16).?[13 * d + 3];
        k.hostSlice(u16).?[13 * d + 3] = BF16_QNAN;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blk_ids = blk_ids, .out = out }, opts);
        enc.end();
        _ = try cb.commitAndWait();
        k.hostSlice(u16).?[13 * d + 3] = saved_k;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            try std.testing.expectEqualSlices(u16, base[(h * s_len + 0) * d .. (h * s_len + 1) * d], got[(h * s_len + 0) * d .. (h * s_len + 1) * d]);
            try expectRowNonFinite(got, (h * s_len + 1) * d, d, "SparseGatherSdpaPrefill K=NaN");
        }
    }

    // Sub-case B: Q[h=3, s=2, col=2] = -Inf with K[..., col=2] > 0 -> all scores -Inf -> MUST be non-finite (proves Q check!).
    {
        const q_idx: usize = (3 * s_len + 2) * d + 2;
        const saved_q = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blk_ids = blk_ids, .out = out }, opts);
        enc.end();
        _ = try cb.commitAndWait();
        q.hostSlice(u16).?[q_idx] = saved_q;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            for (0..s_len) |s| {
                const off = (h * s_len + s) * d;
                if (h == 3 and s == 2) {
                    try expectRowNonFinite(got, off, d, "SparseGatherSdpaPrefill Q=-Inf all-scores -Inf");
                } else {
                    try std.testing.expectEqualSlices(u16, base[off .. off + d], got[off .. off + d]);
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: Dflash2AttnMergeLoader propagates NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_merge_bundle);
    const splits: usize = 4;
    const rows: usize = 8;
    const d: usize = 128;
    const part = try arena.allocTensor(&.{ @intCast(splits), @intCast(rows), @intCast(d) }, .float32);
    const ml = try arena.allocTensor(&.{ @intCast(splits), @intCast(rows), 2 }, .float32);
    const out_m = try arena.allocTensor(&.{ @intCast(rows), @intCast(d) }, .bfloat16);
    {
        var rng = std.Random.DefaultPrng.init(0xF4_5001);
        const r = rng.random();
        for (0..splits * rows) |off| {
            ml.hostSlice(f32).?[off * 2 + 0] = -1.0 + r.float(f32) * 2.0;
            ml.hostSlice(f32).?[off * 2 + 1] = 0.5 + r.float(f32) * 2.0;
            for (0..d) |c| part.hostSlice(f32).?[off * d + c] = (r.float(f32) - 0.5) * 2.0;
        }
    }
    const ml_clean = try allocator.dupe(f32, ml.hostSlice(f32).?);
    defer allocator.free(ml_clean);
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnMergeWithPso(&enc, pso_merge, .{ .splits = splits, .rows = rows }, part, ml, out_m);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_m = try allocator.dupe(u16, out_m.hostSlice(u16).?);
    defer allocator.free(base_m);

    for (BAD_PML_CASES) |tc| {
        @memcpy(ml.hostSlice(f32).?, ml_clean);
        ml.hostSlice(f32).?[(2 * rows + 3) * 2 + tc.slot] = tc.val;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnMergeWithPso(&enc, pso_merge, .{ .splits = splits, .rows = rows }, part, ml, out_m);
        enc.end();
        _ = try cb.commitAndWait();
        const got = out_m.hostSlice(u16).?;
        for (0..rows) |row| {
            if (row == 3) {
                try expectRowNonFinite(got, row * d, d, tc.label);
            } else {
                try std.testing.expectEqualSlices(u16, base_m[row * d .. (row + 1) * d], got[row * d .. (row + 1) * d]);
            }
        }
    }
}

test "gpu-attn-nonfinite: Dflash2AttnPartCore split-K + Merge propagates kb=NaN and Q=-Inf all-scores -Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const pso_part = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_part_bundle);
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_merge_bundle);
    const ql: usize = 4;
    const cap: usize = 64;
    const n_ctx: usize = 32;
    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 128;
    const q = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
    const kb = try arena.allocTensor(&.{ @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
    const vb = try arena.allocTensor(&.{ @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
    const k_ctx = try arena.allocTensor(&.{ @intCast(hkv), @intCast(cap), @intCast(d) }, .bfloat16);
    const v_ctx = try arena.allocTensor(&.{ @intCast(hkv), @intCast(cap), @intCast(d) }, .bfloat16);
    const meta = try arena.allocTensor(&.{5}, .int32);
    const part2 = try arena.allocTensor(&.{ 2, @intCast(ql * hq), @intCast(d) }, .float32);
    const ml2 = try arena.allocTensor(&.{ 2, @intCast(ql * hq), 2 }, .float32);
    const out_sk = try arena.allocTensor(&.{ @intCast(ql * hq), @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF4_5201);
    fillBf16Small(kb.hostSlice(u16).?, 0xF4_5202);
    fillBf16Small(vb.hostSlice(u16).?, 0xF4_5203);
    fillBf16Small(k_ctx.hostSlice(u16).?, 0xF4_5204);
    fillBf16Small(v_ctx.hostSlice(u16).?, 0xF4_5205);
    for (0..hkv * ql) |r| kb.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
    for (0..hkv * cap) |r| k_ctx.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;

    meta.hostSlice(i32).?[0] = 0;
    meta.hostSlice(i32).?[1] = @intCast(n_ctx);
    meta.hostSlice(i32).?[2] = @intCast(cap);
    meta.hostSlice(i32).?[3] = 32;
    meta.hostSlice(i32).?[4] = 64;

    const runSK = struct {
        fn go(c: *qs.Context, pp: qs.Pipeline, pm: qs.Pipeline, q_t: qs.Tensor, kb_t: qs.Tensor, vb_t: qs.Tensor, kc_t: qs.Tensor, vc_t: qs.Tensor, m_t: qs.Tensor, p2: qs.Tensor, ml_t: qs.Tensor, o_t: qs.Tensor) !void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.dispatch.encodeAttnPartWithPso(&enc, pp, .{ .q_len = 4, .cap = 64, .splits = 2, .is_causal = true }, q_t, kb_t, vb_t, kc_t, vc_t, m_t, p2, ml_t);
            enc.memoryBarrierBuffers();
            try dflash2.dispatch.encodeAttnMergeWithPso(&enc, pm, .{ .splits = 2, .rows = 4 * 16 }, p2, ml_t, o_t);
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.go;

    try runSK(&ctx, pso_part, pso_merge, q, kb, vb, k_ctx, v_ctx, meta, part2, ml2, out_sk);
    const base_sk = try allocator.dupe(u16, out_sk.hostSlice(u16).?);
    defer allocator.free(base_sk);

    // Sub-case A: kb[0, tok=2] = NaN -> fm=2, head=0..7 non-finite after merge!
    {
        const kb_idx: usize = (0 * ql + 2) * d + 7;
        const kb_saved = kb.hostSlice(u16).?[kb_idx];
        kb.hostSlice(u16).?[kb_idx] = BF16_QNAN;
        try runSK(&ctx, pso_part, pso_merge, q, kb, vb, k_ctx, v_ctx, meta, part2, ml2, out_sk);
        kb.hostSlice(u16).?[kb_idx] = kb_saved;
        const got_sk = out_sk.hostSlice(u16).?;
        for (0..8) |h| try expectRowNonFinite(got_sk, (2 * hq + h) * d, d, "Dflash2AttnSplitK+Merge kb=NaN");
    }

    // Sub-case B: Q[h=1, fm=2, col=3] = -Inf with K[..., col=3] > 0 -> all scores -Inf -> MUST be non-finite!
    {
        const q_idx: usize = (1 * ql + 2) * d + 3;
        const q_saved = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
        try runSK(&ctx, pso_part, pso_merge, q, kb, vb, k_ctx, v_ctx, meta, part2, ml2, out_sk);
        q.hostSlice(u16).?[q_idx] = q_saved;
        const got_sk = out_sk.hostSlice(u16).?;
        for (0..ql) |fm| {
            for (0..hq) |h| {
                const off = (fm * hq + h) * d;
                if (fm == 2 and h == 1) {
                    try expectRowNonFinite(got_sk, off, d, "Dflash2AttnSplitK+Merge Q=-Inf all-scores -Inf");
                } else {
                    try std.testing.expectEqualSlices(u16, base_sk[off .. off + d], got_sk[off .. off + d]);
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaSmallSMergeCore NS<=128 empty-split stale NaN/Inf in pacc does not poison valid output" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
    const hq: usize = 16;
    const ql: usize = 2;
    const d: usize = 256;

    for ([_]usize{ 8, 32, 64, 65 }) |ns| {
        try arena.reset();
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_9000 + ns);
        // Set empty splits to canonical (-Inf, 0.0f) as emitted by QsaTreeDecSoloMultiqCore.
        const pml_s = pml.hostSlice(f32).?;
        for (0..(hq * ql * ns)) |off| {
            if (pml_s[off * 2 + 1] == 0.0) pml_s[off * 2 + 0] = -std.math.inf(f32);
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);
        for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

        // Poison pacc of empty splits (including tail split when ns==65) with stale NaN, +Inf, and -Inf.
        const pacc_s = pacc.hostSlice(f32).?;
        const stale_vals = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
        for (0..(hq * ql)) |r| {
            for (0..ns) |sp| {
                const off = r * ns + sp;
                if (pml_s[off * 2 + 1] == 0.0) {
                    const poison = stale_vals[(r + sp) % stale_vals.len];
                    for (0..d) |c| pacc_s[off * d + c] = poison;
                }
            }
        }
        // Also make row 0 completely empty (all splits l=0, m=-Inf, stale NaN in pacc) -> must output exact 0.0f.
        for (0..ns) |sp| {
            pml_s[sp * 2 + 0] = -std.math.inf(f32);
            pml_s[sp * 2 + 1] = 0.0;
            for (0..d) |c| pacc_s[sp * d + c] = std.math.nan(f32);
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        for (got[0..d], 0..) |bits, c| {
            if (bits != 0) {
                std.debug.print("[FAIL QsaSmallSMerge NS={d} all-empty stale NaN] c={d} got bf16=0x{x:0>4} (expected 0x0000)\n", .{ ns, c, bits });
                return error.TestUnexpectedResult;
            }
        }
        for (1..(hq * ql)) |r| {
            try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
        }
    }
}

test "gpu-attn-nonfinite: QsaSmallSMergeCore NS<=128 propagates m=NaN(l=0), m=-Inf(l>0), l=-Inf, and all-empty+NaN matching NS>128" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
    const hq: usize = 16;
    const ql: usize = 2;
    const d: usize = 256;

    for ([_]usize{ 8, 32, 64, 128 }) |ns| {
        try arena.reset();
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_9100 + ns);
        const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
        defer allocator.free(pml_clean);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        const target_row: usize = 5 * ql + 1;
        // Include sp = ns - 1 (63 at ns=64 -> j1=lane+32; 127 at ns=128 -> j3=lane+96)
        // and sp = ns / 2 (32 at ns=64 -> j1; 64 at ns=128 -> j2) alongside j0 splits.
        const cases = [_]struct { label: []const u8, sp: usize, m: f32, l: f32, clear_row: bool }{
            .{ .label = "m=NaN,l=0 on empty split (j0)", .sp = 1, .m = std.math.nan(f32), .l = 0.0, .clear_row = false },
            .{ .label = "m=NaN,l=0 on last split (sp=ns-1)", .sp = ns - 1, .m = std.math.nan(f32), .l = 0.0, .clear_row = false },
            .{ .label = "m=-Inf,l=1.0 alongside finite split (j0)", .sp = 4, .m = -std.math.inf(f32), .l = 1.0, .clear_row = false },
            .{ .label = "m=-Inf,l=1.0 on last split (sp=ns-1)", .sp = ns - 1, .m = -std.math.inf(f32), .l = 1.0, .clear_row = false },
            .{ .label = "m=-Inf,l=1.0 on mid split (sp=ns/2)", .sp = ns / 2, .m = -std.math.inf(f32), .l = 1.0, .clear_row = false },
            .{ .label = "l=-Inf", .sp = 1, .m = 0.25, .l = -std.math.inf(f32), .clear_row = false },
            .{ .label = "all-empty + m=NaN,l=0 (sp=ns-1)", .sp = ns - 1, .m = std.math.nan(f32), .l = 0.0, .clear_row = true },
        };
        for (cases) |tc| {
            @memcpy(pml.hostSlice(f32).?, pml_clean);
            const pml_s = pml.hostSlice(f32).?;
            if (tc.clear_row) {
                for (0..ns) |sp| {
                    pml_s[(target_row * ns + sp) * 2 + 0] = -std.math.inf(f32);
                    pml_s[(target_row * ns + sp) * 2 + 1] = 0.0;
                }
            }
            pml_s[(target_row * ns + tc.sp) * 2 + 0] = tc.m;
            pml_s[(target_row * ns + tc.sp) * 2 + 1] = tc.l;

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..(hq * ql)) |r| {
                if (r == target_row) {
                    try expectRowNonFinite(got, r * d, d, tc.label);
                } else {
                    try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaTreeDecSoloMultiqCore propagates K=NaN/+Inf and partial-tile all-NaN into pml.m, pml.l, and merged out" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const ts = qsa.verify_tree_sdpa;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, ts.SMALL_S_MERGE_BUNDLE);
    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;

    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |q_len| {
        // Sub-case 1: single visible key K=NaN and K=+Inf alongside finite keys in the same 8-token tile.
        {
            try arena.reset();
            const p0: u32 = 32;
            const kb: u32 = 8;
            const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
            const ql: usize = q_len;
            const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const blk = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
            const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
            const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

            fillBf16Small(q.hostSlice(u16).?, 0xF4_A001 + q_len);
            // Keep col=5 strictly positive across Q so K[col=5]=+Inf yields score=+Inf (not masked -Inf).
            for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 5] = BF16_POS_QUARTER;
            fillBf16Small(nk.hostSlice(u16).?, 0xF4_A002 + q_len);
            fillBf16Small(nv.hostSlice(u16).?, 0xF4_A003 + q_len);
            fillBf16Small(hk.hostSlice(u16).?, 0xF4_A004 + q_len);
            fillBf16Small(hv.hostSlice(u16).?, 0xF4_A005 + q_len);
            for (0..ql) |w| {
                for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = @intCast(bi);
                anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            }

            const spec: ts.TreeDecSoloSpec = .{
                .qb = q, .nkb = nk, .nvb = nv, .blkb = blk, .ancb = anc, .hk0 = hk, .hv0 = hv,
                .pacc = pacc, .pml = pml, .ratio = 4, .scale = 1.0 / 16.0, .m_chunk = q_len,
                .q_len = q_len, .p0 = p0, .nk_len = q_len, .tree_mode = false, .kb = kb,
            };
            const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(q_len));
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
                enc.memoryBarrierBuffers();
                _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const base_out = try allocator.dupe(u16, out.hostSlice(u16).?);
            defer allocator.free(base_out);
            for (base_out) |b| try std.testing.expect(!isBf16NonFinite(b));

            for ([_]struct { label: []const u8, bits: u16 }{
                .{ .label = "K=NaN", .bits = BF16_QNAN },
                .{ .label = "K=+Inf", .bits = BF16_POS_INF },
            }) |kc| {
                // Single visible history key in kvh=1, pos=2 (inside tile 0 alongside 7 finite keys).
                const k_idx: usize = (1 * p0 + 2) * d + 5;
                const saved = hk.hostSlice(u16).?[k_idx];
                hk.hostSlice(u16).?[k_idx] = kc.bits;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
                enc.memoryBarrierBuffers();
                _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
                hk.hostSlice(u16).?[k_idx] = saved;

                // Both pml.m AND pml.l on split 0 for heads 8..15 must be NaN (never finite m swallowing NaN!).
                const pml_s = pml.hostSlice(f32).?;
                for (8..hq) |h| {
                    for (0..ql) |w| {
                        const pidx = (h * ql + w) * ns + 0;
                        if (!std.math.isNan(pml_s[pidx * 2 + 0]) or !std.math.isNan(pml_s[pidx * 2 + 1])) {
                            std.debug.print("[FAIL TreeDecSolo q={d} {s}] h={d} w={d} pml=({d},{d}) expected (NaN,NaN)\n", .{
                                q_len, kc.label, h, w, pml_s[pidx * 2 + 0], pml_s[pidx * 2 + 1],
                            });
                            return error.TestUnexpectedResult;
                        }
                    }
                }
                const got = out.hostSlice(u16).?;
                for (0..hq) |h| {
                    for (0..ql) |w| {
                        const off = (h * ql + w) * d;
                        if (h >= 8) {
                            try expectRowNonFinite(got, off, d, kc.label);
                        } else {
                            try std.testing.expectEqualSlices(u16, base_out[off .. off + d], got[off .. off + d]);
                        }
                    }
                }
            }
        }

        // Sub-case 2: partial tile (4 valid tokens + 4 masked -Inf lanes in tile 0) where ALL valid tokens have y=NaN!
        {
            try arena.reset();
            const p0: u32 = 4; // 1 complete block = 4 tokens -> partial 8-token tile with 4 masked lanes!
            const kb: u32 = 1;
            const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
            const ql: usize = q_len;
            const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const blk = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
            const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
            const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

            fillBf16Small(q.hostSlice(u16).?, 0xF4_A101 + q_len);
            fillBf16Small(nk.hostSlice(u16).?, 0xF4_A102 + q_len);
            fillBf16Small(nv.hostSlice(u16).?, 0xF4_A103 + q_len);
            fillBf16Small(hk.hostSlice(u16).?, 0xF4_A104 + q_len);
            fillBf16Small(hv.hostSlice(u16).?, 0xF4_A105 + q_len);
            for (0..ql) |w| {
                blk.hostSlice(i32).?[w] = 0;
                anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            }
            // Poison ALL 4 tokens in kvh=0 history block 0 so tile 0 has 4 valid NaN lanes + 4 masked -Inf lanes.
            for (0..4) |pos| hk.hostSlice(u16).?[pos * d + 1] = BF16_QNAN;

            const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(q_len));
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, .{
                .qb = q, .nkb = nk, .nvb = nv, .blkb = blk, .ancb = anc, .hk0 = hk, .hv0 = hv,
                .pacc = pacc, .pml = pml, .ratio = 4, .scale = 1.0 / 16.0, .m_chunk = q_len,
                .q_len = q_len, .p0 = p0, .nk_len = q_len, .tree_mode = false, .kb = kb,
            });
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();

            const pml_s = pml.hostSlice(f32).?;
            for (0..8) |h| {
                for (0..ql) |w| {
                    const pidx = (h * ql + w) * ns + 0;
                    if (!std.math.isNan(pml_s[pidx * 2 + 0]) or !std.math.isNan(pml_s[pidx * 2 + 1])) {
                        std.debug.print("[FAIL TreeDecSolo q={d} partial-tile all-NaN] h={d} w={d} pml=({d},{d})\n", .{
                            q_len, h, w, pml_s[pidx * 2 + 0], pml_s[pidx * 2 + 1],
                        });
                        return error.TestUnexpectedResult;
                    }
                    try expectRowNonFinite(out.hostSlice(u16).?, (h * ql + w) * d, d, "TreeDecSolo partial-tile all-NaN");
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaTreeDecSoloMultiqCore propagates Q=-Inf all-scores -Inf into pml and merged out" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const ts = qsa.verify_tree_sdpa;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, ts.SMALL_S_MERGE_BUNDLE);
    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const p0: u32 = 32;
    const kb: u32 = 8;

    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |q_len| {
        try arena.reset();
        const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
        const ql: usize = q_len;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const blk = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        fillBf16Small(q.hostSlice(u16).?, 0xF4_B001 + q_len);
        fillBf16Small(nk.hostSlice(u16).?, 0xF4_B002 + q_len);
        fillBf16Small(nv.hostSlice(u16).?, 0xF4_B003 + q_len);
        fillBf16Small(hk.hostSlice(u16).?, 0xF4_B004 + q_len);
        fillBf16Small(hv.hostSlice(u16).?, 0xF4_B005 + q_len);
        // Strictly positive col=3 across all keys so Q[h, w, col=3] = -Inf produces -Inf on EVERY key.
        for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..ql) |w| {
            for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = @intCast(bi);
            anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
        }

        const spec: ts.TreeDecSoloSpec = .{
            .qb = q, .nkb = nk, .nvb = nv, .blkb = blk, .ancb = anc, .hk0 = hk, .hv0 = hv,
            .pacc = pacc, .pml = pml, .ratio = 4, .scale = 1.0 / 16.0, .m_chunk = q_len,
            .q_len = q_len, .p0 = p0, .nk_len = q_len, .tree_mode = false, .kb = kb,
        };
        const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(q_len));
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        // Poison query row (h=3, w=q_len-1) — covers second pass when q_len=8!
        const tgt_h: usize = 3;
        const tgt_w: usize = ql - 1;
        q.hostSlice(u16).?[(tgt_h * ql + tgt_w) * d + 3] = BF16_NEG_INF;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            for (0..ql) |w| {
                const off = (h * ql + w) * d;
                if (h == tgt_h and w == tgt_w) {
                    try expectRowNonFinite(got, off, d, "TreeDecSolo Q=-Inf all-scores -Inf");
                } else {
                    try std.testing.expectEqualSlices(u16, base[off .. off + d], got[off .. off + d]);
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: QsaTreeDecSoloMultiqCore -INFINITY sentinel handles finite scores <= -3.0e38f without dropping tiles" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const ts = qsa.verify_tree_sdpa;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, ts.SMALL_S_MERGE_BUNDLE);
    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const p0: u32 = 16; // 4 blocks = 16 tokens -> 2 full 8-token tiles in split 0!
    const kb: u32 = 4;
    // scale = ln(2) so scale_log2e = 1.0f; Q[0] = -1.0f, K[0] = 0x7F71 (~3.204e38f) => score y = -3.204e38f < -3.0e38f!
    const scale_ln2: f32 = 0.6931471805599453;
    const bf16_neg_one: u16 = 0xBF80;
    const bf16_huge_pos: u16 = 0x7F71; // ~3.20416e38f > 3.0e38f
    const bf16_two: u16 = 0x4000;
    const bf16_three: u16 = 0x4040;

    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |q_len| {
        try arena.reset();
        const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
        const ql: usize = q_len;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const blk = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        @memset(q.hostSlice(u16).?, 0);
        @memset(nk.hostSlice(u16).?, 0);
        @memset(nv.hostSlice(u16).?, 0);
        @memset(hk.hostSlice(u16).?, 0);
        @memset(hv.hostSlice(u16).?, 0);

        for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 0] = bf16_neg_one;
        // All history keys AND new keys produce identical score y = -3.204e38f (< -3.0e38f).
        // Tile 0 (pos 0..7) has V = 1.0f, Tile 1 (pos 8..15) has V = 3.0f, new tokens have V = 2.0f ->
        // uniform weights across all tokens => exact average = 2.0f for every query row!
        for (0..hkv) |hkv_i| {
            for (0..p0) |pos| {
                hk.hostSlice(u16).?[(hkv_i * p0 + pos) * d + 0] = bf16_huge_pos;
                const v_val: u16 = if (pos < 8) BF16_POS_ONE else bf16_three;
                for (0..d) |c| hv.hostSlice(u16).?[(hkv_i * p0 + pos) * d + c] = v_val;
            }
            for (0..ql) |u| {
                nk.hostSlice(u16).?[(hkv_i * ql + u) * d + 0] = bf16_huge_pos;
                for (0..d) |c| nv.hostSlice(u16).?[(hkv_i * ql + u) * d + c] = bf16_two;
            }
        }
        for (0..ql) |w| {
            for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = @intCast(bi);
            anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
        }

        const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(q_len));
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, .{
            .qb = q, .nkb = nk, .nvb = nv, .blkb = blk, .ancb = anc, .hk0 = hk, .hv0 = hv,
            .pacc = pacc, .pml = pml, .ratio = 4, .scale = scale_ln2, .m_chunk = q_len,
            .q_len = q_len, .p0 = p0, .nk_len = q_len, .tree_mode = false, .kb = kb,
        });
        enc.memoryBarrierBuffers();
        _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();

        const pml_s = pml.hostSlice(f32).?;
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            for (0..ql) |w| {
                const pidx = (h * ql + w) * ns + 0;
                if (!std.math.isFinite(pml_s[pidx * 2 + 0]) or pml_s[pidx * 2 + 1] <= 0.0) {
                    std.debug.print("[FAIL TreeDecSolo q={d} <=-3e38 sentinel] h={d} w={d} pml=({d},{d})\n", .{
                        q_len, h, w, pml_s[pidx * 2 + 0], pml_s[pidx * 2 + 1],
                    });
                    return error.TestUnexpectedResult;
                }
                const off = (h * ql + w) * d;
                for (got[off .. off + d], 0..) |bits, c| {
                    if (bits != bf16_two) {
                        std.debug.print("[FAIL TreeDecSolo q={d} <=-3e38 sentinel] h={d} w={d} c={d} got bf16=0x{x:0>4} (expected 0x4000 = 2.0)\n", .{
                            q_len, h, w, c, bits,
                        });
                        return error.TestUnexpectedResult;
                    }
                }
            }
        }
    }
}
