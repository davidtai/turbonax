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

test "gpu-attn-nonfinite: Dflash2AttnPartCore SP propagates kb=NaN, kb=+Inf, and Q=-Inf all-scores -Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const pso_sp = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_part_sp_bundle);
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
    const out_sp = try arena.allocTensor(&.{ @intCast(ql), @intCast(hq), @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF4_5101);
    fillBf16Small(kb.hostSlice(u16).?, 0xF4_5102);
    fillBf16Small(vb.hostSlice(u16).?, 0xF4_5103);
    fillBf16Small(k_ctx.hostSlice(u16).?, 0xF4_5104);
    fillBf16Small(v_ctx.hostSlice(u16).?, 0xF4_5105);
    // Keep col=3 strictly positive across all K keys so Q=-Inf at col=3 yields all scores = -Inf.
    for (0..hkv * ql) |r| kb.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
    for (0..hkv * cap) |r| k_ctx.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;

    meta.hostSlice(i32).?[0] = 0;
    meta.hostSlice(i32).?[1] = @intCast(n_ctx);
    meta.hostSlice(i32).?[2] = @intCast(cap);
    meta.hostSlice(i32).?[3] = 64;
    meta.hostSlice(i32).?[4] = 64;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const base_sp = try allocator.dupe(u16, out_sp.hostSlice(u16).?);
    defer allocator.free(base_sp);
    for (base_sp) |b| try std.testing.expect(!isBf16NonFinite(b));

    // Sub-case A: kb[0, tok=2] = NaN (masked for fm=0,1; visible for fm=2,3).
    {
        const kb_idx: usize = (0 * ql + 2) * d + 7;
        const kb_saved = kb.hostSlice(u16).?[kb_idx];
        kb.hostSlice(u16).?[kb_idx] = BF16_QNAN;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
        enc.end();
        _ = try cb.commitAndWait();
        kb.hostSlice(u16).?[kb_idx] = kb_saved;
        const got_sp = out_sp.hostSlice(u16).?;
        for (0..8) |h| {
            try std.testing.expectEqualSlices(u16, base_sp[(0 * hq + h) * d .. (0 * hq + h + 1) * d], got_sp[(0 * hq + h) * d .. (0 * hq + h + 1) * d]);
            try expectRowNonFinite(got_sp, (2 * hq + h) * d, d, "Dflash2AttnPartSp kb=NaN");
        }
        for (8..16) |h| {
            try std.testing.expectEqualSlices(u16, base_sp[(2 * hq + h) * d .. (2 * hq + h + 1) * d], got_sp[(2 * hq + h) * d .. (2 * hq + h + 1) * d]);
        }
    }

    // Sub-case B: positive score +Inf overflow (q=+1, kb=+Inf).
    {
        const kb_idx: usize = (0 * ql + 2) * d + 7;
        const q_idx: usize = (0 * ql + 2) * d + 7;
        const kb_saved = kb.hostSlice(u16).?[kb_idx];
        const q_saved = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_POS_ONE;
        kb.hostSlice(u16).?[kb_idx] = BF16_POS_INF;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
        enc.end();
        _ = try cb.commitAndWait();
        q.hostSlice(u16).?[q_idx] = q_saved;
        kb.hostSlice(u16).?[kb_idx] = kb_saved;
        try expectRowNonFinite(out_sp.hostSlice(u16).?, (2 * hq + 0) * d, d, "Dflash2AttnPartSp kb=+Inf q=+1");
    }

    // Sub-case C: Q[h=1, fm=2, col=3] = -Inf with K[..., col=3] > 0 -> all scores -Inf -> MUST be non-finite!
    {
        const q_idx: usize = (1 * ql + 2) * d + 3;
        const q_saved = q.hostSlice(u16).?[q_idx];
        q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
        enc.end();
        _ = try cb.commitAndWait();
        q.hostSlice(u16).?[q_idx] = q_saved;
        const got_sp = out_sp.hostSlice(u16).?;
        for (0..ql) |fm| {
            for (0..hq) |h| {
                const off = (fm * hq + h) * d;
                if (fm == 2 and h == 1) {
                    try expectRowNonFinite(got_sp, off, d, "Dflash2AttnPartSp Q=-Inf all-scores -Inf");
                } else {
                    try std.testing.expectEqualSlices(u16, base_sp[off .. off + d], got_sp[off .. off + d]);
                }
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
