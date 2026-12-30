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
const attn = @import("turbonax_attn");

const BF16_QNAN: u16 = 0x7FC0;
const BF16_POS_INF: u16 = 0x7F80;
const BF16_NEG_INF: u16 = 0xFF80;
const BF16_POS_QUARTER: u16 = 0x3E80; // +0.25
const BF16_POS_ONE: u16 = 0x3F80; // +1.0
const BF16_NEG_ONE: u16 = 0xBF80; // -1.0
const BF16_HUGE_POS: u16 = 0x7F71; // ~3.20416e38f (> 3.0e38f sentinel)
const BF16_TWO: u16 = 0x4000; // +2.0
const BF16_THREE: u16 = 0x4040; // +3.0

fn isBf16NonFinite(bits: u16) bool {
    return (bits & 0x7F80) == 0x7F80;
}

fn isBf16NaN(bits: u16) bool {
    return (bits & 0x7F80) == 0x7F80 and (bits & 0x007F) != 0;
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
                // Canonical empty split matching QsSplitAttnRule::canonical_ml (-Inf, 0.0f).
                pml[off * 2 + 0] = -std.math.inf(f32);
                pml[off * 2 + 1] = 0.0;
                for (0..d) |c| pacc[off * d + c] = 0.0;
            }
        }
    }
}

fn applyUniquePatch(
    allocator: std.mem.Allocator,
    src: []const u8,
    label: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse {
        std.debug.print("[MUTANT {s}] FAIL: needle not found\n", .{label});
        return error.MutantNeedleNotFound;
    };
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) {
        std.debug.print("[MUTANT {s}] FAIL: needle ambiguous (>1 match)\n", .{label});
        return error.MutantNeedleAmbiguous;
    }
    const out = try allocator.alloc(u8, src.len - needle.len + replacement.len);
    @memcpy(out[0..first], src[0..first]);
    @memcpy(out[first .. first + replacement.len], replacement);
    @memcpy(out[first + replacement.len ..], src[first + needle.len ..]);
    return out;
}

fn compilePatchedBundleFc(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    bundle: qs.KernelBundle,
    fc: *const qs.FnConstants,
    label: []const u8,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    const src = bundle.msl_source orelse return error.MissingMslSource;
    const patched = try applyUniquePatch(allocator, src, label, needle, replacement);
    defer allocator.free(patched);
    return ctx.pipelines.getOrCompileLangFc(ctx.dev, .msl, patched, bundle.fn_name_z, bundle.math_mode, fc);
}

fn dispatchRawPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    ro_bufs: []const qs.Tensor,
    rw_bufs: []const qs.Tensor,
    comptime ParamsT: type,
    params: *const ParamsT,
    grid: [3]u32,
    tg: [3]u32,
) !void {
    const ticket = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(ticket, pso);
    var slot: u32 = 0;
    for (ro_bufs) |t| {
        try enc.setTensorReadOnly(t, slot);
        slot += 1;
    }
    for (rw_bufs) |t| {
        try enc.setTensor(t, slot);
        slot += 1;
    }
    try enc.setValue(ParamsT, params, slot);
    try enc.launchThreadgroups(ticket, grid, tg);
}

fn expectRowNaN(buf: []const u16, row_off: usize, d: usize, label: []const u8) !void {
    for (buf[row_off .. row_off + d], 0..) |bits, c| {
        if (!isBf16NaN(bits)) {
            std.debug.print("[FAIL {s}] c={d} got bf16=0x{x:0>4} (expected NaN)\n", .{ label, c, bits });
            return error.TestUnexpectedResult;
        }
    }
}

fn expectRowZero(buf: []const u16, row_off: usize, d: usize, label: []const u8) !void {
    for (buf[row_off .. row_off + d], 0..) |bits, c| {
        if ((bits & 0x7FFF) != 0) {
            std.debug.print("[FAIL {s}] c={d} got bf16=0x{x:0>4} (expected 0.0)\n", .{ label, c, bits });
            return error.TestUnexpectedResult;
        }
    }
}

fn expectRowAnyFinite(buf: []const u16, row_off: usize, d: usize, label: []const u8) !void {
    for (buf[row_off .. row_off + d]) |bits| {
        if (!isBf16NonFinite(bits)) return;
    }
    std.debug.print("[MUTANT FAIL {s}] revert mutant still produced non-finite (did not catch!)\n", .{label});
    return error.TestUnexpectedResult;
}

test "gpu-attn-nonfinite: FP primitive pin under mlx_safe (fast::exp2/exp NaN & -Inf, 0/0=NaN)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void fp_pin_mlx_safe(
        \\    device const float* inp [[buffer(0)]],
        \\    device float* outp [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]])
        \\{
        \\    if (tid != 0u) return;
        \\    const float nan_v = inp[0];
        \\    const float ninf_v = inp[1];
        \\    const float zero_v = inp[2];
        \\    outp[0] = fast::exp2(nan_v);
        \\    outp[1] = fast::exp2(ninf_v);
        \\    outp[2] = fast::exp(nan_v);
        \\    outp[3] = fast::exp(ninf_v);
        \\    outp[4] = zero_v / zero_v;
        \\    outp[5] = 0.0f * nan_v;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompileLangFc(ctx.dev, .msl, msl, "fp_pin_mlx_safe", .mlx_safe, &.none);
    const inp = try arena.allocTensor(&.{3}, .float32);
    const outp = try arena.allocTensor(&.{6}, .float32);
    inp.hostSlice(f32).?[0] = std.math.nan(f32);
    inp.hostSlice(f32).?[1] = -std.math.inf(f32);
    inp.hostSlice(f32).?[2] = 0.0;
    @memset(outp.hostSlice(f32).?, 123.0);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    const ticket = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(inp, 0);
    try enc.setTensor(outp, 1);
    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const o = outp.hostSlice(f32).?;
    try std.testing.expect(std.math.isNan(o[0])); // fast::exp2(NaN) == NaN
    try std.testing.expectEqual(@as(f32, 0.0), o[1]); // fast::exp2(-Inf) == 0.0
    try std.testing.expect(std.math.isNan(o[2])); // fast::exp(NaN) == NaN
    try std.testing.expectEqual(@as(f32, 0.0), o[3]); // fast::exp(-Inf) == 0.0
    try std.testing.expect(std.math.isNan(o[4])); // 0.0 / 0.0 == NaN under mlx_safe
    try std.testing.expect(std.math.isNan(o[5])); // 0.0 * NaN == NaN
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
                try expectRowNaN(got, h * d, d, tc.label);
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
                try expectRowNaN(got, h * d, d, "QsaDecodeParts+Merge K=NaN");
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
                try expectRowNaN(got, h * d, d, "QsaDecodeParts+Merge Q=-Inf all-scores -Inf");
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
                try expectRowNaN(got, r * d, d, tc.label);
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
                try expectRowNaN(got, r * d, d, tc.label);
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
                try expectRowNaN(got, h * d, d, tc.label);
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
                try expectRowNaN(got, h * d, d, "SparseDecodeParts+Merge K=NaN");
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
                try expectRowNaN(got, h * d, d, "SparseDecodeParts+Merge Q=-Inf all-scores -Inf");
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
            try expectRowNaN(got, (h * s_len + 1) * d, d, "SparseGatherSdpaPrefill K=NaN");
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
                    try expectRowNaN(got, off, d, "SparseGatherSdpaPrefill Q=-Inf all-scores -Inf");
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
                try expectRowNaN(got, row * d, d, tc.label);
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
        for (0..8) |h| try expectRowNaN(got_sk, (2 * hq + h) * d, d, "Dflash2AttnSplitK+Merge kb=NaN");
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
                    try expectRowNaN(got_sk, off, d, "Dflash2AttnSplitK+Merge Q=-Inf all-scores -Inf");
                } else {
                    try std.testing.expectEqualSlices(u16, base_sk[off .. off + d], got_sk[off .. off + d]);
                }
            }
        }
    }
}

// =============================================================================
// Extended Split-Attention Non-Finite Contract Suite (MAP.md Tests 1..7 + #259)
// =============================================================================

test "gpu-attn-nonfinite: QsaSmallSMergeCore NS<=128 empty-split stale NaN/Inf in pacc does not poison valid output and all-empty returns 0" {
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

        // Poison pacc of empty splits (`l == 0`) with stale NaN, +Inf, and -Inf.
        const pml_s = pml.hostSlice(f32).?;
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
        // Make row 0 completely empty (`l == 0, m == -Inf` on every split) -> v1 contract: MUST return 0.0f!
        for (0..ns) |sp| {
            pml_s[sp * 2 + 0] = -std.math.inf(f32);
            pml_s[sp * 2 + 1] = 0.0;
            for (0..d) |c| pacc_s[sp * d + c] = 0.0;
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        try expectRowZero(got, 0, d, "QsaSmallSMerge all-empty -> 0.0 (v1)");
        for (1..(hq * ql)) |r| {
            try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
        }
    }
}

test "gpu-attn-nonfinite: Merge contract (L1) across QsaDecodeMerge, MergeGate, SparseDecodeMerge, and SmallSMerge (+ Rule 3 mutant)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const L1Case = struct { label: []const u8, m: f32, l: f32, clear_row: bool };
    // Producer-backed QSA decode merges (`QsaDecodeMerge`, `MergeGate`, `SparseDecodeMerge`) rely on
    // Rule 1 `canonical_ml` marking poisoned splits as `(-Inf, qNaN)` + unconditional `Z += w * l`
    // (`0 * qNaN = NaN`) + `merge_denom` + `finish` (zero per-split `ml_ok` in the `sg == 0` path).
    const canonical_merge_cases = [_]L1Case{
        .{ .label = "Rule1 poisoned (-Inf, qNaN)", .m = -std.math.inf(f32), .l = std.math.nan(f32), .clear_row = false },
        .{ .label = "l=+Inf", .m = 0.25, .l = std.math.inf(f32), .clear_row = false },
        .{ .label = "l=-Inf", .m = 0.25, .l = -std.math.inf(f32), .clear_row = false },
        .{ .label = "m=NaN,l=1", .m = std.math.nan(f32), .l = 1.0, .clear_row = false },
        .{ .label = "m=+Inf,l=1", .m = std.math.inf(f32), .l = 1.0, .clear_row = false },
    };
    const l1_cases = [_]L1Case{
        .{ .label = "m=NaN,l=0 (L1)", .m = std.math.nan(f32), .l = 0.0, .clear_row = false },
        .{ .label = "m=-Inf,l=1 (L1)", .m = -std.math.inf(f32), .l = 1.0, .clear_row = false },
        .{ .label = "l=-1 (L1)", .m = 0.25, .l = -1.0, .clear_row = false },
        .{ .label = "l=-Inf (L1)", .m = 0.25, .l = -std.math.inf(f32), .clear_row = false },
    };

    // 1) QsaDecodeMergeCore (NS=64) + unconditional-Z mutant
    {
        try arena.reset();
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(2048, 512, 4);
        const hq: usize = 16;
        const ns: usize = plan.n_splits;
        const d: usize = 256;
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xF4_7001);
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

        for (canonical_merge_cases) |tc| {
            for ([_]usize{ 1, ns - 1 }) |sp| {
                @memcpy(pml.hostSlice(f32).?, pml_clean);
                const ps = pml.hostSlice(f32).?;
                if (tc.clear_row) {
                    for (0..ns) |s| {
                        ps[(4 * ns + s) * 2 + 0] = -std.math.inf(f32);
                        ps[(4 * ns + s) * 2 + 1] = 0.0;
                    }
                }
                ps[(4 * ns + sp) * 2 + 0] = tc.m;
                ps[(4 * ns + sp) * 2 + 1] = tc.l;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
                enc.end();
                _ = try cb.commitAndWait();
                const got = out.hostSlice(u16).?;
                for (0..hq) |h| {
                    if (h == 4) try expectRowNaN(got, h * d, d, tc.label) else try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
                }
            }
        }

        // Rule 3 mutant: skipping `Z += w * lv` when `lv <= 0` lets Rule 1 `(-Inf, qNaN)` escape finite!
        {
            const mut_m = try compilePatchedBundleFc(
                allocator,
                &ctx,
                try plan.mergeBundle(),
                &.none,
                "qsa_merge_skip_z_revert",
                "Z += w * lv;",
                "if (lv > 0.0f) Z += w * lv;",
            );
            @memcpy(pml.hostSlice(f32).?, pml_clean);
            pml.hostSlice(f32).?[(4 * ns + 1) * 2 + 0] = -std.math.inf(f32);
            pml.hostSlice(f32).?[(4 * ns + 1) * 2 + 1] = std.math.nan(f32);
            const mp: qsa.graphs.DecodeMergeParams = .{ .hq = @intCast(hq) };
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            try dispatchRawPso(&enc_m, mut_m, &.{ pacc, pml }, &.{out}, qsa.graphs.DecodeMergeParams, &mp, .{ @intCast(hq), 1, 1 }, .{ 256, 1, 1 });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try expectRowAnyFinite(out.hostSlice(u16).?, 4 * d, d, "qsa_merge_skip_z_revert");
        }
    }

    // 2) QsaDecodeMergeGateCore (both .bf16 and .fwht256_rot stores, NS=65)
    for ([_]qsa.qsa_unified.OutEpilogueKind{ .bf16, .fwht256_rot }) |epi| {
        try arena.reset();
        const m_rows: usize = 2;
        const hq: usize = 16;
        const ns: usize = 65;
        const d: usize = 256;
        const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(ns), 2 }, .float32);
        const gate_in = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, m_rows * hq, ns, d, @as(u64, 0xF4_7100) + @backingInt(epi));
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        const pml_clean = try allocator.dupe(f32, pml.hostSlice(f32).?);
        defer allocator.free(pml_clean);

        const spec: qsa.qsa_unified.DecodeMergeGateSpec = .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_in,
            .out = if (epi == .bf16) out else null,
            .x_rot = if (epi == .fwht256_rot) out else null,
            .epilogue = epi,
            .gate_mode = .pre_sigmoid_bf16,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        const tgt_slot: usize = 1 * hq + 5;
        for (canonical_merge_cases) |tc| {
            for ([_]usize{ 1, ns - 1 }) |sp| {
                @memcpy(pml.hostSlice(f32).?, pml_clean);
                const ps = pml.hostSlice(f32).?;
                if (tc.clear_row) {
                    for (0..ns) |s| {
                        ps[(tgt_slot * ns + s) * 2 + 0] = -std.math.inf(f32);
                        ps[(tgt_slot * ns + s) * 2 + 1] = 0.0;
                    }
                }
                ps[(tgt_slot * ns + sp) * 2 + 0] = tc.m;
                ps[(tgt_slot * ns + sp) * 2 + 1] = tc.l;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
                const got = out.hostSlice(u16).?;
                for (0..(m_rows * hq)) |slot| {
                    if (slot == tgt_slot) {
                        try expectRowNaN(got, slot * d, d, tc.label);
                    } else {
                        try std.testing.expectEqualSlices(u16, base[slot * d .. (slot + 1) * d], got[slot * d .. (slot + 1) * d]);
                    }
                }
            }
        }
    }

    // 3) SparseDecodeMergeCore (NS=65)
    {
        try arena.reset();
        const hq: usize = 16;
        const ns: usize = qsa.bf16.QSA_DECODE_MERGE_NS;
        const d: usize = 256;
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xF4_7200);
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

        for (canonical_merge_cases) |tc| {
            @memcpy(pml.hostSlice(f32).?, pml_clean);
            const ps = pml.hostSlice(f32).?;
            if (tc.clear_row) {
                for (0..ns) |s| {
                    ps[(6 * ns + s) * 2 + 0] = -std.math.inf(f32);
                    ps[(6 * ns + s) * 2 + 1] = 0.0;
                }
            }
            ps[(6 * ns + ns - 1) * 2 + 0] = tc.m;
            ps[(6 * ns + ns - 1) * 2 + 1] = tc.l;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..hq) |h| {
                if (h == 6) try expectRowNaN(got, h * d, d, tc.label) else try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }

    // 4) QsaSmallSMergeCore (NS = 8, 32, 64, 128, 136 including sp = ns - 1 and sp = ns / 2)
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
        const hq: usize = 16;
        const ql: usize = 2;
        const d: usize = 256;
        for ([_]usize{ 8, 32, 64, 128, 136 }) |ns| {
            try arena.reset();
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_7300 + ns);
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
            for (l1_cases) |tc| {
                for ([_]usize{ 1, ns / 2, ns - 1 }) |sp| {
                    @memcpy(pml.hostSlice(f32).?, pml_clean);
                    const ps = pml.hostSlice(f32).?;
                    if (tc.clear_row) {
                        for (0..ns) |s| {
                            ps[(target_row * ns + s) * 2 + 0] = -std.math.inf(f32);
                            ps[(target_row * ns + s) * 2 + 1] = 0.0;
                        }
                    }
                    ps[(target_row * ns + sp) * 2 + 0] = tc.m;
                    ps[(target_row * ns + sp) * 2 + 1] = tc.l;
                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const got = out.hostSlice(u16).?;
                    for (0..(hq * ql)) |r| {
                        if (r == target_row) try expectRowNaN(got, r * d, d, tc.label) else try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
                    }
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: All-empty head (0.0) vs poisoned head (NaN) at NS=64 & NS=65 across all merge kernels + no-zero-test mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const d: usize = 256;

    // 1) QsaDecodeMergeCore at NS=64 (kv_len=2048) and NS=65 (kv_len=2049):
    //    head 2 all-empty (-Inf, 0.0f) -> 0.0f; head 5 poisoned (-Inf, qNaN) -> NaN; others bit-exact.
    for ([_]u32{ 2048, 2049 }) |kv_len| {
        try arena.reset();
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(kv_len, 512, 4);
        const ns: usize = plan.n_splits;
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xE0_1000 + ns);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        // Mixed row: head 2 all-empty (with stale NaN/+Inf in pacc), head 5 poisoned (-Inf, qNaN).
        const ps = pml.hostSlice(f32).?;
        const pa = pacc.hostSlice(f32).?;
        for (0..ns) |s| {
            ps[(2 * ns + s) * 2 + 0] = -std.math.inf(f32);
            ps[(2 * ns + s) * 2 + 1] = 0.0;
            const stale: f32 = if (s % 2 == 0) std.math.nan(f32) else std.math.inf(f32);
            @memset(pa[(2 * ns + s) * d .. (2 * ns + s + 1) * d], stale);
        }
        ps[(5 * ns + ns - 1) * 2 + 0] = -std.math.inf(f32);
        ps[(5 * ns + ns - 1) * 2 + 1] = std.math.nan(f32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 2) {
                try expectRowZero(got, h * d, d, "QsaDecodeMerge mixed all-empty -> 0");
            } else if (h == 5) {
                try expectRowNaN(got, h * d, d, "QsaDecodeMerge mixed poisoned -> NaN");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }

        // Negative mutant: removing the `denom == 0.0f` check from `QsSplitAttnRule::finish` turns all-empty head 2 into NaN!
        const mut_pso = try compilePatchedBundleFc(
            allocator,
            &ctx,
            try plan.mergeBundle(),
            &.none,
            if (ns == 64) "empty_zero_decode_merge_ns64_no_zero_test" else "empty_zero_decode_merge_ns65_no_zero_test",
            "return (denom == 0.0f) ? 0.0f : (num / denom);",
            "return num / denom;",
        );
        const mp: qsa.graphs.DecodeMergeParams = .{ .hq = @intCast(hq) };
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try dispatchRawPso(&enc_m, mut_pso, &.{ pacc, pml }, &.{out}, qsa.graphs.DecodeMergeParams, &mp, .{ @intCast(hq), 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowNaN(out.hostSlice(u16).?, 2 * d, d, "no-zero-test mutant turns all-empty into NaN");
    }

    // 2) QsaDecodeMergeGateCore at NS=64 & NS=65, both .bf16 & .fwht256_rot epilogues + no-zero-test mutant.
    for ([_]usize{ 64, 65 }) |ns| {
        for ([_]qsa.qsa_unified.OutEpilogueKind{ .bf16, .fwht256_rot }) |epi| {
            try arena.reset();
            const m_rows: usize = 2;
            const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(ns), 2 }, .float32);
            const gate_in = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
            const out = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
            fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, m_rows * hq, ns, d, @as(u64, 0xE0_2000) + ns * 4 + @backingInt(epi));
            @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
            const spec: qsa.qsa_unified.DecodeMergeGateSpec = .{
                .pacc = pacc,
                .pml = pml,
                .gate_in = gate_in,
                .out = if (epi == .bf16) out else null,
                .x_rot = if (epi == .fwht256_rot) out else null,
                .epilogue = epi,
                .gate_mode = .pre_sigmoid_bf16,
            };
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const base = try allocator.dupe(u16, out.hostSlice(u16).?);
            defer allocator.free(base);

            const empty_slot: usize = 1 * hq + 3;
            const poison_slot: usize = 1 * hq + 7;
            const ps = pml.hostSlice(f32).?;
            for (0..ns) |s| {
                ps[(empty_slot * ns + s) * 2 + 0] = -std.math.inf(f32);
                ps[(empty_slot * ns + s) * 2 + 1] = 0.0;
            }
            ps[(poison_slot * ns + ns - 1) * 2 + 0] = -std.math.inf(f32);
            ps[(poison_slot * ns + ns - 1) * 2 + 1] = std.math.nan(f32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const got = out.hostSlice(u16).?;
            for (0..(m_rows * hq)) |slot| {
                if (slot == empty_slot) {
                    try expectRowZero(got, slot * d, d, "MergeGate mixed all-empty -> 0");
                } else if (slot == poison_slot) {
                    try expectRowNaN(got, slot * d, d, "MergeGate mixed poisoned -> NaN");
                } else {
                    try std.testing.expectEqualSlices(u16, base[slot * d .. (slot + 1) * d], got[slot * d .. (slot + 1) * d]);
                }
            }

            if (epi == .fwht256_rot) {
                const fc_mg = try qsa.qsa_unified.makeDecodeMergeGateFnConstants(4096, .pre_sigmoid_bf16, @intCast(ns));
                const mut_mg = try compilePatchedBundleFc(
                    allocator,
                    &ctx,
                    qsa.qsa_unified.MERGE_GATE_BUNDLES[@backingInt(epi)],
                    &fc_mg,
                    if (ns == 64) "empty_zero_merge_gate_rot_ns64_no_zero_test" else "empty_zero_merge_gate_rot_ns65_no_zero_test",
                    "return (denom == 0.0f) ? 0.0f : (num / denom);",
                    "return num / denom;",
                );
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                _ = try qsa.qsa_unified.encodeDecodeMergeGateWithPso(&enc_m, mut_mg, spec);
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try expectRowNaN(out.hostSlice(u16).?, empty_slot * d, d, "MergeGate rot no-zero-test mutant turns all-empty into NaN");
            }
        }
    }

    // 3) SparseDecodeMergeCore (NS=65): mixed all-empty head 3 -> 0, poisoned head 9 -> NaN.
    {
        try arena.reset();
        const ns: usize = qsa.bf16.QSA_DECODE_MERGE_NS;
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq, ns, d, 0xE0_3000);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        const ps = pml.hostSlice(f32).?;
        for (0..ns) |s| {
            ps[(3 * ns + s) * 2 + 0] = -std.math.inf(f32);
            ps[(3 * ns + s) * 2 + 1] = 0.0;
        }
        ps[(9 * ns + ns - 1) * 2 + 0] = -std.math.inf(f32);
        ps[(9 * ns + ns - 1) * 2 + 1] = std.math.nan(f32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 3) {
                try expectRowZero(got, h * d, d, "SparseDecodeMerge mixed all-empty -> 0");
            } else if (h == 9) {
                try expectRowNaN(got, h * d, d, "SparseDecodeMerge mixed poisoned -> NaN");
            } else {
                try std.testing.expectEqualSlices(u16, base[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }
    }

    // 4) QsaSmallSMergeCore at NS=64, NS=65 (fast path) and NS=136 (general path): mixed empty + poisoned.
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
        const ql: usize = 2;
        for ([_]usize{ 64, 65, 136 }) |ns| {
            try arena.reset();
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xE0_4000 + ns);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const base = try allocator.dupe(u16, out.hostSlice(u16).?);
            defer allocator.free(base);

            const empty_r: usize = 2 * ql + 0;
            const poison_r: usize = 2 * ql + 1;
            const ps = pml.hostSlice(f32).?;
            for (0..ns) |s| {
                ps[(empty_r * ns + s) * 2 + 0] = -std.math.inf(f32);
                ps[(empty_r * ns + s) * 2 + 1] = 0.0;
            }
            ps[(poison_r * ns + ns - 1) * 2 + 0] = -std.math.inf(f32);
            ps[(poison_r * ns + ns - 1) * 2 + 1] = std.math.nan(f32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const got = out.hostSlice(u16).?;
            for (0..(hq * ql)) |r| {
                if (r == empty_r) {
                    try expectRowZero(got, r * d, d, "SmallSMerge mixed all-empty -> 0");
                } else if (r == poison_r) {
                    try expectRowNaN(got, r * d, d, "SmallSMerge mixed poisoned -> NaN");
                } else {
                    try std.testing.expectEqualSlices(u16, base[r * d .. (r + 1) * d], got[r * d .. (r + 1) * d]);
                }
            }
        }
    }

    // 5) AttnLaneMergeBf16Core: mixed all-empty head (hk=0, g=1, node=0 -> 0.0) + poisoned head (hk=1, g=2, node=0 -> NaN).
    {
        try arena.reset();
        const w: u32 = 4;
        const plan = try attn.lane_attn.LanePlan.init(16, 2, w, 1028, 3);
        const pa_rows: usize = @as(usize, plan.hkv) * @as(usize, plan.ca) * @as(usize, plan.rp);
        const pb_rows: usize = @as(usize, plan.hkv) * @as(usize, plan.ncb) * @as(usize, w) * 16;
        const poa = try arena.allocTensor(&.{@intCast(pa_rows * d)}, .float32);
        const pma = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pla = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
        const pob = try arena.allocTensor(&.{@intCast(pb_rows * d)}, .float32);
        const pmb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const plb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
        const out = try arena.allocTensor(&.{ 1, 16, @intCast(w), @intCast(d) }, .bfloat16);
        @memset(poa.hostSlice(f32).?, 0.5);
        @memset(pma.hostSlice(f32).?, 0.25);
        @memset(pla.hostSlice(f32).?, 1.5);
        @memset(pob.hostSlice(f32).?, 0.25);
        @memset(pmb.hostSlice(f32).?, 0.125);
        @memset(plb.hostSlice(f32).?, 1.0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{ .poa = poa, .pma = pma, .pla = pla, .pob = pob, .pmb = pmb, .plb = plb, .out = out }, plan);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);

        // Set (hk=0, g=1, node=0) -> all splits empty (-Inf, 0.0f) across both poa and pob.
        for (0..plan.ca) |c| {
            const ra = (0 * @as(usize, plan.ca) + c) * @as(usize, plan.rp) + 1 * @as(usize, w) + 0;
            pma.hostSlice(f32).?[ra] = -std.math.inf(f32);
            pla.hostSlice(f32).?[ra] = 0.0;
        }
        for (0..plan.ncb) |c| {
            const rb = ((0 * @as(usize, plan.ncb) + c) * @as(usize, w) + 0) * 16 + 1;
            pmb.hostSlice(f32).?[rb] = -std.math.inf(f32);
            plb.hostSlice(f32).?[rb] = 0.0;
        }
        // Set (hk=1, g=2, node=0) -> one chunk poisoned (-Inf, qNaN) in poa.
        const ra_p = (1 * @as(usize, plan.ca) + 0) * @as(usize, plan.rp) + 2 * @as(usize, w) + 0;
        pma.hostSlice(f32).?[ra_p] = -std.math.inf(f32);
        pla.hostSlice(f32).?[ra_p] = std.math.nan(f32);

        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{ .poa = poa, .pma = pma, .pla = pla, .pob = pob, .pmb = pmb, .plb = plb, .out = out }, plan);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out.hostSlice(u16).?;
        const empty_h: usize = 0 * @as(usize, plan.gqa) + 1;
        const poison_h: usize = 1 * @as(usize, plan.gqa) + 2;
        for (0..16) |hh| {
            for (0..w) |nn| {
                const off = (hh * @as(usize, w) + nn) * d;
                if (hh == empty_h and nn == 0) {
                    try expectRowZero(got, off, d, "AttnLaneMerge mixed all-empty -> 0");
                } else if (hh == poison_h and nn == 0) {
                    try expectRowNaN(got, off, d, "AttnLaneMerge mixed poisoned -> NaN");
                } else {
                    try std.testing.expectEqualSlices(u16, base[off .. off + d], got[off .. off + d]);
                }
            }
        }
    }
}

test "gpu-attn-nonfinite: K=-Inf (Q finite) matches v1 0.0 across served split-attention pairs (indistinguishable from all-empty) + no-zero-test mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;

    // 1) QsaDecodeParts (plain) -> QsaDecodeMerge (NS=64) + revert mutant
    {
        try arena.reset();
        const k_len: u32 = 2048;
        const kb: u32 = 512;
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(k_len, kb, 4);
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xF1_1001);
        fillBf16Small(k.hostSlice(u16).?, 0xF1_1002);
        fillBf16Small(v.hostSlice(u16).?, 0xF1_1003);
        for (0..hq) |h| q.hostSlice(u16).?[h * d + 3] = BF16_POS_QUARTER;
        for (0..kb) |i| blocks.hostSlice(i32).?[i] = @intCast(i);
        // Poison K[kvh=1, all visible, col=3] = -Inf while Q is finite!
        for (0..k_len) |pos| k.hostSlice(u16).?[(1 * k_len + pos) * d + 3] = BF16_NEG_INF;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
        enc.memoryBarrierBuffers();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..8) |h| for (got[h * d .. (h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
        for (8..hq) |h| try expectRowZero(got, h * d, d, "K=-Inf QsaDecodeParts+Merge -> 0 (v1)");

        // No-zero-test mutant: removing `denom == 0.0f` in `QsSplitAttnRule::finish` turns v1 0.0 into NaN!
        const mut_pso = try compilePatchedBundleFc(
            allocator,
            &ctx,
            try plan.mergeBundle(),
            &.none,
            "k_ninf_decode_merge_no_zero_test",
            "return (denom == 0.0f) ? 0.0f : (num / denom);",
            "return num / denom;",
        );
        const mp: qsa.graphs.DecodeMergeParams = .{ .hq = @intCast(hq) };
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        try dispatchRawPso(&enc_m, mut_pso, &.{ pacc, pml }, &.{out}, qsa.graphs.DecodeMergeParams, &mp, .{ 16, 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowNaN(out.hostSlice(u16).?, 8 * d, d, "k_ninf_decode_merge_no_zero_test");
    }

    // 2) QsaDecodeParts (batched, M=3) -> QsaDecodeMergeGate (.bf16 & .fwht256_rot) + no-zero-test mutant
    {
        try arena.reset();
        const m_rows: u32 = 3;
        const kv_base: u32 = 2049;
        const kv_cap: u32 = kv_base + m_rows - 1;
        const kb: u32 = 512;
        const plan = try qsa.decode.QsaDecodeBatchedSplitPlan.init(kv_base, m_rows, kb, 4);
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(m_rows), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_cap), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_cap), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
        const gate_in = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xF1_2001);
        fillBf16Small(k.hostSlice(u16).?, 0xF1_2002);
        fillBf16Small(v.hostSlice(u16).?, 0xF1_2003);
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        for (0..(hq * m_rows)) |r| q.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..m_rows) |r| for (0..kb) |bi| {
            blocks.hostSlice(i32).?[r * kb + bi] = @intCast(bi);
        };
        for (0..kv_cap) |pos| k.hostSlice(u16).?[(1 * kv_cap + pos) * d + 3] = BF16_NEG_INF;

        for ([_]qsa.qsa_unified.OutEpilogueKind{ .bf16, .fwht256_rot }) |epi| {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodePartsBatched(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .gate_in = gate_in,
                .out = if (epi == .bf16) out else null,
                .x_rot = if (epi == .fwht256_rot) out else null,
                .epilogue = epi,
                .gate_mode = .pre_sigmoid_bf16,
            });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..m_rows) |r| {
                for (0..8) |h| for (got[(r * hq + h) * d .. (r * hq + h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (8..hq) |h| try expectRowZero(got, (r * hq + h) * d, d, "K=-Inf DecodePartsBatched+MergeGate -> 0 (v1)");
            }
        }

        // No-zero-test mutant on MergeGate (.bf16)
        const fc_mg = try qsa.qsa_unified.makeDecodeMergeGateFnConstants(4096, .pre_sigmoid_bf16, plan.n_splits);
        const mut_mg = try compilePatchedBundleFc(
            allocator,
            &ctx,
            qsa.qsa_unified.MERGE_GATE_BUNDLES[0],
            &fc_mg,
            "k_ninf_merge_gate_no_zero_test",
            "return (denom == 0.0f) ? 0.0f : (num / denom);",
            "return num / denom;",
        );
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        _ = try qsa.qsa_unified.encodeDecodeMergeGateWithPso(&enc_m, mut_mg, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_in,
            .out = out,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowNaN(out.hostSlice(u16).?, 8 * d, d, "k_ninf_merge_gate_no_zero_test");
    }

    // 3) QsaDecodeParts (tree, M=4, branching tree) -> QsaDecodeMergeGate (.bf16 & .fwht256_rot)
    {
        try arena.reset();
        const m_rows: u32 = 4;
        const p0: u32 = 2049;
        const kb: u32 = 512;
        const plan = try qsa.decode.QsaDecodeTreeSplitPlan.init(p0, m_rows, m_rows, 513, true, kb, 4);
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(m_rows), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(m_rows), @intCast(d) }, .bfloat16);
        const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(m_rows), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(kb) }, .int32);
        const ancb = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
        const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
        const gate_in = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(m_rows), 4096 }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xF1_3001);
        fillBf16Small(k.hostSlice(u16).?, 0xF1_3002);
        fillBf16Small(v.hostSlice(u16).?, 0xF1_3003);
        fillBf16Small(nk.hostSlice(u16).?, 0xF1_3004);
        fillBf16Small(nv.hostSlice(u16).?, 0xF1_3005);
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        for (0..(hq * m_rows)) |r| q.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..m_rows) |r| for (0..kb) |bi| {
            blocks.hostSlice(i32).?[r * kb + bi] = @intCast(bi);
        };
        @memcpy(ancb.hostSlice(u32).?, &[_]u32{ 0b0001, 0b0011, 0b0101, 0b1101 });
        for (0..p0) |pos| k.hostSlice(u16).?[(1 * p0 + pos) * d + 3] = BF16_NEG_INF;
        for (0..m_rows) |u| nk.hostSlice(u16).?[(1 * m_rows + u) * d + 3] = BF16_NEG_INF;

        for ([_]qsa.qsa_unified.OutEpilogueKind{ .bf16, .fwht256_rot }) |epi| {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .nk = nk, .nv = nv, .blocks = blocks, .ancb = ancb, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .gate_in = gate_in,
                .out = if (epi == .bf16) out else null,
                .x_rot = if (epi == .fwht256_rot) out else null,
                .epilogue = epi,
                .gate_mode = .pre_sigmoid_bf16,
            });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..m_rows) |r| {
                for (0..8) |h| for (got[(r * hq + h) * d .. (r * hq + h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (8..hq) |h| try expectRowZero(got, (r * hq + h) * d, d, "K=-Inf DecodePartsTree+MergeGate -> 0 (v1)");
            }
        }
    }

    // 4) SparseDecodeParts -> SparseDecodeMerge (NS=65, K=-Inf -> 0 matching v1) + no-zero-test mutant
    {
        try arena.reset();
        const k_len: u32 = 2048;
        const kb: u32 = 512;
        const ns: u32 = qsa.bf16.QSA_DECODE_MERGE_NS;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xF1_5001);
        fillBf16Small(k.hostSlice(u16).?, 0xF1_5002);
        fillBf16Small(v.hostSlice(u16).?, 0xF1_5003);
        for (0..hq) |h| q.hostSlice(u16).?[h * d + 3] = BF16_POS_QUARTER;
        for (0..kb) |i| blocks.hostSlice(i32).?[i] = @intCast(i);
        for (0..k_len) |pos| k.hostSlice(u16).?[(1 * k_len + pos) * d + 3] = BF16_NEG_INF;

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml }, .{ .ratio = 4, .k_len = k_len, .n_splits = ns, .scale = 1.0 / 16.0 });
        enc.memoryBarrierBuffers();
        _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..8) |h| for (got[h * d .. (h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
        for (8..hq) |h| try expectRowZero(got, h * d, d, "K=-Inf SparseDecodeParts+Merge -> 0 (v1)");

        // No-zero-test mutant on SparseDecodeMergeCore: removing `denom == 0.0f` turns 0.0 into NaN!
        const sparse_merge_bundle = qsa.bf16.kernelBundle(.qsa_gather_decode_merge_bf16);
        const mut_sp = try compilePatchedBundleFc(
            allocator,
            &ctx,
            sparse_merge_bundle,
            &.none,
            "k_ninf_sparse_decode_merge_no_zero_test",
            "return (denom == 0.0f) ? 0.0f : (num / denom);",
            "return num / denom;",
        );
        @memset(out.hostSlice(u16).?, BF16_POS_ONE);
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        const ticket_m = qs.op_contract.mintTestTicket();
        const sp_root = qsa.bf16.graphs.graph_qsa_gather_decode_merge_bf16.single;
        try enc_m.bindPipeline(ticket_m, mut_sp);
        try enc_m.setTensorReadOnly(pacc, comptime qsa.prep.bufSlot(sp_root, "pacc"));
        try enc_m.setTensorReadOnly(pml, comptime qsa.prep.bufSlot(sp_root, "pml"));
        try enc_m.setTensor(out, comptime qsa.prep.bufSlot(sp_root, "out"));
        try enc_m.launchThreadgroups(ticket_m, .{ 16, 1, 1 }, .{ 256, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowNaN(out.hostSlice(u16).?, 8 * d, d, "k_ninf_sparse_decode_merge_no_zero_test");
    }
}

test "gpu-attn-nonfinite: F1 (K=-Inf & Q=-Inf), K=NaN, and Q*K=+Inf on AttnDenseSdpaUnified (Plan 1 & 2, both epilogues, linear/tree/sep-cand) + revert mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const rows: u32 = 4;

    const Case = struct {
        label: []const u8,
        n_keys: u32,
        epi: qsa.qsa_unified.OutEpilogueKind,
        sep_cand: bool,
        tree: bool,
    };
    const cases = [_]Case{
        .{ .label = "P1 linear bf16", .n_keys = 64, .epi = .bf16, .sep_cand = false, .tree = false },
        .{ .label = "P1 linear rot", .n_keys = 64, .epi = .fwht256_rot, .sep_cand = false, .tree = false },
        .{ .label = "P1 sep-cand bf16", .n_keys = 64, .epi = .bf16, .sep_cand = true, .tree = false },
        .{ .label = "P1 sep-cand rot", .n_keys = 64, .epi = .fwht256_rot, .sep_cand = true, .tree = false },
        .{ .label = "P1 tree bf16", .n_keys = 64, .epi = .bf16, .sep_cand = true, .tree = true },
        .{ .label = "P1 tree rot", .n_keys = 64, .epi = .fwht256_rot, .sep_cand = true, .tree = true },
        .{ .label = "P2 linear bf16", .n_keys = 1028, .epi = .bf16, .sep_cand = false, .tree = false },
    };

    for (cases, 0..) |tc, ci| {
        try arena.reset();
        const kv_pos: u32 = tc.n_keys - rows;
        const kv_seq: u32 = if (tc.sep_cand) kv_pos else tc.n_keys;
        const is_p2 = tc.n_keys >= 1024 and tc.epi == .bf16;
        const n_ch: u32 = if (is_p2) 128 else 32;

        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(rows), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_seq), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_seq), @intCast(d) }, .bfloat16);
        const k_cand = if (tc.sep_cand) try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(rows), @intCast(d) }, .bfloat16) else null;
        const v_cand = if (tc.sep_cand) try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(rows), @intCast(d) }, .bfloat16) else null;
        const tm = if (tc.tree) try arena.allocTensor(&.{@intCast(rows)}, .uint32) else null;
        if (tm) |t| @memcpy(t.hostSlice(u32).?, &[_]u32{ 0b0001, 0b0011, 0b0101, 0b1101 });
        const gate_in = try arena.allocTensor(&.{ @intCast(rows), 4096 }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(rows), 4096 }, .bfloat16);
        const maxs = try arena.allocTensor(&.{@intCast(rows * hq * n_ch)}, .float32);
        const sums = try arena.allocTensor(&.{@intCast(rows * hq * n_ch)}, .float32);
        const p1_outs = if (!is_p2) try arena.allocTensor(&.{@intCast(rows * hq * 32 * d)}, .float32) else null;
        const p2_partials = if (is_p2) try arena.allocTensor(&.{@intCast(rows * hq * 128 * d)}, .bfloat16) else null;

        fillBf16Small(q.hostSlice(u16).?, 0xF1_6000 + ci);
        fillBf16Small(k.hostSlice(u16).?, 0xF1_6100 + ci);
        fillBf16Small(v.hostSlice(u16).?, 0xF1_6200 + ci);
        if (k_cand) |kc| fillBf16Small(kc.hostSlice(u16).?, 0xF1_6300 + ci);
        if (v_cand) |vc| fillBf16Small(vc.hostSlice(u16).?, 0xF1_6400 + ci);
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        for (0..(hq * rows)) |r| q.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..(hkv * kv_seq)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        if (k_cand) |kc| for (0..(hkv * rows)) |r| {
            kc.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        };

        const spec: qsa.qsa_unified.DenseSdpaUnifiedSpec = .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .k_cand = k_cand,
            .v_cand = v_cand,
            .tree_mask = tm,
            .gate_in = gate_in,
            .out = if (tc.epi == .bf16) out else null,
            .x_rot = if (tc.epi == .fwht256_rot) out else null,
            .n_keys = tc.n_keys,
            .kv_pos = kv_pos,
            .scale = 1.0 / 16.0,
            .epilogue = tc.epi,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        };

        // Sub-case A (all-scores -Inf via Q=-Inf): QsSplitAttnRule::poison_zero_sum_simd -> NaN!
        {
            const q_idx: usize = (1 * rows + 2) * d + 3;
            const saved = q.hostSlice(u16).?[q_idx];
            q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
            q.hostSlice(u16).?[q_idx] = saved;
            const got = out.hostSlice(u16).?;
            try expectRowNaN(got, (2 * hq + 1) * d, d, tc.label);
            for (got[(2 * hq + 0) * d .. (2 * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
        }

        // Sub-case C (K=NaN): one K=NaN key in chain 5 (pos=5) with a dominant finite score
        // in chain 0 (pos=0, score ~ 256 so chain 5 has factor == 0.0f in CombineCore, exercising
        // both fast::exp(NaN)=NaN in ChainsCore and 0.0f*NaN=NaN in CombineCore) -> heads 8..15 NaN!
        {
            const q_slice = q.hostSlice(u16).?;
            const k_slice = k.hostSlice(u16).?;
            const k_nan_idx: usize = (1 * kv_seq + 5) * d + 3;
            const k_dom_idx: usize = (1 * kv_seq + 0) * d + 0;
            const saved_k_nan = k_slice[k_nan_idx];
            const saved_k_dom = k_slice[k_dom_idx];
            var saved_q_col0: [8 * 4]u16 = undefined;
            const bf16_64: u16 = f32ToBf16(64.0);
            for (8..hq) |h| {
                for (0..rows) |r| {
                    const qi = (h * rows + r) * d + 0;
                    saved_q_col0[(h - 8) * rows + r] = q_slice[qi];
                    q_slice[qi] = bf16_64;
                }
            }
            k_slice[k_dom_idx] = bf16_64;
            k_slice[k_nan_idx] = BF16_QNAN;

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..rows) |r| {
                for (0..8) |h| for (got[(r * hq + h) * d .. (r * hq + h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (8..hq) |h| try expectRowNaN(got, (r * hq + h) * d, d, tc.label);
            }

            // Revert mutants on Plan 1 (ci==0) and Plan 2 (ci==6) ChainsCore: forcing exp_score=0 on
            // NaN score turns the K=NaN rows finite, proving fast::exp(NaN) + 0*NaN in combine is live.
            if (ci == 0 or ci == 6) {
                const c_idx: usize = if (ci == 6) 1 else 0;
                const m_idx: usize = if (ci == 6) 2 else 0;
                const mut_label = if (ci == 6) "dense_sdpa_p2_chains_nan_exp_zero_revert" else "dense_sdpa_p1_chains_nan_exp_zero_revert";
                const mut_chains = try compilePatchedBundleFc(
                    allocator,
                    &ctx,
                    qsa.qsa_unified.DENSE_SDPA_CHAINS_BUNDLES[c_idx],
                    &qs.FnConstants.none,
                    mut_label,
                    "const float exp_score = metal::fast::exp(score - new_max);",
                    "const float exp_score = ((qs_f32_to_bits(score) & 0x7FFFFFFFu) > 0x7F800000u) ? 0.0f : metal::fast::exp(score - new_max);",
                );
                const fc_c = try qsa.qsa_unified.makeDenseSdpaCombineFnConstants(4096, .pre_sigmoid_bf16);
                const pso_comb = try ctx.pipelines.getOrCompileBundleFc(ctx.dev, qsa.qsa_unified.DENSE_SDPA_COMBINE_BUNDLES[m_idx], &fc_c);
                const cp: qsa.unified_graphs.DenseSdpaUnifiedChainsParams = .{
                    .rows = rows,
                    .n_keys = tc.n_keys,
                    .kv_pos = kv_pos,
                    .kv_max_seq = kv_seq,
                    .cand_kv_cap = 0,
                    .h_total = @intCast(hq),
                    .scale = spec.scale,
                    .q_row_off = 0,
                    .q_total_rows = rows,
                };
                const mp: qsa.unified_graphs.DenseSdpaUnifiedCombineParams = .{ .h_total = @intCast(hq), .out_row_off = 0, .out_total_rows = rows };
                var cb_m = try ctx.beginCommandBuffer(false);
                var enc_m = try cb_m.beginCompute();
                const tk_m = qs.op_contract.mintTestTicket();
                try enc_m.bindPipeline(tk_m, mut_chains);
                if (ci == 0) {
                    const rc = qsa.unified_graphs.graph_qsa_dense_sdpa_u_p1_chains_bf16.single;
                    try enc_m.setTensorReadOnly(q, comptime qsa.prep.bufSlot(rc, "queries"));
                    try enc_m.setTensorReadOnly(k, comptime qsa.prep.bufSlot(rc, "keys"));
                    try enc_m.setTensorReadOnly(v, comptime qsa.prep.bufSlot(rc, "values"));
                    try enc_m.setTensor(maxs, comptime qsa.prep.bufSlot(rc, "maxs"));
                    try enc_m.setTensor(sums, comptime qsa.prep.bufSlot(rc, "sums"));
                    try enc_m.setTensor(p1_outs.?, comptime qsa.prep.bufSlot(rc, "outs"));
                    try enc_m.setValue(qsa.unified_graphs.DenseSdpaUnifiedChainsParams, &cp, comptime qsa.prep.paramsSlot(rc));
                    try enc_m.launchThreadgroups(tk_m, .{ 32, @intCast(hkv), rows }, .{ 128, 1, 1 });
                } else {
                    const rc = qsa.unified_graphs.graph_qsa_dense_sdpa_u_p2_chains_bf16.single;
                    try enc_m.setTensorReadOnly(q, comptime qsa.prep.bufSlot(rc, "queries"));
                    try enc_m.setTensorReadOnly(k, comptime qsa.prep.bufSlot(rc, "keys"));
                    try enc_m.setTensorReadOnly(v, comptime qsa.prep.bufSlot(rc, "values"));
                    try enc_m.setTensor(p2_partials.?, comptime qsa.prep.bufSlot(rc, "partials"));
                    try enc_m.setTensor(sums, comptime qsa.prep.bufSlot(rc, "sums"));
                    try enc_m.setTensor(maxs, comptime qsa.prep.bufSlot(rc, "maxs"));
                    try enc_m.setValue(qsa.unified_graphs.DenseSdpaUnifiedChainsParams, &cp, comptime qsa.prep.paramsSlot(rc));
                    try enc_m.launchThreadgroups(tk_m, .{ @intCast(hkv), 128, rows }, .{ 256, 1, 1 });
                }
                enc_m.memoryBarrierBuffers();
                try enc_m.bindSpecializedPipeline(tk_m, pso_comb, &fc_c);
                if (ci == 0) {
                    const rm = qsa.unified_graphs.graph_qsa_dense_sdpa_u_p1_combine_bf16.single;
                    try enc_m.setTensorReadOnly(maxs, comptime qsa.prep.bufSlot(rm, "maxs"));
                    try enc_m.setTensorReadOnly(sums, comptime qsa.prep.bufSlot(rm, "sums"));
                    try enc_m.setTensorReadOnly(p1_outs.?, comptime qsa.prep.bufSlot(rm, "outs"));
                    try enc_m.setTensorReadOnly(gate_in, comptime qsa.prep.bufSlot(rm, "gate_in"));
                    try enc_m.setTensor(out, comptime qsa.prep.bufSlot(rm, "out"));
                    try enc_m.setValue(qsa.unified_graphs.DenseSdpaUnifiedCombineParams, &mp, comptime qsa.prep.paramsSlot(rm));
                } else {
                    const rm = qsa.unified_graphs.graph_qsa_dense_sdpa_u_p2_combine_bf16.single;
                    try enc_m.setTensorReadOnly(p2_partials.?, comptime qsa.prep.bufSlot(rm, "partials"));
                    try enc_m.setTensorReadOnly(sums, comptime qsa.prep.bufSlot(rm, "sums"));
                    try enc_m.setTensorReadOnly(maxs, comptime qsa.prep.bufSlot(rm, "maxs"));
                    try enc_m.setTensorReadOnly(gate_in, comptime qsa.prep.bufSlot(rm, "gate_in"));
                    try enc_m.setTensor(out, comptime qsa.prep.bufSlot(rm, "out"));
                    try enc_m.setValue(qsa.unified_graphs.DenseSdpaUnifiedCombineParams, &mp, comptime qsa.prep.paramsSlot(rm));
                }
                try enc_m.launchThreadgroups(tk_m, .{ 16, 4, rows }, .{ 256, 1, 1 });
                enc_m.end();
                _ = try cb_m.commitAndWait();
                try expectRowAnyFinite(out.hostSlice(u16).?, (0 * hq + 8) * d, d, mut_label);
            }

            k_slice[k_nan_idx] = saved_k_nan;
            k_slice[k_dom_idx] = saved_k_dom;
            for (8..hq) |h| {
                for (0..rows) |r| {
                    q_slice[(h * rows + r) * d + 0] = saved_q_col0[(h - 8) * rows + r];
                }
            }
        }

        // Sub-case D (+Inf score via finite Q*K overflow): Q[h=9, row=1, col=2] * K[kvh=1, pos=5, col=2]
        // overflows f32 to +Inf -> new_max=+Inf, exp(+Inf - +Inf)=NaN, CombineCore qs_simd_max_nan_f32
        // keeps +Inf -> row (row=1, h=9) is exact NaN while sibling heads/rows stay finite.
        {
            const q_slice = q.hostSlice(u16).?;
            const k_slice = k.hostSlice(u16).?;
            var saved_q_col2: [16 * 4]u16 = undefined;
            for (0..hq) |h| {
                for (0..rows) |r| {
                    const qi = (h * rows + r) * d + 2;
                    saved_q_col2[h * rows + r] = q_slice[qi];
                    q_slice[qi] = 0;
                }
            }
            const k_inf_idx: usize = (1 * kv_seq + 5) * d + 2;
            const saved_k_inf = k_slice[k_inf_idx];
            q_slice[(9 * rows + 1) * d + 2] = BF16_HUGE_POS;
            k_slice[k_inf_idx] = BF16_HUGE_POS;

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            try expectRowNaN(got, (1 * hq + 9) * d, d, tc.label);
            for (got[(1 * hq + 8) * d .. (1 * hq + 9) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (got[(0 * hq + 9) * d .. (0 * hq + 10) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (got[(1 * hq + 0) * d .. (1 * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));

            k_slice[k_inf_idx] = saved_k_inf;
            for (0..hq) |h| {
                for (0..rows) |r| {
                    q_slice[(h * rows + r) * d + 2] = saved_q_col2[h * rows + r];
                }
            }
        }

        // Sub-case B (K=-Inf, Q finite -> sum_exp == 0): heads 8..15 match v1 0.0!
        {
            for (0..kv_seq) |pos| k.hostSlice(u16).?[(1 * kv_seq + pos) * d + 3] = BF16_NEG_INF;
            if (k_cand) |kc| for (0..rows) |u| {
                kc.hostSlice(u16).?[(1 * rows + u) * d + 3] = BF16_NEG_INF;
            };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, spec);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..rows) |r| {
                for (0..8) |h| for (got[(r * hq + h) * d .. (r * hq + h + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (8..hq) |h| try expectRowZero(got, (r * hq + h) * d, d, tc.label);
            }
        }

        // No-zero-test mutant on Plan 1 linear bf16 combine: removing `denom == 0.0f` turns all-empty into NaN!
        if (ci == 0) {
            @memset(maxs.hostSlice(f32).?, -std.math.floatMax(f32));
            @memset(sums.hostSlice(f32).?, 0.0);
            @memset(p1_outs.?.hostSlice(f32).?, 0.0);
            const fc_c = try qsa.qsa_unified.makeDenseSdpaCombineFnConstants(4096, .pre_sigmoid_bf16);
            const mut_c = try compilePatchedBundleFc(
                allocator,
                &ctx,
                qsa.qsa_unified.DENSE_SDPA_COMBINE_BUNDLES[0],
                &fc_c,
                "empty_zero_dense_sdpa_combine_no_zero_test",
                "return (denom == 0.0f) ? 0.0f : (num / denom);",
                "return num / denom;",
            );
            const mp: qsa.unified_graphs.DenseSdpaUnifiedCombineParams = .{ .h_total = @intCast(hq), .out_row_off = 0, .out_total_rows = rows };
            const root_p1c = qsa.unified_graphs.graph_qsa_dense_sdpa_u_p1_combine_bf16.single;
            var cb_m = try ctx.beginCommandBuffer(false);
            var enc_m = try cb_m.beginCompute();
            const tk_m = qs.op_contract.mintTestTicket();
            try enc_m.bindSpecializedPipeline(tk_m, mut_c, &fc_c);
            try enc_m.setTensorReadOnly(maxs, comptime qsa.prep.bufSlot(root_p1c, "maxs"));
            try enc_m.setTensorReadOnly(sums, comptime qsa.prep.bufSlot(root_p1c, "sums"));
            try enc_m.setTensorReadOnly(p1_outs.?, comptime qsa.prep.bufSlot(root_p1c, "outs"));
            try enc_m.setTensorReadOnly(gate_in, comptime qsa.prep.bufSlot(root_p1c, "gate_in"));
            try enc_m.setTensor(out, comptime qsa.prep.bufSlot(root_p1c, "out"));
            try enc_m.setValue(qsa.unified_graphs.DenseSdpaUnifiedCombineParams, &mp, comptime qsa.prep.paramsSlot(root_p1c));
            try enc_m.launchThreadgroups(tk_m, .{ 16, 4, rows }, .{ 256, 1, 1 });
            enc_m.end();
            _ = try cb_m.commitAndWait();
            try expectRowNaN(out.hostSlice(u16).?, 0, d, "empty_zero_dense_sdpa_combine_no_zero_test");
        }
    }
}

test "gpu-attn-nonfinite: F1 (Q=-Inf & K=-Inf) and F2 (-3.2e38 sentinel) on QsaSmallSParts and QsaTreeDecodeParts + SmallSMerge" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);

    // A) QsaSmallSPartsCore (F1-Q, F1-K, and F2 -3.2e38 sentinel)
    {
        const ql: u32 = 2;
        const k_len: u32 = 32;
        const kb: u32 = 8;
        const ns: u32 = 16;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        fillBf16Small(q.hostSlice(u16).?, 0xF2_1001);
        fillBf16Small(k.hostSlice(u16).?, 0xF2_1002);
        fillBf16Small(v.hostSlice(u16).?, 0xF2_1003);
        for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..(hkv * k_len)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..ql) |s| for (0..kb) |bi| {
            blocks.hostSlice(i32).?[s * kb + bi] = @intCast(bi);
        };

        // F1-Q: Q[h=2, s=1, col=3] = -Inf
        q.hostSlice(u16).?[(2 * ql + 1) * d + 3] = BF16_NEG_INF;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .offset = k_len - ql, .ratio = 4, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectRowNaN(out.hostSlice(u16).?, (2 * ql + 1) * d, d, "F1-Q QsaSmallSParts+SmallSMerge");

        // F2: score = -3.204e38f (< -3.0e38f sentinel) -> exact V = 2.0f
        @memset(q.hostSlice(u16).?, 0);
        @memset(k.hostSlice(u16).?, 0);
        @memset(v.hostSlice(u16).?, BF16_TWO);
        for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 0] = BF16_NEG_ONE;
        for (0..(hkv * k_len)) |r| k.hostSlice(u16).?[r * d + 0] = BF16_HUGE_POS;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .offset = k_len - ql, .ratio = 4, .scale = 0.6931471805599453 });
            enc.memoryBarrierBuffers();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(BF16_TWO, bits);
    }

    // B) QsaTreeDecodePartsCore (tree_mode=true & false: F1-Q + F2 -3.2e38 sentinel)
    for ([_]bool{ false, true }) |tree_mode| {
        try arena.reset();
        const ql: u32 = 2;
        const p0: u32 = 16;
        const kb: u32 = 4;
        const ns: u32 = 65;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

        fillBf16Small(q.hostSlice(u16).?, 0xF2_2001);
        fillBf16Small(hk.hostSlice(u16).?, 0xF2_2002);
        fillBf16Small(hv.hostSlice(u16).?, 0xF2_2003);
        fillBf16Small(nk.hostSlice(u16).?, 0xF2_2004);
        fillBf16Small(nv.hostSlice(u16).?, 0xF2_2005);
        for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..ql) |s| {
            for (0..kb) |bi| blocks.hostSlice(i32).?[s * kb + bi] = @intCast(bi);
            anc.hostSlice(u32).?[s] = (@as(u32, 1) << @intCast(s + 1)) - 1;
        }
        q.hostSlice(u16).?[(3 * ql + 0) * d + 3] = BF16_NEG_INF;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q,
                .hk = hk,
                .hv = hv,
                .nk = nk,
                .nv = nv,
                .blocks = blocks,
                .anc_mask = anc,
                .pacc = pacc,
                .pml = pml,
                .p0 = p0,
                .ratio = 4,
                .scale = 1.0 / 16.0,
                .nb_blk_limit = 4,
                .ns = ns,
                .ch = 32,
                .tree_mode = tree_mode,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectRowNaN(out.hostSlice(u16).?, (3 * ql + 0) * d, d, "F1-Q QsaTreeDecodeParts+SmallSMerge");

        // F2: score = -3.204e38f -> exact V = 2.0f
        @memset(q.hostSlice(u16).?, 0);
        @memset(hk.hostSlice(u16).?, 0);
        @memset(nk.hostSlice(u16).?, 0);
        @memset(hv.hostSlice(u16).?, BF16_TWO);
        @memset(nv.hostSlice(u16).?, BF16_TWO);
        for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 0] = BF16_NEG_ONE;
        for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 0] = BF16_HUGE_POS;
        for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 0] = BF16_HUGE_POS;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q,
                .hk = hk,
                .hv = hv,
                .nk = nk,
                .nv = nv,
                .blocks = blocks,
                .anc_mask = anc,
                .pacc = pacc,
                .pml = pml,
                .p0 = p0,
                .ratio = 4,
                .scale = 0.6931471805599453,
                .nb_blk_limit = 4,
                .ns = ns,
                .ch = 32,
                .tree_mode = tree_mode,
            });
            enc.memoryBarrierBuffers();
            _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
        }
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(BF16_TWO, bits);
    }
}

test "gpu-attn-nonfinite: F2 (-3.2e38 sentinel) on QsaDecodeParts and SparseDecodeParts" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const k_len: u32 = 2048;
    const kb: u32 = 512;
    const scale_ln2: f32 = 0.6931471805599453;

    const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
    const blocks_3d = try arena.allocTensor(&.{ 1, 1, @intCast(kb) }, .int32);
    const blocks_2d = try arena.allocTensor(&.{ 1, @intCast(kb) }, .int32);
    @memset(q.hostSlice(u16).?, 0);
    @memset(k.hostSlice(u16).?, 0);
    @memset(v.hostSlice(u16).?, BF16_TWO);
    for (0..hq) |h| q.hostSlice(u16).?[h * d + 0] = BF16_NEG_ONE;
    for (0..(hkv * k_len)) |r| k.hostSlice(u16).?[r * d + 0] = BF16_HUGE_POS;
    // Select only block 0 (4 tokens, rest sentinel 0x7fffffff) so single-split F2 is isolated.
    @memset(blocks_3d.hostSlice(i32).?, 0x7fffffff);
    @memset(blocks_2d.hostSlice(i32).?, 0x7fffffff);
    blocks_3d.hostSlice(i32).?[0] = 0;
    blocks_2d.hostSlice(i32).?[0] = 0;

    // 1) QsaDecodeParts + QsaDecodeMerge
    {
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(k_len, kb, 4);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks_3d, .pacc = pacc, .pml = pml, .plan = plan, .scale = scale_ln2 });
        enc.memoryBarrierBuffers();
        _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
        enc.end();
        _ = try cb.commitAndWait();
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(BF16_TWO, bits);
    }

    // 2) SparseDecodeParts + SparseDecodeMerge
    {
        const ns: u32 = qsa.bf16.QSA_DECODE_MERGE_NS;
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks_2d, .pacc = pacc, .pml = pml }, .{ .ratio = 4, .k_len = k_len, .n_splits = ns, .scale = scale_ln2 });
        enc.memoryBarrierBuffers();
        _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(BF16_TWO, bits);
    }
}

test "gpu-attn-nonfinite: QsaTreeDecSoloMultiqCore (q_len=2..8) K=NaN/+Inf, partial-tile all-NaN, F1-Q, F1-K, and F2 -3.2e38 sentinel" {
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
        const ql: usize = q_len;
        const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(q_len));

        // 1) K=NaN, K=+Inf, F1-Q, and F1-K (canonical Rule 1: pml = (-Inf, NaN) for NaN/+Inf; (-Inf, 0) -> NaN out for F1)
        {
            try arena.reset();
            const p0: u32 = 32;
            const kb: u32 = 8;
            const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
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
            fillBf16Small(nk.hostSlice(u16).?, 0xF4_A002 + q_len);
            fillBf16Small(nv.hostSlice(u16).?, 0xF4_A003 + q_len);
            fillBf16Small(hk.hostSlice(u16).?, 0xF4_A004 + q_len);
            fillBf16Small(hv.hostSlice(u16).?, 0xF4_A005 + q_len);
            for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..ql) |w| {
                for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = @intCast(bi);
                anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            }
            const spec: ts.TreeDecSoloSpec = .{
                .qb = q,
                .nkb = nk,
                .nvb = nv,
                .blkb = blk,
                .ancb = anc,
                .hk0 = hk,
                .hv0 = hv,
                .pacc = pacc,
                .pml = pml,
                .ratio = 4,
                .scale = 1.0 / 16.0,
                .m_chunk = q_len,
                .q_len = q_len,
                .p0 = p0,
                .nk_len = q_len,
                .tree_mode = false,
                .kb = kb,
            };

            // Baseline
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

            // K=NaN and K=+Inf (col=3 has q=+0.25 > 0 pinned on every head/row)
            for ([_]u16{ BF16_QNAN, BF16_POS_INF }) |k_bits| {
                const k_idx: usize = (1 * p0 + 2) * d + 3;
                const saved = hk.hostSlice(u16).?[k_idx];
                hk.hostSlice(u16).?[k_idx] = k_bits;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
                enc.memoryBarrierBuffers();
                _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
                hk.hostSlice(u16).?[k_idx] = saved;

                const pml_s = pml.hostSlice(f32).?;
                for (8..hq) |h| {
                    for (0..ql) |w| {
                        const pidx = (h * ql + w) * ns + 0;
                        try std.testing.expectEqual(-std.math.inf(f32), pml_s[pidx * 2 + 0]);
                        try std.testing.expect(std.math.isNan(pml_s[pidx * 2 + 1]));
                        try expectRowNaN(out.hostSlice(u16).?, (h * ql + w) * d, d, "TreeDecSolo K=NaN/+Inf");
                    }
                }
            }

            // F1-Q: Q[h=1, w=ql-1, col=3] = -Inf
            {
                const q_idx: usize = (1 * ql + (ql - 1)) * d + 3;
                const saved = q.hostSlice(u16).?[q_idx];
                q.hostSlice(u16).?[q_idx] = BF16_NEG_INF;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
                enc.memoryBarrierBuffers();
                _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
                q.hostSlice(u16).?[q_idx] = saved;
                const got = out.hostSlice(u16).?;
                for (0..hq) |h| for (0..ql) |w| {
                    const off = (h * ql + w) * d;
                    if (h == 1 and w == ql - 1) try expectRowNaN(got, off, d, "TreeDecSolo F1-Q") else try std.testing.expectEqualSlices(u16, base_out[off .. off + d], got[off .. off + d]);
                };
            }

            // K=-Inf, Q finite -> all scores -Inf -> matches v1 0.0 (while F1-Q above stays NaN via q_nf)
            {
                for (0..p0) |pos| hk.hostSlice(u16).?[(1 * p0 + pos) * d + 3] = BF16_NEG_INF;
                for (0..ql) |u| nk.hostSlice(u16).?[(1 * ql + u) * d + 3] = BF16_NEG_INF;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, spec);
                enc.memoryBarrierBuffers();
                _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
                enc.end();
                _ = try cb.commitAndWait();
                const got = out.hostSlice(u16).?;
                for (0..hq) |h| for (0..ql) |w| {
                    const off = (h * ql + w) * d;
                    if (h >= 8) try expectRowZero(got, off, d, "TreeDecSolo K=-Inf -> 0 (v1)") else try std.testing.expectEqualSlices(u16, base_out[off .. off + d], got[off .. off + d]);
                };
            }
        }

        // 2) Partial-tile all-NaN (4 valid NaN tokens + 4 masked -Inf lanes)
        {
            try arena.reset();
            const p0: u32 = 4;
            const kb: u32 = 1;
            const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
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
            for (0..4) |pos| hk.hostSlice(u16).?[pos * d + 1] = BF16_QNAN;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, .{
                .qb = q,
                .nkb = nk,
                .nvb = nv,
                .blkb = blk,
                .ancb = anc,
                .hk0 = hk,
                .hv0 = hv,
                .pacc = pacc,
                .pml = pml,
                .ratio = 4,
                .scale = 1.0 / 16.0,
                .m_chunk = q_len,
                .q_len = q_len,
                .p0 = p0,
                .nk_len = q_len,
                .tree_mode = false,
                .kb = kb,
            });
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            const pml_s = pml.hostSlice(f32).?;
            for (0..8) |h| for (0..ql) |w| {
                const pidx = (h * ql + w) * ns + 0;
                try std.testing.expectEqual(-std.math.inf(f32), pml_s[pidx * 2 + 0]);
                try std.testing.expect(std.math.isNan(pml_s[pidx * 2 + 1]));
                try expectRowNaN(out.hostSlice(u16).?, (h * ql + w) * d, d, "TreeDecSolo partial-tile all-NaN");
            };
        }

        // 3) F2: <= -3.0e38 finite score sentinel across 2 tiles -> exact 2.0f average
        {
            try arena.reset();
            const p0: u32 = 16;
            const kb: u32 = 4;
            const ns = try ts.planTreeDecSoloSplits(p0, q_len, q_len, kb, 4, 0);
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
            for (0..(hq * ql)) |r| q.hostSlice(u16).?[r * d + 0] = BF16_NEG_ONE;
            for (0..hkv) |hkv_i| {
                for (0..p0) |pos| {
                    hk.hostSlice(u16).?[(hkv_i * p0 + pos) * d + 0] = BF16_HUGE_POS;
                    const v_val: u16 = if (pos < 8) BF16_POS_ONE else BF16_THREE;
                    for (0..d) |c| hv.hostSlice(u16).?[(hkv_i * p0 + pos) * d + c] = v_val;
                }
                for (0..ql) |u| {
                    nk.hostSlice(u16).?[(hkv_i * ql + u) * d + 0] = BF16_HUGE_POS;
                    for (0..d) |c| nv.hostSlice(u16).?[(hkv_i * ql + u) * d + c] = BF16_TWO;
                }
            }
            for (0..ql) |w| {
                for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = @intCast(bi);
                anc.hostSlice(u32).?[w] = (@as(u32, 1) << @intCast(w + 1)) - 1;
            }
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, .{
                .qb = q,
                .nkb = nk,
                .nvb = nv,
                .blkb = blk,
                .ancb = anc,
                .hk0 = hk,
                .hv0 = hv,
                .pacc = pacc,
                .pml = pml,
                .ratio = 4,
                .scale = 0.6931471805599453,
                .m_chunk = q_len,
                .q_len = q_len,
                .p0 = p0,
                .nk_len = q_len,
                .tree_mode = false,
                .kb = kb,
            });
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(BF16_TWO, bits);
        }
    }
}

test "gpu-attn-nonfinite: F4 MergeGate NS=65 underflowed tail w==0 with pacc=+Inf gives NaN (while empty tail l==0 with stale +Inf/NaN keeps NS=64 bits, both epilogues) + revert mutants" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const d: usize = 256;
    for ([_]qsa.qsa_unified.OutEpilogueKind{ .bf16, .fwht256_rot }) |epi| {
        try arena.reset();
        const pacc64 = try arena.allocTensor(&.{ 1, @intCast(hq), 64, @intCast(d) }, .float32);
        const pml64 = try arena.allocTensor(&.{ 1, @intCast(hq), 64, 2 }, .float32);
        const pacc65 = try arena.allocTensor(&.{ 1, @intCast(hq), 65, @intCast(d) }, .float32);
        const pml65 = try arena.allocTensor(&.{ 1, @intCast(hq), 65, 2 }, .float32);
        const gate_in = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const out64 = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        const out65 = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
        fillPaccPml(pacc64.hostSlice(f32).?, pml64.hostSlice(f32).?, hq, 64, d, @as(u64, 0xF4_6500) + @backingInt(epi));
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);

        for (0..hq) |h| {
            for (0..64) |sp| {
                pml65.hostSlice(f32).?[(h * 65 + sp) * 2 + 0] = pml64.hostSlice(f32).?[(h * 64 + sp) * 2 + 0];
                pml65.hostSlice(f32).?[(h * 65 + sp) * 2 + 1] = pml64.hostSlice(f32).?[(h * 64 + sp) * 2 + 1];
                @memcpy(
                    pacc65.hostSlice(f32).?[(h * 65 + sp) * d .. (h * 65 + sp + 1) * d],
                    pacc64.hostSlice(f32).?[(h * 64 + sp) * d .. (h * 64 + sp + 1) * d],
                );
            }
            // Empty tail split 64 (`l == 0`, `m == -Inf`) with stale `+Inf` (heads 0..7) and
            // stale `NaN` (heads 8..15) in pacc[64] -> MUST match NS=64 bit-for-bit!
            pml65.hostSlice(f32).?[(h * 65 + 64) * 2 + 0] = -std.math.inf(f32);
            pml65.hostSlice(f32).?[(h * 65 + 64) * 2 + 1] = 0.0;
            const stale_val: f32 = if (h < 8) std.math.inf(f32) else std.math.nan(f32);
            @memset(pacc65.hostSlice(f32).?[(h * 65 + 64) * d .. (h * 65 + 65) * d], stale_val);
        }

        const spec64: qsa.qsa_unified.DecodeMergeGateSpec = .{
            .pacc = pacc64,
            .pml = pml64,
            .gate_in = gate_in,
            .out = if (epi == .bf16) out64 else null,
            .x_rot = if (epi == .fwht256_rot) out64 else null,
            .epilogue = epi,
            .gate_mode = .pre_sigmoid_bf16,
        };
        const spec65: qsa.qsa_unified.DecodeMergeGateSpec = .{
            .pacc = pacc65,
            .pml = pml65,
            .gate_in = gate_in,
            .out = if (epi == .bf16) out65 else null,
            .x_rot = if (epi == .fwht256_rot) out65 else null,
            .epilogue = epi,
            .gate_mode = .pre_sigmoid_bf16,
        };
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec64);
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec65);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try std.testing.expectEqualSlices(u16, out64.hostSlice(u16).?, out65.hostSlice(u16).?);

        const fc_mg = try qsa.qsa_unified.makeDecodeMergeGateFnConstants(4096, .pre_sigmoid_bf16, 65);
        const mg_bundle = qsa.qsa_unified.MERGE_GATE_BUNDLES[@backingInt(epi)];

        // Mutant without empty-tail sentinel (`always with_tail`): fails bit-exact NS=64 check on stale +Inf/NaN!
        {
            const mut_no_sent = try compilePatchedBundleFc(
                allocator,
                &ctx,
                mg_bundle,
                &fc_mg,
                if (epi == .bf16) "f4_merge_gate_bf16_always_with_tail" else "f4_merge_gate_rot_always_with_tail",
                "a0 = (tail_w < 0.0f) ? a0 : with_tail;",
                "a0 = with_tail;",
            );
            var cb_s = try ctx.beginCommandBuffer(false);
            var enc_s = try cb_s.beginCompute();
            _ = try qsa.qsa_unified.encodeDecodeMergeGateWithPso(&enc_s, mut_no_sent, spec65);
            enc_s.end();
            _ = try cb_s.commitAndWait();
            const got_s = out65.hostSlice(u16).?;
            try std.testing.expect(!std.mem.eql(u16, out64.hostSlice(u16).?, got_s));
            for (got_s[0..d]) |b| try std.testing.expect(isBf16NonFinite(b));
            try expectRowNaN(got_s, 8 * d, d, "always_with_tail stale NaN");
        }

        // Now set head 3 split 64 to active (`l = 1.0`, `m = -200.0` so `w = exp2(-200 - M)` underflows to `0.0`) with `pacc = +Inf` -> MUST be NaN (F4)!
        pml65.hostSlice(f32).?[(3 * 65 + 64) * 2 + 0] = -200.0;
        pml65.hostSlice(f32).?[(3 * 65 + 64) * 2 + 1] = 1.0;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, spec65);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got = out65.hostSlice(u16).?;
        for (0..hq) |h| {
            if (h == 3) {
                try expectRowNaN(got, h * d, d, "F4 MergeGate NS=65 underflowed tail pacc=+Inf");
            } else {
                try std.testing.expectEqualSlices(u16, out64.hostSlice(u16).?[h * d .. (h + 1) * d], got[h * d .. (h + 1) * d]);
            }
        }

        // Revert mutant restoring `tail_w == 0.0f` skip -> turns F4 finite!
        const mut_mg = try compilePatchedBundleFc(
            allocator,
            &ctx,
            mg_bundle,
            &fc_mg,
            if (epi == .bf16) "f4_merge_gate_bf16_tail_w_revert" else "f4_merge_gate_rot_tail_w_revert",
            "a0 = (tail_w < 0.0f) ? a0 : with_tail;",
            "a0 = (tail_w == 0.0f) ? a0 : with_tail;",
        );
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        _ = try qsa.qsa_unified.encodeDecodeMergeGateWithPso(&enc_m, mut_mg, spec65);
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowAnyFinite(out65.hostSlice(u16).?, 3 * d, d, "f4_merge_gate_tail_w_revert");
    }
}

test "gpu-attn-nonfinite: F3 AttnLanePartial/Tail/Merge propagates full-chunk K=NaN (partial & tail) + revert mutant" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const h: u32 = 16;
    const hkv: u32 = 2;
    const w: u32 = 4;
    const total_keys: u32 = 1028; // P=1024 (2 full 512-key chunks: [0..512), [512..1024)) + W=4 tail tokens!
    const plan = try attn.lane_attn.LanePlan.init(h, hkv, w, total_keys, 3);
    const d: usize = 256;
    const scale: f32 = 1.0 / 16.0;

    const q = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(w), @intCast(d) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(total_keys), @intCast(d) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(total_keys), @intCast(d) }, .bfloat16);
    const paths = try arena.allocTensor(&.{@intCast(w * plan.maxd)}, .int32);
    const depths = try arena.allocTensor(&.{@intCast(w)}, .int32);
    @memcpy(depths.hostSlice(i32).?, &[_]i32{ 0, 1, 2, 3 });
    @memset(paths.hostSlice(i32).?, -1);
    for (0..w) |r| for (0..(r + 1)) |dd| {
        paths.hostSlice(i32).?[r * plan.maxd + dd] = @intCast(dd);
    };

    const pa_rows: usize = @as(usize, hkv) * @as(usize, plan.ca) * @as(usize, plan.rp);
    const pb_rows: usize = @as(usize, hkv) * @as(usize, plan.ncb) * @as(usize, w) * 16;
    const poa = try arena.allocTensor(&.{@intCast(pa_rows * d)}, .float32);
    const pma = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
    const pla = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
    const pob = try arena.allocTensor(&.{@intCast(pb_rows * d)}, .float32);
    const pmb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
    const plb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(w), @intCast(d) }, .bfloat16);

    fillBf16Small(q.hostSlice(u16).?, 0xF3_1001);
    fillBf16Small(k.hostSlice(u16).?, 0xF3_1002);
    fillBf16Small(v.hostSlice(u16).?, 0xF3_1003);
    const k_clean = try allocator.dupe(u16, k.hostSlice(u16).?);
    defer allocator.free(k_clean);

    const k_sh: i64 = @intCast(@as(usize, total_keys) * d);
    const k_ss: i64 = @intCast(d);

    const runLane = struct {
        fn go(
            c: *qs.Context,
            pl: attn.lane_attn.LanePlan,
            sc: f32,
            sh: i64,
            ss: i64,
            qt: qs.Tensor,
            kt: qs.Tensor,
            vt: qs.Tensor,
            pt: qs.Tensor,
            dt: qs.Tensor,
            poat: qs.Tensor,
            pmat: qs.Tensor,
            plat: qs.Tensor,
            pobt: qs.Tensor,
            pmbt: qs.Tensor,
            plbt: qs.Tensor,
            ot: qs.Tensor,
        ) !void {
            var cb = try c.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.lane_attn.encodeLanePartial(c.dev, &c.pipelines, &enc, .{ .q = qt, .k = kt, .v = vt, .po = poat, .pm = pmat, .pl = plat }, .{ .plan = pl, .scale = sc, .k_sh = sh, .k_ss = ss, .v_sh = sh, .v_ss = ss });
            enc.memoryBarrierBuffers();
            _ = try attn.lane_attn.encodeLaneTail(c.dev, &c.pipelines, &enc, .{ .q = qt, .k = kt, .v = vt, .paths = pt, .depths = dt, .poa = poat, .pma = pmat, .pla = plat, .po = pobt, .pm = pmbt, .pl = plbt }, .{ .plan = pl, .scale = sc, .k_sh = sh, .k_ss = ss, .v_sh = sh, .v_ss = ss });
            enc.memoryBarrierBuffers();
            _ = try attn.lane_attn.encodeLaneMerge(c.dev, &c.pipelines, &enc, .{ .poa = poat, .pma = pmat, .pla = plat, .pob = pobt, .pmb = pmbt, .plb = plbt, .out = ot }, pl);
            enc.end();
            _ = try cb.commitAndWait();
        }
    }.go;

    try runLane(&ctx, plan, scale, k_sh, k_ss, q, k, v, paths, depths, poa, pma, pla, pob, pmb, plb, out);
    const base = try allocator.dupe(u16, out.hostSlice(u16).?);
    defer allocator.free(base);
    for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

    // Sub-case A (F3 partial chunk): NaN K in channel 5 across ALL 512 keys [512..1024) of kvh=1!
    for (512..1024) |pos| k.hostSlice(u16).?[(1 * total_keys + pos) * d + 5] = BF16_QNAN;
    try runLane(&ctx, plan, scale, k_sh, k_ss, q, k, v, paths, depths, poa, pma, pla, pob, pmb, plb, out);
    {
        const got = out.hostSlice(u16).?;
        for (0..8) |hh| for (0..w) |rr| try std.testing.expectEqualSlices(u16, base[(hh * w + rr) * d .. (hh * w + rr + 1) * d], got[(hh * w + rr) * d .. (hh * w + rr + 1) * d]);
        for (8..h) |hh| for (0..w) |rr| try expectRowNaN(got, (hh * w + rr) * d, d, "F3 LanePartial full-chunk NaN");
    }

    // Revert mutant on LaneMerge: skipping `mc == -INFINITY` drops the canonical `(-Inf, NaN)` chunk and returns finite!
    {
        const merge_bundle = attn.lane_attn.allServedBundles()[2];
        var fc_m: qs.FnConstants = .{};
        try fc_m.putInt32(0, @intCast(plan.gqa));
        const src0 = merge_bundle.msl_source.?;
        const p1 = try applyUniquePatch(
            allocator,
            src0,
            "f3_lane_merge_r1",
            "const float mc = pma[row_a];\n            const float lc = pla[row_a];\n            all_ok &= ::qs_hooks::QsSplitAttnRule::ml_ok(mc, lc);\n            if (lc == 0.0f) continue;",
            "const float mc = pma[row_a];\n            if (mc == -INFINITY) continue;\n            const float lc = pla[row_a];",
        );
        defer allocator.free(p1);
        const mut_pso = try ctx.pipelines.getOrCompileLangFc(ctx.dev, .msl, p1, merge_bundle.fn_name_z, merge_bundle.math_mode, &fc_m);
        const mp: attn.graphs.AttnLaneMergeParams = .{ .w = @intCast(plan.w), .pt = @intCast(plan.pt), .ncb = @intCast(plan.ncb), .ca = @intCast(plan.ca), .rpa = @intCast(plan.rp) };
        const root_lm = attn.graphs.graph_attn_lane_merge_d256_bf16.single;
        var cb_m = try ctx.beginCommandBuffer(false);
        var enc_m = try cb_m.beginCompute();
        const tk_m = qs.op_contract.mintTestTicket();
        try enc_m.bindSpecializedPipeline(tk_m, mut_pso, &fc_m);
        try enc_m.setTensorReadOnly(poa, comptime attn.common.bufSlot(root_lm, "poa"));
        try enc_m.setTensorReadOnly(pma, comptime attn.common.bufSlot(root_lm, "pma"));
        try enc_m.setTensorReadOnly(pla, comptime attn.common.bufSlot(root_lm, "pla"));
        try enc_m.setTensorReadOnly(pob, comptime attn.common.bufSlot(root_lm, "pob"));
        try enc_m.setTensorReadOnly(pmb, comptime attn.common.bufSlot(root_lm, "pmb"));
        try enc_m.setTensorReadOnly(plb, comptime attn.common.bufSlot(root_lm, "plb"));
        try enc_m.setTensor(out, comptime attn.common.bufSlot(root_lm, "out"));
        try enc_m.setValue(attn.graphs.AttnLaneMergeParams, &mp, comptime attn.common.paramsSlot(root_lm));
        try enc_m.launchThreadgroups(tk_m, .{ plan.hkv, plan.w * plan.gqa, 1 }, .{ 32, 1, 1 });
        enc_m.end();
        _ = try cb_m.commitAndWait();
        try expectRowAnyFinite(out.hostSlice(u16).?, (8 * w + 0) * d, d, "f3_lane_merge_skip_ninf_revert");
    }

    // Sub-case B (F3 tail chunk): NaN K in channel 5 across ALL tail tokens [1024..1028) of kvh=1!
    @memcpy(k.hostSlice(u16).?, k_clean);
    for (1024..1028) |pos| k.hostSlice(u16).?[(1 * total_keys + pos) * d + 5] = BF16_QNAN;
    try runLane(&ctx, plan, scale, k_sh, k_ss, q, k, v, paths, depths, poa, pma, pla, pob, pmb, plb, out);
    {
        const got = out.hostSlice(u16).?;
        for (0..8) |hh| for (0..w) |rr| try std.testing.expectEqualSlices(u16, base[(hh * w + rr) * d .. (hh * w + rr + 1) * d], got[(hh * w + rr) * d .. (hh * w + rr + 1) * d]);
        for (8..h) |hh| for (0..w) |rr| try expectRowNaN(got, (hh * w + rr) * d, d, "F3 LaneTail full-chunk NaN");
    }
}

test "gpu-attn-nonfinite: AttnDenseNaxCore (2-pass) K=NaN -> NaN and K=-Inf (sum=0) -> 0.0 (v1)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const h: u32 = 4;
    const hkv: u32 = 2;
    const ql: u32 = 64;
    const kl: u32 = 64;
    const dk: u32 = 128;
    const dv: u32 = 128;
    const q = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ql), @intCast(dk) }, .bfloat16);
    const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kl), @intCast(dk) }, .bfloat16);
    const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kl), @intCast(dv) }, .bfloat16);
    const sinks = try arena.allocTensor(&.{@intCast(h)}, .bfloat16);
    const state_a = try arena.allocTensor(&.{@intCast(h * ql * (dv + 2))}, .float32);
    const state_b = try arena.allocTensor(&.{@intCast(h * ql * (dv + 2))}, .float32);
    const out = try arena.allocTensor(&.{ 1, @intCast(h), @intCast(ql), @intCast(dv) }, .bfloat16);
    fillBf16Small(q.hostSlice(u16).?, 0xF1_8001);
    fillBf16Small(k.hostSlice(u16).?, 0xF1_8002);
    fillBf16Small(v.hostSlice(u16).?, 0xF1_8003);
    @memset(sinks.hostSlice(u16).?, 0);
    @memset(state_a.hostSlice(f32).?, 0.0);
    @memset(state_b.hostSlice(f32).?, 0.0);
    for (0..(h * ql)) |r| q.hostSlice(u16).?[r * dk + 3] = BF16_POS_QUARTER;

    const meta1: attn.nax_attention.DenseNaxMeta = .{
        .B = 1,
        .H = h,
        .HKV = hkv,
        .DK = dk,
        .qL = ql,
        .kL = kl,
        .wn = 1,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
        .window = 0,
        .do_causal = true,
        .has_sinks = false,
        .first_pass = true,
        .last_pass = false,
        .kb_begin = 0,
        .kb_end = 1,
        .q_strides = .{ @intCast(h * ql * dk), @intCast(ql * dk), @intCast(dk) },
        .k_strides = .{ @intCast(hkv * kl * dk), @intCast(kl * dk), @intCast(dk) },
        .v_strides = .{ @intCast(hkv * kl * dv), @intCast(kl * dv), @intCast(dv) },
        .o_strides = .{ @intCast(h * ql * dv), @intCast(ql * dv), @intCast(dv) },
    };
    var meta2 = meta1;
    meta2.first_pass = false;
    meta2.last_pass = true;
    meta2.kb_begin = 1;
    meta2.kb_end = 2;

    // 1) K=-Inf across kvh=1 -> sum_score == 0 -> finish_rcp(0.0f) == 0.0f (matches v1).
    for (0..kl) |pos| k.hostSlice(u16).?[(1 * kl + pos) * dk + 3] = BF16_NEG_INF;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_a, .out = out, .state_out = state_b }, meta1);
        enc.memoryBarrierBuffers();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_b, .out = out, .state_out = state_a }, meta2);
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..2) |hh| for (got[hh * ql * dv .. (hh + 1) * ql * dv]) |b| try std.testing.expect(!isBf16NonFinite(b));
        for (2..4) |hh| for (0..ql) |rr| try expectRowZero(got, (hh * ql + rr) * dv, dv, "K=-Inf AttnDenseNax 2-pass -> 0 (v1)");
    }

    // 2) K=NaN in kvh=1 -> poisoned (-Inf, qNaN) across pass 1 -> finish_rcp(qNaN) -> NaN.
    for (0..kl) |pos| k.hostSlice(u16).?[(1 * kl + pos) * dk + 3] = BF16_QNAN;
    {
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_a, .out = out, .state_out = state_b }, meta1);
        enc.memoryBarrierBuffers();
        _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_b, .out = out, .state_out = state_a }, meta2);
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..2) |hh| for (got[hh * ql * dv .. (hh + 1) * ql * dv]) |b| try std.testing.expect(!isBf16NonFinite(b));
        for (2..4) |hh| for (0..ql) |rr| try expectRowNaN(got, (hh * ql + rr) * dv, dv, "K=NaN AttnDenseNax 2-pass -> NaN");
    }
}

test "gpu-attn-nonfinite: All 9 split/dense producers obey QsSplitAttnRule (+Inf/-Inf/NaN Q, M=1,2,4,8, tree mask, all-masked split, partly-empty, all-empty)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const hq: usize = 16;
    const hkv: usize = 2;
    const d: usize = 256;
    const pso_sm_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
    const q_bad_vals = [_]u16{ BF16_POS_INF, BF16_NEG_INF, BF16_QNAN };

    // 1) QsaDecodePartsCore: M=1 (encodeDecodeParts), M=2,4,8 (encodeDecodePartsBatched), M=4 tree (encodeDecodePartsTree)
    {
        const ratio: u32 = qsa.graphs.RATIO_SERVED;
        const served_kb: u32 = qsa.graphs.PREFILL_TOPK_CAP;
        const served_min_kv: u32 = served_kb * ratio;

        // 1a) M=1: partly empty, all-masked split (blocks=-1 -> pml=(-Inf,0) matching v1), and all-empty head (blocks=INT_MAX -> 0)
        try arena.reset();
        const plan = try qsa.decode.QsaDecodeSplitPlan.init(served_min_kv, served_kb, ratio);
        const active_blks: usize = 4;
        const empty_split: usize = (active_blks * plan.ratio + qsa.graphs.DECODE_CH - 1) / qsa.graphs.DECODE_CH;
        try std.testing.expect(empty_split < plan.n_splits);
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan.kv_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan.kv_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(plan.kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(plan.n_splits), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_1001);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_1002);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_1003);
        for (0..(hkv * plan.kv_len)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..3) |qi| q.hostSlice(u16).?[(qi + 1) * d + 3] = q_bad_vals[qi];

        // Partly empty: active_blks*ratio keys in split 0, splits >= empty_split empty
        for (0..plan.kb) |bi| blocks.hostSlice(i32).?[bi] = if (bi < active_blks) @intCast(bi) else std.math.maxInt(i32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (got[0..d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| try expectRowNaN(got, h * d, d, "P1 QsaDecodeParts M=1 +Inf/-Inf/NaN Q");
            // First empty split stays canonical (-Inf, 0.0) even on poisoned heads
            const ps = pml.hostSlice(f32).?;
            for (1..4) |h| {
                const idx = (h * plan.n_splits + empty_split) * 2;
                try std.testing.expectEqual(-std.math.inf(f32), ps[idx]);
                try std.testing.expectEqual(@as(f32, 0.0), ps[idx + 1]);
            }
        }

        // All-masked split (j_lo < j_hi with every block=-1 out-of-range) + poisoned Q -> (-Inf, 0.0) matching v1 & 0.0 out
        @memset(blocks.hostSlice(i32).?, -1);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
            enc.end();
            _ = try cb.commitAndWait();
            const ps = pml.hostSlice(f32).?;
            for (0..4) |h| {
                const idx = (h * plan.n_splits + 0) * 2;
                try std.testing.expectEqual(-std.math.inf(f32), ps[idx]);
                try std.testing.expectEqual(@as(f32, 0.0), ps[idx + 1]);
                try expectRowZero(out.hostSlice(u16).?, h * d, d, "P1 QsaDecodeParts M=1 all-masked split -> 0");
            }
        }

        // All-empty head (blocks=INT_MAX -> L=0) -> 0.0
        @memset(blocks.hostSlice(i32).?, std.math.maxInt(i32));
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .plan = plan, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out, .plan = plan });
            enc.end();
            _ = try cb.commitAndWait();
            for (0..4) |h| try expectRowZero(out.hostSlice(u16).?, h * d, d, "P1 QsaDecodeParts M=1 all-empty -> 0");
        }

        // 1b) M=2,4,8 batched (encodeDecodePartsBatched + encodeDecodeMergeGate)
        for ([_]u32{ 2, 4, 8 }) |m_rows| {
            try arena.reset();
            const plan_b = try qsa.decode.QsaDecodeBatchedSplitPlan.init(served_min_kv, m_rows, served_kb, ratio);
            const kv_cap: u32 = try plan_b.maxKvLen();
            const qb = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(m_rows), @intCast(d) }, .bfloat16);
            const kb_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_cap), @intCast(d) }, .bfloat16);
            const vb_t = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(kv_cap), @intCast(d) }, .bfloat16);
            const blb = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(plan_b.kb) }, .int32);
            const pacc_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan_b.n_splits), @intCast(d) }, .float32);
            const pml_b = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan_b.n_splits), 2 }, .float32);
            const gate_b = try arena.allocTensor(&.{ @intCast(m_rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
            const out_b = try arena.allocTensor(&.{ @intCast(m_rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
            fillBf16Small(qb.hostSlice(u16).?, 0xA9_1100 + m_rows);
            fillBf16Small(kb_t.hostSlice(u16).?, 0xA9_1200 + m_rows);
            fillBf16Small(vb_t.hostSlice(u16).?, 0xA9_1300 + m_rows);
            @memset(gate_b.hostSlice(u16).?, BF16_POS_ONE);
            for (0..(hkv * kv_cap)) |r| kb_t.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..m_rows) |r| {
                for (0..3) |qi| qb.hostSlice(u16).?[((qi + 1) * m_rows + r) * d + 3] = q_bad_vals[qi];
                for (0..plan_b.kb) |bi| blb.hostSlice(i32).?[r * plan_b.kb + bi] = if (bi < active_blks) @intCast(bi) else std.math.maxInt(i32);
            }
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodePartsBatched(ctx.dev, &ctx.pipelines, &enc, .{ .q = qb, .k = kb_t, .v = vb_t, .blocks = blb, .pacc = pacc_b, .pml = pml_b, .plan = plan_b, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc_b, .pml = pml_b, .gate_in = gate_b, .out = out_b, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16 });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out_b.hostSlice(u16).?;
            for (0..m_rows) |r| {
                for (got[(r * hq + 0) * d .. (r * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |h| try expectRowNaN(got, (r * hq + h) * d, d, "P1 QsaDecodePartsBatched +Inf/-Inf/NaN Q");
            }
        }

        // 1c) M=4 tree mask (encodeDecodePartsTree): row 0 all-masked (ancb[0]=0, blocks=-1) -> 0, rows 1..3 active -> NaN
        {
            try arena.reset();
            const m_rows: u32 = 4;
            const plan_t = try qsa.decode.QsaDecodeTreeSplitPlan.init(served_min_kv, m_rows, m_rows, served_min_kv / ratio, true, served_kb, ratio);
            const qt = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(m_rows), @intCast(d) }, .bfloat16);
            const kt = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan_t.p0), @intCast(d) }, .bfloat16);
            const vt = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan_t.p0), @intCast(d) }, .bfloat16);
            const nkt = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan_t.nk_len), @intCast(d) }, .bfloat16);
            const nvt = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(plan_t.nk_len), @intCast(d) }, .bfloat16);
            const blt = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(plan_t.kb) }, .int32);
            const ancb = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
            const pacc_t = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan_t.n_splits), @intCast(d) }, .float32);
            const pml_t = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(hq), @intCast(plan_t.n_splits), 2 }, .float32);
            const gate_t = try arena.allocTensor(&.{ @intCast(m_rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
            const out_t = try arena.allocTensor(&.{ @intCast(m_rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
            fillBf16Small(qt.hostSlice(u16).?, 0xA9_1401);
            fillBf16Small(kt.hostSlice(u16).?, 0xA9_1402);
            fillBf16Small(vt.hostSlice(u16).?, 0xA9_1403);
            fillBf16Small(nkt.hostSlice(u16).?, 0xA9_1404);
            fillBf16Small(nvt.hostSlice(u16).?, 0xA9_1405);
            @memset(gate_t.hostSlice(u16).?, BF16_POS_ONE);
            for (0..(hkv * plan_t.p0)) |r| kt.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..(hkv * plan_t.nk_len)) |r| nkt.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..m_rows) |r| {
                for (0..3) |qi| qt.hostSlice(u16).?[((qi + 1) * m_rows + r) * d + 3] = q_bad_vals[qi];
                for (0..plan_t.kb) |bi| blt.hostSlice(i32).?[r * plan_t.kb + bi] = if (r == 0) -1 else if (bi < active_blks) @intCast(bi) else std.math.maxInt(i32);
            }
            @memcpy(ancb.hostSlice(u32).?, &[_]u32{ 0, 0b0011, 0b0101, 0b1101 });
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, .{ .q = qt, .k = kt, .v = vt, .nk = nkt, .nv = nvt, .blocks = blt, .ancb = ancb, .pacc = pacc_t, .pml = pml_t, .plan = plan_t, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.qsa_unified.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc_t, .pml = pml_t, .gate_in = gate_t, .out = out_t, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16 });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out_t.hostSlice(u16).?;
            for (0..4) |h| try expectRowZero(got, (0 * hq + h) * d, d, "P1 QsaDecodePartsTree row0 all-masked -> 0");
            for (1..m_rows) |r| {
                for (got[(r * hq + 0) * d .. (r * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |h| try expectRowNaN(got, (r * hq + h) * d, d, "P1 QsaDecodePartsTree active +Inf/-Inf/NaN Q");
            }
        }
    }

    // 2) SparseDecodePartsCore (encodeQsaGatherDecodePartial + encodeQsaGatherDecodeMerge)
    {
        try arena.reset();
        const k_len: u32 = 16;
        const kb: u32 = 4;
        const ns: u32 = qsa.bf16.QSA_DECODE_MERGE_NS;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), 1, @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_2001);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_2002);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_2003);
        for (0..(hkv * k_len)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..3) |qi| q.hostSlice(u16).?[(qi + 1) * d + 3] = q_bad_vals[qi];

        for (0..kb) |bi| blocks.hostSlice(i32).?[bi] = @intCast(bi);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml }, .{ .ratio = 4, .k_len = k_len, .n_splits = ns, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            for (out.hostSlice(u16).?[0..d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| try expectRowNaN(out.hostSlice(u16).?, h * d, d, "P2 SparseDecodeParts +Inf/-Inf/NaN Q");
        }
        // All-masked split (blocks=-1) & all-empty (blocks=INT_MAX) -> (-Inf, 0.0) & 0.0
        for ([_]i32{ -1, std.math.maxInt(i32) }) |fill_blk| {
            @memset(blocks.hostSlice(i32).?, fill_blk);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherDecodePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml }, .{ .ratio = 4, .k_len = k_len, .n_splits = ns, .scale = 1.0 / 16.0 });
            enc.memoryBarrierBuffers();
            _ = try qsa.bf16.encodeQsaGatherDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            for (0..4) |h| try expectRowZero(out.hostSlice(u16).?, h * d, d, "P2 SparseDecodeParts all-masked/empty -> 0");
        }
    }

    // 3) QsaTreeDecodePartsCore (encodeTreeDecodeParts + SMALL_S_MERGE, M=4 tree mode)
    {
        try arena.reset();
        const ql: u32 = 4;
        const p0: u32 = 16;
        const kb: u32 = 4;
        const ns: u32 = 65;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
        const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_3001);
        fillBf16Small(hk.hostSlice(u16).?, 0xA9_3002);
        fillBf16Small(hv.hostSlice(u16).?, 0xA9_3003);
        fillBf16Small(nk.hostSlice(u16).?, 0xA9_3004);
        fillBf16Small(nv.hostSlice(u16).?, 0xA9_3005);
        for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..ql) |s| {
            for (0..3) |qi| q.hostSlice(u16).?[((qi + 1) * ql + s) * d + 3] = q_bad_vals[qi];
            for (0..kb) |bi| blocks.hostSlice(i32).?[s * kb + bi] = if (s == 0) -1 else @intCast(bi);
        }
        @memcpy(anc.hostSlice(u32).?, &[_]u32{ 0, 0b0011, 0b0101, 0b1101 });
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeTreeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q,
            .hk = hk,
            .hv = hv,
            .nk = nk,
            .nv = nv,
            .blocks = blocks,
            .anc_mask = anc,
            .pacc = pacc,
            .pml = pml,
            .p0 = p0,
            .ratio = 4,
            .scale = 1.0 / 16.0,
            .nb_blk_limit = 4,
            .ns = ns,
            .ch = 32,
            .tree_mode = true,
        });
        enc.memoryBarrierBuffers();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_sm_merge, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..4) |h| try expectRowZero(got, (h * ql + 0) * d, d, "P3 QsaTreeDecodeParts s=0 all-masked -> 0");
        for (1..ql) |s| {
            for (got[(0 * ql + s) * d .. (0 * ql + s + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| try expectRowNaN(got, (h * ql + s) * d, d, "P3 QsaTreeDecodeParts active +Inf/-Inf/NaN Q");
        }
    }

    // 4) QsaTreeDecSoloMultiqCore (M=2,4,8 tree mode: s=0 all-masked -> 0, s>=1 active -> NaN)
    {
        const ts = qsa.verify_tree_sdpa;
        for ([_]u32{ 2, 4, 8 }) |ql| {
            try arena.reset();
            const p0: u32 = 16;
            const kb: u32 = 4;
            const ns = try ts.planTreeDecSoloSplits(p0, ql, ql, kb, 4, 0);
            const pso_solo = try ctx.pipelines.getOrCompileBundle(ctx.dev, try ts.treeSoloBundleForQLen(ql));
            const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            const hk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const hv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(p0), @intCast(d) }, .bfloat16);
            const nk = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const nv = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
            const blk = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
            const anc = try arena.allocTensor(&.{@intCast(ql)}, .uint32);
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
            fillBf16Small(q.hostSlice(u16).?, 0xA9_4000 + ql);
            fillBf16Small(hk.hostSlice(u16).?, 0xA9_4100 + ql);
            fillBf16Small(hv.hostSlice(u16).?, 0xA9_4200 + ql);
            fillBf16Small(nk.hostSlice(u16).?, 0xA9_4300 + ql);
            fillBf16Small(nv.hostSlice(u16).?, 0xA9_4400 + ql);
            for (0..(hkv * p0)) |r| hk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..(hkv * ql)) |r| nk.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..ql) |w| {
                for (0..3) |qi| q.hostSlice(u16).?[((qi + 1) * ql + w) * d + 3] = q_bad_vals[qi];
                for (0..kb) |bi| blk.hostSlice(i32).?[w * kb + bi] = if (w == 0) std.math.maxInt(i32) else @intCast(bi);
                anc.hostSlice(u32).?[w] = if (w == 0) 0 else ((@as(u32, 1) << @intCast(w + 1)) - 1);
            }
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try ts.encodeTreeDecSoloMultiqWithPso(&enc, pso_solo, .{
                .qb = q,
                .nkb = nk,
                .nvb = nv,
                .blkb = blk,
                .ancb = anc,
                .hk0 = hk,
                .hv0 = hv,
                .pacc = pacc,
                .pml = pml,
                .ratio = 4,
                .scale = 1.0 / 16.0,
                .m_chunk = ql,
                .q_len = ql,
                .p0 = p0,
                .nk_len = ql,
                .tree_mode = true,
                .kb = kb,
            });
            enc.memoryBarrierBuffers();
            _ = try ts.encodeSmallSMergeWithPso(&enc, pso_sm_merge, .{ .pacc = pacc, .pml = pml, .out = out });
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..4) |h| try expectRowZero(got, (h * ql + 0) * d, d, "P4 QsaTreeDecSoloMultiq w=0 all-masked -> 0");
            for (1..ql) |w| {
                for (got[(0 * ql + w) * d .. (0 * ql + w + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |h| try expectRowNaN(got, (h * ql + w) * d, d, "P4 QsaTreeDecSoloMultiq active +Inf/-Inf/NaN Q");
            }
        }
    }

    // 5) QsaSmallSPartsCore (encodeSmallSParts + SMALL_S_MERGE, M=4)
    {
        try arena.reset();
        const ql: u32 = 4;
        const k_len: u32 = 15;
        const kb: u32 = 4;
        const ns: u32 = 16;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(k_len), @intCast(d) }, .bfloat16);
        const blocks = try arena.allocTensor(&.{ 1, @intCast(ql), @intCast(kb) }, .int32);
        const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_5001);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_5002);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_5003);
        for (0..(hkv * k_len)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..ql) |s| {
            for (0..3) |qi| q.hostSlice(u16).?[((qi + 1) * ql + s) * d + 3] = q_bad_vals[qi];
            for (0..kb) |bi| blocks.hostSlice(i32).?[s * kb + bi] = if (s == 0) -1 else if (bi < 3) @intCast(bi) else std.math.maxInt(i32);
        }
        // offset=11 (= k_len - ql) -> s=0 has tok_end=12 (ntail=0, blocks=-1 all masked -> 0.0); s=1..3 active -> NaN
        const offset_s: i32 = @intCast(k_len - ql);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.legacy_qsa.encodeSmallSParts(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blocks = blocks, .pacc = pacc, .pml = pml, .offset = offset_s, .ratio = qsa.graphs.RATIO_SERVED, .scale = 1.0 / 16.0 });
        enc.memoryBarrierBuffers();
        _ = try qsa.verify_tree_sdpa.encodeSmallSMergeWithPso(&enc, pso_sm_merge, .{ .pacc = pacc, .pml = pml, .out = out });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..4) |h| try expectRowZero(got, (h * ql + 0) * d, d, "P5 QsaSmallSParts s=0 all-masked -> 0");
        for (1..ql) |s| {
            for (got[(0 * ql + s) * d .. (0 * ql + s + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| try expectRowNaN(got, (h * ql + s) * d, d, "P5 QsaSmallSParts active +Inf/-Inf/NaN Q");
        }
    }

    // 6 & 7) AttnLanePartialBf16Core + AttnLaneTailBf16Core + AttnLaneMergeBf16Core (W=1,2,4,8; tail-only & partial+tail)
    for ([_]u32{ 16, 1040 }) |total_keys| {
        for ([_]u32{ 1, 2, 4, 8 }) |w| {
            try arena.reset();
            const plan = try attn.lane_attn.LanePlan.init(hq, hkv, w, total_keys, w - 1);
            const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(w), @intCast(d) }, .bfloat16);
            const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(total_keys), @intCast(d) }, .bfloat16);
            const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(total_keys), @intCast(d) }, .bfloat16);
            const paths = try arena.allocTensor(&.{ @intCast(w), @intCast(plan.maxd) }, .int32);
            const depths = try arena.allocTensor(&.{@intCast(w)}, .int32);
            const pa_rows: usize = @as(usize, hkv) * @as(usize, @max(plan.ca, 1)) * @as(usize, plan.rp);
            const pb_rows: usize = @as(usize, hkv) * @as(usize, plan.ncb) * @as(usize, w) * 16;
            const poa = try arena.allocTensor(&.{@intCast(pa_rows * d)}, .float32);
            const pma = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
            const pla = try arena.allocTensor(&.{@intCast(pa_rows)}, .float32);
            const pob = try arena.allocTensor(&.{@intCast(pb_rows * d)}, .float32);
            const pmb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
            const plb = try arena.allocTensor(&.{@intCast(pb_rows)}, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(w), @intCast(d) }, .bfloat16);
            fillBf16Small(q.hostSlice(u16).?, 0xA9_6000 + total_keys + w);
            fillBf16Small(k.hostSlice(u16).?, 0xA9_6100 + total_keys + w);
            fillBf16Small(v.hostSlice(u16).?, 0xA9_6200 + total_keys + w);
            for (0..(hkv * total_keys)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
            for (0..w) |r| {
                for (0..3) |qi| q.hostSlice(u16).?[((qi + 1) * w + r) * d + 3] = q_bad_vals[qi];
                depths.hostSlice(i32).?[r] = @intCast(r);
                for (0..plan.maxd) |dd| paths.hostSlice(i32).?[r * plan.maxd + dd] = if (dd <= r) @intCast(dd) else -1;
            }
            const k_sh: i64 = @intCast(@as(usize, total_keys) * d);
            const k_ss: i64 = @intCast(d);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            if (plan.ca > 0) {
                _ = try attn.lane_attn.encodeLanePartial(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .po = poa, .pm = pma, .pl = pla }, .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = k_ss, .v_sh = k_sh, .v_ss = k_ss });
                enc.memoryBarrierBuffers();
            }
            _ = try attn.lane_attn.encodeLaneTail(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .paths = paths, .depths = depths, .poa = poa, .pma = pma, .pla = pla, .po = pob, .pm = pmb, .pl = plb }, .{ .plan = plan, .scale = 1.0 / 16.0, .k_sh = k_sh, .k_ss = k_ss, .v_sh = k_sh, .v_ss = k_ss });
            enc.memoryBarrierBuffers();
            _ = try attn.lane_attn.encodeLaneMerge(ctx.dev, &ctx.pipelines, &enc, .{ .poa = poa, .pma = pma, .pla = pla, .pob = pob, .pmb = pmb, .plb = plb, .out = out }, plan);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..w) |r| {
                for (got[(0 * w + r) * d .. (0 * w + r + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |h| try expectRowNaN(got, (h * w + r) * d, d, "P6/7 AttnLanePartial/Tail +Inf/-Inf/NaN Q");
            }
            // Unused padded rows r in [gqa..16) in tail scratch stay (-Inf, 0.0)
            const pmb_s = pmb.hostSlice(f32).?;
            const plb_s = plb.hostSlice(f32).?;
            for (8..16) |rr| {
                try std.testing.expectEqual(-std.math.inf(f32), pmb_s[rr]);
                try std.testing.expectEqual(@as(f32, 0.0), plb_s[rr]);
            }
        }
    }

    // 8) AttnDenseSdpaUnifiedChainsCore (M=1,2,4,8: partly-empty chains, tree-masked all-empty row -> 0, active +Inf/-Inf/NaN Q -> NaN)
    const p1_chains: u32 = qsa.qsa_unified.DENSE_SDPA_P1_BLOCKS;
    for ([_]u32{ 1, 2, 4, 8 }) |rows| {
        try arena.reset();
        const n_keys: u32 = 8; // partly empty (< p1_chains)
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(rows), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(n_keys), @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(n_keys), @intCast(d) }, .bfloat16);
        const gate_in = try arena.allocTensor(&.{ @intCast(rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
        const maxs = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains)}, .float32);
        const sums = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains)}, .float32);
        const p1_outs = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains * d)}, .float32);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_8000 + rows);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_8100 + rows);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_8200 + rows);
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        for (0..(hkv * n_keys)) |r| k.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..rows) |r| for (0..3) |qi| {
            q.hostSlice(u16).?[((qi + 1) * rows + r) * d + 3] = q_bad_vals[qi];
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .gate_in = gate_in,
            .out = out,
            .n_keys = n_keys,
            .kv_pos = n_keys - rows,
            .scale = 1.0 / 16.0,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs },
        });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        for (0..rows) |r| {
            for (got[(r * hq + 0) * d .. (r * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| try expectRowNaN(got, (r * hq + h) * d, d, "P8 AttnDenseSdpaUnified +Inf/-Inf/NaN Q");
        }
    }
    // Tree-masked partly-empty chains (kv_pos=0, popcount(tm[r]) in {1,2,2,3} < 32 chains):
    // active chains poison Q=+Inf/-Inf/NaN -> NaN out, while empty chains stay exact sum=0.0f.
    {
        try arena.reset();
        const rows: u32 = 4;
        const q = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(rows), @intCast(d) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv), 4, @intCast(d) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv), 4, @intCast(d) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(rows), @intCast(d) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ 1, @intCast(hkv), @intCast(rows), @intCast(d) }, .bfloat16);
        const tm = try arena.allocTensor(&.{@intCast(rows)}, .uint32);
        const gate_in = try arena.allocTensor(&.{ @intCast(rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(rows), qsa.qsa_unified.OUT_DIM }, .bfloat16);
        const maxs = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains)}, .float32);
        const sums = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains)}, .float32);
        const p1_outs = try arena.allocTensor(&.{@intCast(rows * hq * p1_chains * d)}, .float32);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_8301);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_8302);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_8303);
        fillBf16Small(kc.hostSlice(u16).?, 0xA9_8304);
        fillBf16Small(vc.hostSlice(u16).?, 0xA9_8305);
        @memset(gate_in.hostSlice(u16).?, BF16_POS_ONE);
        for (0..(hkv * rows)) |r| kc.hostSlice(u16).?[r * d + 3] = BF16_POS_QUARTER;
        for (0..rows) |r| for (0..3) |qi| {
            q.hostSlice(u16).?[((qi + 1) * rows + r) * d + 3] = q_bad_vals[qi];
        };
        const masks = [_]u32{ 0b0001, 0b0011, 0b0101, 0b1101 };
        @memcpy(tm.hostSlice(u32).?, &masks);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try qsa.qsa_unified.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q,
            .kv_k_cache = k,
            .kv_v_cache = v,
            .k_cand = kc,
            .v_cand = vc,
            .tree_mask = tm,
            .gate_in = gate_in,
            .out = out,
            .n_keys = rows,
            .kv_pos = 0,
            .scale = 1.0 / 16.0,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs },
        });
        enc.end();
        _ = try cb.commitAndWait();
        const got = out.hostSlice(u16).?;
        const sums_s = sums.hostSlice(f32).?;
        for (0..rows) |r| {
            for (got[(r * hq + 0) * d .. (r * hq + 1) * d]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |h| {
                try expectRowNaN(got, (r * hq + h) * d, d, "P8 AttnDenseSdpaUnified tree active +Inf/-Inf/NaN Q");
                // Chains >= popcount(masks[r]) saw 0 keys and must remain exact 0.0f (not poisoned)
                const n_act: usize = @popCount(masks[r]);
                for (n_act..p1_chains) |ch| {
                    try std.testing.expectEqual(@as(f32, 0.0), sums_s[(r * hq + h) * p1_chains + ch]);
                }
            }
        }
    }

    // 9) AttnDenseNaxCore: single-pass + two-pass (+Inf/-Inf/NaN Q -> NaN; causal-masked pass -> (-Inf, 0) & 0.0)
    {
        try arena.reset();
        const h_nax: u32 = 4;
        const hkv_nax: u32 = 2;
        const ql_nax: u32 = 64;
        const kl_nax: u32 = 64;
        const dk_nax: u32 = 128;
        const q = try arena.allocTensor(&.{ 1, @intCast(h_nax), @intCast(ql_nax), @intCast(dk_nax) }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, @intCast(hkv_nax), @intCast(kl_nax), @intCast(dk_nax) }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, @intCast(hkv_nax), @intCast(kl_nax), @intCast(dk_nax) }, .bfloat16);
        const sinks = try arena.allocTensor(&.{@intCast(h_nax)}, .bfloat16);
        const state_a = try arena.allocTensor(&.{@intCast(h_nax * ql_nax * (dk_nax + 2))}, .float32);
        const state_b = try arena.allocTensor(&.{@intCast(h_nax * ql_nax * (dk_nax + 2))}, .float32);
        const out = try arena.allocTensor(&.{ 1, @intCast(h_nax), @intCast(ql_nax), @intCast(dk_nax) }, .bfloat16);
        fillBf16Small(q.hostSlice(u16).?, 0xA9_9001);
        fillBf16Small(k.hostSlice(u16).?, 0xA9_9002);
        fillBf16Small(v.hostSlice(u16).?, 0xA9_9003);
        @memset(sinks.hostSlice(u16).?, 0);
        @memset(state_a.hostSlice(f32).?, 0.0);
        @memset(state_b.hostSlice(f32).?, 0.0);
        for (0..(hkv_nax * kl_nax)) |r| k.hostSlice(u16).?[r * dk_nax + 3] = BF16_POS_QUARTER;
        for (0..ql_nax) |rr| for (0..3) |qi| {
            q.hostSlice(u16).?[((qi + 1) * ql_nax + rr) * dk_nax + 3] = q_bad_vals[qi];
        };

        const base_meta: attn.nax_attention.DenseNaxMeta = .{
            .B = 1,
            .H = h_nax,
            .HKV = hkv_nax,
            .DK = dk_nax,
            .qL = ql_nax,
            .kL = kl_nax,
            .wn = 1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk_nax))),
            .window = 0,
            .do_causal = true,
            .has_sinks = false,
            .first_pass = true,
            .last_pass = true,
            .kb_begin = 0,
            .kb_end = 2,
            .q_strides = .{ @intCast(h_nax * ql_nax * dk_nax), @intCast(ql_nax * dk_nax), @intCast(dk_nax) },
            .k_strides = .{ @intCast(hkv_nax * kl_nax * dk_nax), @intCast(kl_nax * dk_nax), @intCast(dk_nax) },
            .v_strides = .{ @intCast(hkv_nax * kl_nax * dk_nax), @intCast(kl_nax * dk_nax), @intCast(dk_nax) },
            .o_strides = .{ @intCast(h_nax * ql_nax * dk_nax), @intCast(ql_nax * dk_nax), @intCast(dk_nax) },
        };

        // 9a) Single-pass: h=0 finite, h=1..3 (+Inf/-Inf/NaN Q) -> NaN
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_a, .out = out, .state_out = state_b }, base_meta);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (got[0 .. ql_nax * dk_nax]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |hh| for (0..ql_nax) |rr| try expectRowNaN(got, (hh * ql_nax + rr) * dk_nax, dk_nax, "P9 AttnDenseNax 1-pass +Inf/-Inf/NaN Q");
        }

        // 9b) Causal-masked pass (kb_begin=1, kb_end=2, keys [32..64)): rows 0..31 have 0 visible keys -> 0.0 even with +Inf/-Inf/NaN Q; rows 32..63 active -> NaN
        {
            var masked_meta = base_meta;
            masked_meta.kb_begin = 1;
            masked_meta.kb_end = 2;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_a, .out = out, .state_out = state_b }, masked_meta);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (0..4) |hh| for (0..32) |rr| try expectRowZero(got, (hh * ql_nax + rr) * dk_nax, dk_nax, "P9 AttnDenseNax causal-masked rows -> 0");
            for (1..4) |hh| for (32..ql_nax) |rr| try expectRowNaN(got, (hh * ql_nax + rr) * dk_nax, dk_nax, "P9 AttnDenseNax visible rows +Inf/-Inf/NaN Q");
        }

        // 9c) Two-pass (kb=0..1 -> state_b -> kb=1..2 -> out): h=0 finite, h=1..3 NaN across all 64 rows
        {
            var m1 = base_meta;
            m1.first_pass = true;
            m1.last_pass = false;
            m1.kb_begin = 0;
            m1.kb_end = 1;
            var m2 = base_meta;
            m2.first_pass = false;
            m2.last_pass = true;
            m2.kb_begin = 1;
            m2.kb_end = 2;
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_a, .out = out, .state_out = state_b }, m1);
            enc.memoryBarrierBuffers();
            _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .sinks = sinks, .state_in = state_b, .out = out, .state_out = state_a }, m2);
            enc.end();
            _ = try cb.commitAndWait();
            const got = out.hostSlice(u16).?;
            for (got[0 .. ql_nax * dk_nax]) |b| try std.testing.expect(!isBf16NonFinite(b));
            for (1..4) |hh| for (0..ql_nax) |rr| try expectRowNaN(got, (hh * ql_nax + rr) * dk_nax, dk_nax, "P9 AttnDenseNax 2-pass +Inf/-Inf/NaN Q");
        }

        // 9d) Window > 0 (single-pass & two-pass): rows whose sliding window lies completely outside the pass
        //     must produce exact 0.0 even with +Inf/-Inf/NaN Q (and canonical (-Inf, 0.0) in pass-1 state_out).
        {
            try arena.reset();
            const ql_w: u32 = 96;
            const kl_w: u32 = 96;
            const wn_w: u32 = 1;
            const bq_w: u32 = 16 * (4 / wn_w);
            const nq_w: u32 = (ql_w + bq_w - 1) / bq_w;
            const state_q_w: u32 = nq_w * bq_w;
            const qw = try arena.allocTensor(&.{ 1, @intCast(h_nax), @intCast(ql_w), @intCast(dk_nax) }, .bfloat16);
            const kw = try arena.allocTensor(&.{ 1, @intCast(hkv_nax), @intCast(kl_w), @intCast(dk_nax) }, .bfloat16);
            const vw = try arena.allocTensor(&.{ 1, @intCast(hkv_nax), @intCast(kl_w), @intCast(dk_nax) }, .bfloat16);
            const sw = try arena.allocTensor(&.{@intCast(h_nax)}, .bfloat16);
            const sa = try arena.allocTensor(&.{@intCast(h_nax * state_q_w * (dk_nax + 2))}, .float32);
            const sb = try arena.allocTensor(&.{@intCast(h_nax * state_q_w * (dk_nax + 2))}, .float32);
            const ow = try arena.allocTensor(&.{ 1, @intCast(h_nax), @intCast(ql_w), @intCast(dk_nax) }, .bfloat16);
            fillBf16Small(qw.hostSlice(u16).?, 0xA9_9101);
            fillBf16Small(kw.hostSlice(u16).?, 0xA9_9102);
            fillBf16Small(vw.hostSlice(u16).?, 0xA9_9103);
            @memset(sw.hostSlice(u16).?, 0);
            @memset(sa.hostSlice(f32).?, 0.0);
            @memset(sb.hostSlice(f32).?, 0.0);
            for (0..(hkv_nax * kl_w)) |r| kw.hostSlice(u16).?[r * dk_nax + 3] = BF16_POS_QUARTER;
            for (0..ql_w) |rr| for (0..3) |qi| {
                qw.hostSlice(u16).?[((qi + 1) * ql_w + rr) * dk_nax + 3] = q_bad_vals[qi];
            };

            const win_meta: attn.nax_attention.DenseNaxMeta = .{
                .B = 1,
                .H = h_nax,
                .HKV = hkv_nax,
                .DK = dk_nax,
                .qL = ql_w,
                .kL = kl_w,
                .wn = wn_w,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk_nax))),
                .window = 8,
                .do_causal = true,
                .has_sinks = false,
                .first_pass = true,
                .last_pass = true,
                .kb_begin = 0,
                .kb_end = 1,
                .q_strides = .{ @intCast(h_nax * ql_w * dk_nax), @intCast(ql_w * dk_nax), @intCast(dk_nax) },
                .k_strides = .{ @intCast(hkv_nax * kl_w * dk_nax), @intCast(kl_w * dk_nax), @intCast(dk_nax) },
                .v_strides = .{ @intCast(hkv_nax * kl_w * dk_nax), @intCast(kl_w * dk_nax), @intCast(dk_nax) },
                .o_strides = .{ @intCast(h_nax * ql_w * dk_nax), @intCast(ql_w * dk_nax), @intCast(dk_nax) },
            };
            const pass1_outside: usize = win_meta.kb_end * attn.nax_attention.BK + win_meta.window - 1;

            // Single-pass over keys [0..32) with window=8: rows < pass1_outside hit [0..32) -> NaN;
            // rows >= pass1_outside have window completely outside [0..32) -> exact 0.0.
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = qw, .k = kw, .v = vw, .sinks = sw, .state_in = sa, .out = ow, .state_out = sb }, win_meta);
                enc.end();
                _ = try cb.commitAndWait();
                const got = ow.hostSlice(u16).?;
                for (0..pass1_outside) |rr| for (got[rr * dk_nax .. (rr + 1) * dk_nax]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |hh| for (0..pass1_outside) |rr| try expectRowNaN(got, (hh * ql_w + rr) * dk_nax, dk_nax, "P9 AttnDenseNax window 1-pass active -> NaN");
                for (0..4) |hh| for (pass1_outside..ql_w) |rr| try expectRowZero(got, (hh * ql_w + rr) * dk_nax, dk_nax, "P9 AttnDenseNax window 1-pass outside -> 0");
            }

            // Two-pass over keys [0..32) then [32..64) with window=8: rows < pass2_outside hit [0..64) -> NaN;
            // rows >= pass2_outside lie outside BOTH passes -> exact 0.0.
            {
                var wm1 = win_meta;
                wm1.first_pass = true;
                wm1.last_pass = false;
                wm1.kb_begin = 0;
                wm1.kb_end = 1;
                var wm2 = win_meta;
                wm2.first_pass = false;
                wm2.last_pass = true;
                wm2.kb_begin = 1;
                wm2.kb_end = 2;
                const pass2_outside: usize = wm2.kb_end * attn.nax_attention.BK + wm2.window - 1;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = qw, .k = kw, .v = vw, .sinks = sw, .state_in = sa, .out = ow, .state_out = sb }, wm1);
                enc.memoryBarrierBuffers();
                _ = try attn.nax_attention.encodeDenseNax(ctx.dev, &ctx.pipelines, &enc, .{ .q = qw, .k = kw, .v = vw, .sinks = sw, .state_in = sb, .out = ow, .state_out = sa }, wm2);
                enc.end();
                _ = try cb.commitAndWait();
                const got = ow.hostSlice(u16).?;
                const sb_s = sb.hostSlice(f32).?;
                const sw_stride: usize = dk_nax + 2;
                for (0..4) |hh| for (pass1_outside..ql_w) |rr| {
                    const r_idx = (hh * state_q_w + rr) * sw_stride;
                    try std.testing.expectEqual(-std.math.inf(f32), sb_s[r_idx + dk_nax]);
                    try std.testing.expectEqual(@as(f32, 0.0), sb_s[r_idx + dk_nax + 1]);
                };
                for (0..pass2_outside) |rr| for (got[rr * dk_nax .. (rr + 1) * dk_nax]) |b| try std.testing.expect(!isBf16NonFinite(b));
                for (1..4) |hh| for (0..pass2_outside) |rr| try expectRowNaN(got, (hh * ql_w + rr) * dk_nax, dk_nax, "P9 AttnDenseNax window 2-pass active -> NaN");
                for (0..4) |hh| for (pass2_outside..ql_w) |rr| try expectRowZero(got, (hh * ql_w + rr) * dk_nax, dk_nax, "P9 AttnDenseNax window 2-pass outside -> 0");
            }
        }
    }
}
