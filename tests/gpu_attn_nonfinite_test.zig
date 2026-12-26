// SPDX-License-Identifier: Apache-2.0
//! GPU Non-Finite Propagation & Finite Bit-Parity Test for Family 4 (Attention Split-Merge & Softmax):
//!   1. `qsa_decode_core.qkh.hpp` (`QsaDecodePartsCore` + `QsaDecodeMergeCore`)
//!   2. `qsa_small_s_merge_core.qkh.hpp` (`QsaSmallSMergeCore`, both `NS<=128` and `NS>128`)
//!   3. `qsa_bf16_decode_select_core.qkh.hpp` (`SparseDecodePartsCore` + `SparseDecodeMergeCore`)
//!   4. `qsa_bf16_core.qkh.hpp` (`SparseGatherSdpaPrefillCore`)
//!   5. `dflash2_attn_core.qkh.hpp` (`Dflash2AttnPartCore` single-pass & split-K)
//!   6. `dflash2_map_hooks.qkh.hpp` (`Dflash2AttnMergeLoader`)

const std = @import("std");
const qs = @import("quicksilver");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");

const BF16_QNAN: u16 = 0x7FC0;
const BF16_POS_INF: u16 = 0x7F80;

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

fn fillPaccPml(pacc: []f32, pml: []f32, n_rows: usize, ns: usize, d: usize, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (0..n_rows) |row| {
        for (0..ns) |s| {
            const idx = row * ns + s;
            // Make every 4th split empty (`l = 0, m = -inf`) to prove empty splits never false-positive.
            if ((s & 3) == 3) {
                pml[idx * 2 + 0] = -std.math.inf(f32);
                pml[idx * 2 + 1] = 0.0;
                @memset(pacc[idx * d .. (idx + 1) * d], 0.0);
            } else {
                pml[idx * 2 + 0] = -2.0 + r.float(f32) * 4.0;
                pml[idx * 2 + 1] = 0.5 + r.float(f32) * 2.0;
                for (0..d) |c| {
                    pacc[idx * d + c] = (r.float(f32) - 0.5) * 2.0;
                }
            }
        }
    }
}

fn expectRowNonFinite(out: []const u16, row_off: usize, d: usize, label: []const u8) !void {
    for (out[row_off .. row_off + d], 0..) |bits, c| {
        if (!isBf16NonFinite(bits)) {
            std.debug.print("[FAIL {s}] c={d} got bf16=0x{x:0>4} (expected non-finite)\n", .{ label, c, bits });
            return error.TestUnexpectedResult;
        }
    }
}

test "gpu-attn-nonfinite: Family 4 attention split-merge and softmax propagate NaN and Inf" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const bad_pml_cases = [_]struct { label: []const u8, slot: usize, val: f32 }{
        .{ .label = "l=NaN", .slot = 1, .val = std.math.nan(f32) },
        .{ .label = "m=NaN", .slot = 0, .val = std.math.nan(f32) },
        .{ .label = "m=+Inf", .slot = 0, .val = std.math.inf(f32) },
        .{ .label = "l=+Inf", .slot = 1, .val = std.math.inf(f32) },
    };

    // ── 1. QsaDecodeMergeCore (`qsa_decode_core.qkh.hpp`, NS=64) ──────────────
    {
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
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .out = out,
                .plan = plan,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);
        for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

        for (bad_pml_cases) |tc| {
            @memcpy(pml.hostSlice(f32).?, pml_clean);
            pml.hostSlice(f32).?[(3 * ns + 16) * 2 + tc.slot] = tc.val; // split 16 is active (`16 & 3 == 0`)
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.decode.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .out = out,
                .plan = plan,
            });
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

    // ── 1b. QsaDecodePartsCore -> QsaDecodeMergeCore end-to-end (`K=NaN`) ─────
    {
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
        for (blocks.hostSlice(i32).?, 0..) |*bi, idx| bi.* = @intCast(idx);

        const runE2E = struct {
            fn go(
                c: *qs.Context,
                q_t: qs.Tensor,
                k_t: qs.Tensor,
                v_t: qs.Tensor,
                bl_t: qs.Tensor,
                pa_t: qs.Tensor,
                pm_t: qs.Tensor,
                o_t: qs.Tensor,
                pl: qsa.decode.QsaDecodeSplitPlan,
            ) !void {
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try qsa.decode.encodeDecodeParts(c.dev, &c.pipelines, &enc, .{
                    .q = q_t,
                    .k = k_t,
                    .v = v_t,
                    .blocks = bl_t,
                    .pacc = pa_t,
                    .pml = pm_t,
                    .scale = 1.0 / 16.0,
                    .plan = pl,
                });
                enc.memoryBarrierBuffers();
                _ = try qsa.decode.encodeDecodeMerge(c.dev, &c.pipelines, &enc, .{
                    .pacc = pa_t,
                    .pml = pm_t,
                    .out = o_t,
                    .plan = pl,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.go;

        try runE2E(&ctx, q, k, v, blocks, pacc, pml, out, plan);
        const base = try allocator.dupe(u16, out.hostSlice(u16).?);
        defer allocator.free(base);
        for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

        // Poison 1 key element in kvh=1 -> heads 8..15 must be non-finite, heads 0..7 bit-identical.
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

    // ── 2. QsaSmallSMergeCore (`qsa_small_s_merge_core.qkh.hpp`, NS=8 & NS=136) ─
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, qsa.verify_tree_sdpa.SMALL_S_MERGE_BUNDLE);
        for ([_]usize{ 8, 136 }) |ns| {
            const hq: usize = 16;
            const ql: usize = 2;
            const d: usize = 256;
            const pacc = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), @intCast(d) }, .float32);
            const pml = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(ns), 2 }, .float32);
            const out = try arena.allocTensor(&.{ 1, @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);

            fillPaccPml(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, hq * ql, ns, d, 0xF4_2000 + ns);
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
            for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

            for (bad_pml_cases) |tc| {
                @memcpy(pml.hostSlice(f32).?, pml_clean);
                const target_row: usize = 5 * ql + 1;
                const target_sp: usize = if (ns > 128) 132 else 4; // active split (`& 3 == 0`)
                pml.hostSlice(f32).?[(target_row * ns + target_sp) * 2 + tc.slot] = tc.val;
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

    // ── 3. SparseDecodeMergeCore (`qsa_bf16_decode_select_core.qkh.hpp`, NS=65) ─
    {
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
        for (base) |b| try std.testing.expect(!isBf16NonFinite(b));

        for (bad_pml_cases) |tc| {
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

    // ── 4. SparseGatherSdpaPrefillCore (`qsa_bf16_core.qkh.hpp`) ──────────────
    {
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
        for (0..s_len) |s| {
            blk_ids.hostSlice(i32).?[s * ktop + 0] = 0;
            blk_ids.hostSlice(i32).?[s * ktop + 1] = 1;
        }
        const opts: qsa.bf16.QsaGatherPrefillOptions = .{
            .blk_size = 4,
            .q_offset = 12,
            .local_tail = true,
            .scale = 1.0 / 11.3137,
        };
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

        // Poison future tail key pos=13: s=0 (q_pos=12) MUST stay bit-identical; s=1..3 MUST be non-finite!
        const saved_k = k.hostSlice(u16).?[13 * d + 3];
        k.hostSlice(u16).?[13 * d + 3] = BF16_QNAN;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try qsa.bf16.encodeQsaGatherPrefill(ctx.dev, &ctx.pipelines, &enc, .{ .q = q, .k = k, .v = v, .blk_ids = blk_ids, .out = out }, opts);
            enc.end();
            _ = try cb.commitAndWait();
        }
        k.hostSlice(u16).?[13 * d + 3] = saved_k;

        const got = out.hostSlice(u16).?;
        for (0..hq) |h| {
            try std.testing.expectEqualSlices(u16, base[(h * s_len + 0) * d .. (h * s_len + 1) * d], got[(h * s_len + 0) * d .. (h * s_len + 1) * d]);
            try expectRowNonFinite(got, (h * s_len + 1) * d, d, "SparseGatherSdpaPrefill K=NaN");
        }
    }

    // ── 5 & 6. Dflash2AttnPartCore (SP + split-K) + Dflash2AttnMergeLoader ────
    {
        const pso_merge = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_merge_bundle);
        const pso_sp = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_part_sp_bundle);
        const pso_part = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dispatch.attn_part_bundle);

        // 5a. Direct Dflash2AttnMergeLoader test (splits=4, rows=8).
        const splits: usize = 4;
        const rows: usize = 8;
        const d: usize = 128;
        const part = try arena.allocTensor(&.{ @intCast(splits), @intCast(rows), @intCast(d) }, .float32);
        const ml = try arena.allocTensor(&.{ @intCast(splits), @intCast(rows), 2 }, .float32);
        const out_m = try arena.allocTensor(&.{ @intCast(rows), @intCast(d) }, .bfloat16);
        {
            var rng = std.Random.DefaultPrng.init(0xF4_5001);
            const r = rng.random();
            for (0..splits) |sp| {
                for (0..rows) |row| {
                    const off = sp * rows + row;
                    ml.hostSlice(f32).?[off * 2 + 0] = -1.0 + r.float(f32) * 2.0;
                    ml.hostSlice(f32).?[off * 2 + 1] = 0.5 + r.float(f32) * 2.0;
                    for (0..d) |c| part.hostSlice(f32).?[off * d + c] = (r.float(f32) - 0.5) * 2.0;
                }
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
        for (base_m) |b| try std.testing.expect(!isBf16NonFinite(b));

        for (bad_pml_cases) |tc| {
            @memcpy(ml.hostSlice(f32).?, ml_clean);
            const off = 2 * rows + 3;
            ml.hostSlice(f32).?[off * 2 + tc.slot] = tc.val;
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

        // 5b. Dflash2AttnPartCore single-pass & split-K end-to-end (`K=NaN` visible & masked).
        const ql: usize = 4;
        const cap: usize = 64;
        const n_ctx: usize = 32;
        const hq: usize = 16;
        const hkv: usize = 2;
        const q = try arena.allocTensor(&.{ @intCast(hq), @intCast(ql), @intCast(d) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(hkv), @intCast(ql), @intCast(d) }, .bfloat16);
        const k_ctx = try arena.allocTensor(&.{ @intCast(hkv), @intCast(cap), @intCast(d) }, .bfloat16);
        const v_ctx = try arena.allocTensor(&.{ @intCast(hkv), @intCast(cap), @intCast(d) }, .bfloat16);
        const meta = try arena.allocTensor(&.{5}, .int32);
        const out_sp = try arena.allocTensor(&.{ @intCast(ql), @intCast(hq), @intCast(d) }, .bfloat16);
        const part2 = try arena.allocTensor(&.{ 2, @intCast(ql * hq), @intCast(d) }, .float32);
        const ml2 = try arena.allocTensor(&.{ 2, @intCast(ql * hq), 2 }, .float32);
        const out_sk = try arena.allocTensor(&.{ @intCast(ql * hq), @intCast(d) }, .bfloat16);

        fillBf16Small(q.hostSlice(u16).?, 0xF4_5101);
        fillBf16Small(kb.hostSlice(u16).?, 0xF4_5102);
        fillBf16Small(vb.hostSlice(u16).?, 0xF4_5103);
        fillBf16Small(k_ctx.hostSlice(u16).?, 0xF4_5104);
        fillBf16Small(v_ctx.hostSlice(u16).?, 0xF4_5105);

        // Single-pass: kps = 64 (covers all 36 keys in 1 split).
        meta.hostSlice(i32).?[0] = 0; // ctx_start
        meta.hostSlice(i32).?[1] = @intCast(n_ctx);
        meta.hostSlice(i32).?[2] = @intCast(cap);
        meta.hostSlice(i32).?[3] = 64; // kps
        meta.hostSlice(i32).?[4] = 64; // window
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

        // Poison own key `kb` at kvh=0, tok=2 with NaN (causally masked for fm=0,1; visible for fm=2,3).
        const kb_idx: usize = (0 * ql + 2) * d + 7;
        const kb_saved = kb.hostSlice(u16).?[kb_idx];
        kb.hostSlice(u16).?[kb_idx] = BF16_QNAN;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const got_sp = out_sp.hostSlice(u16).?;
        // fm=0, head=0..7 MUST be bit-identical; fm=2, head=0..7 MUST be non-finite; kvh=1 (head=8..15) bit-identical!
        for (0..8) |h| {
            try std.testing.expectEqualSlices(u16, base_sp[(0 * hq + h) * d .. (0 * hq + h + 1) * d], got_sp[(0 * hq + h) * d .. (0 * hq + h + 1) * d]);
            try expectRowNonFinite(got_sp, (2 * hq + h) * d, d, "Dflash2AttnPartSp kb=NaN");
        }
        for (8..16) |h| {
            try std.testing.expectEqualSlices(u16, base_sp[(2 * hq + h) * d .. (2 * hq + h + 1) * d], got_sp[(2 * hq + h) * d .. (2 * hq + h + 1) * d]);
        }

        // Split-K (splits=2, kps=32): kb[0, tok=2] lands in split 1 -> fm=2, head=0..7 MUST be non-finite after merge!
        meta.hostSlice(i32).?[3] = 32;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.dispatch.encodeAttnPartWithPso(&enc, pso_part, .{ .q_len = ql, .cap = cap, .splits = 2, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, part2, ml2);
            enc.memoryBarrierBuffers();
            try dflash2.dispatch.encodeAttnMergeWithPso(&enc, pso_merge, .{ .splits = 2, .rows = ql * hq }, part2, ml2, out_sk);
            enc.end();
            _ = try cb.commitAndWait();
        }
        kb.hostSlice(u16).?[kb_idx] = kb_saved;
        const got_sk = out_sk.hostSlice(u16).?;
        for (0..8) |h| {
            try expectRowNonFinite(got_sk, (2 * hq + h) * d, d, "Dflash2AttnSplitK+Merge kb=NaN");
        }

        // Also verify positive score +Inf overflow (q > 0, kb = +Inf) propagates non-finite in single-pass!
        const q_pos_idx: usize = (0 * ql + 2) * d + 7;
        const q_pos_saved = q.hostSlice(u16).?[q_pos_idx];
        q.hostSlice(u16).?[q_pos_idx] = 0x3F80; // +1.0 bf16
        kb.hostSlice(u16).?[kb_idx] = BF16_POS_INF;
        meta.hostSlice(i32).?[3] = 64;
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try dflash2.dispatch.encodeAttnPartSpWithPso(&enc, pso_sp, .{ .q_len = ql, .cap = cap, .splits = 1, .is_causal = true }, q, kb, vb, k_ctx, v_ctx, meta, out_sp);
            enc.end();
            _ = try cb.commitAndWait();
        }
        q.hostSlice(u16).?[q_pos_idx] = q_pos_saved;
        kb.hostSlice(u16).?[kb_idx] = kb_saved;
        try expectRowNonFinite(out_sp.hostSlice(u16).?, (2 * hq + 0) * d, d, "Dflash2AttnPartSp kb=+Inf q=+1");
    }

    std.debug.print("[GPU-ATTN-NONFINITE] all Family 4 attention split-merge & softmax non-finite cases PASS\n", .{});
}
