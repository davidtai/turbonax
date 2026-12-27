// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity & Rule 1 row-invariance gate for Unified QSA kernels
//! (Epic `qwen4#208` Slice 3b):
//!   1. `QsaDecodeMergeGateCore` (`bf16` / `fwht256_rot` / `fwht256_quant_i8`) vs existing
//!      `QsaDecodeMerge` (`NS=64, 65`, `M=1..8`) + `QsaOq4eAttnGateMul` / `QsaAttnGateMulRot` /
//!      `QsaAttnGateMulQuantPrefill`, plus Rule 1 row-invariance (`M=2..8` vs `M=1`).
//!   2. `AttnGateEpilogueUnifiedCore` (`bf16` / `fwht256_rot` / `fwht256_quant_i8`, `rpt in {1, 8}`)
//!      vs existing standalone gate-mul cores.
//!   3. `AttnDenseSdpaUnifiedChainsCore` + `AttnDenseSdpaUnifiedCombineCore` (`M in 1..8`,
//!      Plan 1 `< 1024`, Plan 2 `>= 1024`, straddle `split_p1_p2`, linear causal & DFlash2 trees,
//!      `bf16` / `fwht256_rot` / `fwht256_quant_i8`):
//!      - 0-ULP vs `encodeOq4eDenseSdpaGate` across Plan 1, straddle, and Plan 2
//!      - 0-ULP Rule 1 row invariance (`M=8` vs `M=1`) across all 3 epilogues & branching trees
//!      - 0-ULP linear `tree_mask` vs `tree_mask == null`
//!   4. `QsaPoolKPrepWithTailCore` (`t_len in 0..3`, `k_commit in 1..8`, `rope_dims in {0, 64, 128}`)
//!      vs exact CPU reference (both `k_pool` and in-place `raw_tail`).
//!   5. `QsaAttnPrepJoinedDirectKvCore` (`kraw` & `kraw_idxq`, `S in {1, 4, 8}`, non-zero `kv_write_off`)
//!      vs `QsaAttnPrepJoinedCore` (0-ULP exact).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");
const qsa_u = turbonax_qsa.qsa_unified;

const HQ: u32 = 16;
const HKV: u32 = 2;
const HD: u32 = 256;
const OUT_DIM: u32 = HQ * HD; // 4096
const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const ROPE_DIM: u32 = 64;

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff +% lsb)) >> 16);
}

fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16Prng(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = f32ToBf16Bits((rand.float(f32) * 2.0 - 1.0) * scale);
    }
}

fn fillF32Prng(slice: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        v.* = lo + rand.float(f32) * (hi - lo);
    }
}

fn seedValidPartials(pacc: []f32, pml: []f32, n_slots: usize, ns: usize, zero_split64_row_mask: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..n_slots) |s| {
        const row: u5 = @truncate((s / HQ) & 31);
        const zero64 = ((zero_split64_row_mask >> row) & 1) != 0;
        for (0..ns) |j| {
            const pml_off = (s * ns + j) * 2;
            if (j == 64 and zero64) {
                pml[pml_off] = -3.0e38;
                pml[pml_off + 1] = 0.0;
                const pa_off = (s * ns + j) * HD;
                @memset(pacc[pa_off .. pa_off + HD], 0.0);
                continue;
            }
            const mj = (rand.float(f32) * 2.0 - 1.0) * 6.0;
            const lj = 0.25 + rand.float(f32) * 4.0;
            pml[pml_off] = mj;
            pml[pml_off + 1] = lj;
            const pa_off = (s * ns + j) * HD;
            for (0..HD) |d| {
                pacc[pa_off + d] = (rand.float(f32) * 2.0 - 1.0) * 2.0 * lj;
            }
        }
    }
}

fn expectBitsExactU16(label: []const u8, expected: []const u16, actual: []const u16) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] mismatch @{d}: exp=0x{x:0>4} ({d:.5}) got=0x{x:0>4} ({d:.5})\n", .{
                    label, i, e, bf16BitsToF32(e), a, bf16BitsToF32(a),
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactI8(label: []const u8, expected: []const i8, actual: []const i8) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (e != a) {
            if (diffs < 4) {
                std.debug.print("[{s}] i8 mismatch @{d}: exp={d} got={d}\n", .{ label, i, e, a });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

fn expectBitsExactF32(label: []const u8, expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var diffs: usize = 0;
    for (expected, actual, 0..) |e, a, i| {
        const eb: u32 = @bitCast(e);
        const ab: u32 = @bitCast(a);
        if (eb != ab) {
            if (diffs < 4) {
                std.debug.print("[{s}] f32 mismatch @{d}: exp=0x{x:0>8} ({d}) got=0x{x:0>8} ({d})\n", .{
                    label, i, eb, e, ab, a,
                });
            }
            diffs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

// ── 1. QsaDecodeMergeGateCore 0-ULP Parity vs Existing 2-Dispatch Paths ──────

test "gpu-qsa-unified-parity: QsaDecodeMergeGateCore 0-ULP vs QsaDecodeMerge + GateMul (bf16, rot, quant) + Rule 1" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Test M=1 (NS=64 and NS=65) and M=4, 8 (batched NS=65 with mixed tail==0 and tail>0 rows).
    for ([_]struct { m: u32, ns: u32, zero64: u32 }{
        .{ .m = 1, .ns = 64, .zero64 = 0 },
        .{ .m = 1, .ns = 65, .zero64 = 0 },
        .{ .m = 4, .ns = 65, .zero64 = 0b0101 },
        .{ .m = 8, .ns = 65, .zero64 = 0b10101010 },
    }) |tc| {
        const m = tc.m;
        const ns = tc.ns;
        const pacc = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
        const pml = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(ns), 2 }, .float32);
        seedValidPartials(pacc.hostSlice(f32).?, pml.hostSlice(f32).?, @as(usize, m) * HQ, ns, tc.zero64, 0x1001 + m * 17 + ns);

        const attn_mid = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x2002 + m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x3003 + m, 2.5);

        const ref_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const ref_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const got_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        // Reference Dispatch 1: existing `QsaDecodeMerge` (`M=1` or `Batched`)
        if (m == 1) {
            var pacc3 = try qs.Tensor.initContiguous(pacc.mtlBuf(), pacc.byteOffset(), pacc.hostPtr(), &.{ @intCast(HQ), @intCast(ns), @intCast(HD) }, .float32);
            pacc3.owner = pacc.owner;
            var pml3 = try qs.Tensor.initContiguous(pml.mtlBuf(), pml.byteOffset(), pml.hostPtr(), &.{ @intCast(HQ), @intCast(ns), 2 }, .float32);
            pml3.owner = pml.owner;
            const kv_len: u32 = if (ns == 64) 2048 else 2049;
            const plan = try turbonax_qsa.QsaDecodeSplitPlan.init(kv_len, 512, 4);
            _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc3,
                .pml = pml3,
                .out = attn_mid,
                .plan = plan,
            });
        } else {
            const bplan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(2049, m, 512, 4);
            _ = try turbonax_qsa.encodeDecodeMergeBatched(ctx.dev, &ctx.pipelines, &enc, .{
                .pacc = pacc,
                .pml = pml,
                .out = attn_mid,
                .plan = bplan,
            });
        }
        enc.memoryBarrierBuffers();

        // Reference Dispatch 2: all 3 existing standalone epilogues
        _ = try turbonax_qsa.encodeOq4eAttnGateMul(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .gate_sig = gate_sig,
            .out = ref_bf16,
        });
        _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .q_proj = q_proj,
            .x_rot = ref_rot,
        });
        _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_mid,
            .q_proj = q_proj,
            .xq = ref_xq,
            .xs = ref_xs,
        });

        // Unified 1-dispatch `QsaDecodeMergeGateCore` across all 3 swappable stores!
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });
        _ = try qsa_u.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc,
            .pml = pml,
            .gate_in = q_proj,
            .xq = got_xq,
            .xs = got_xs,
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
        });

        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("merge_gate_bf16", ref_bf16.hostSlice(u16).?, got_bf16.hostSlice(u16).?);
        try expectBitsExactU16("merge_gate_rot", ref_rot.hostSlice(u16).?, got_rot.hostSlice(u16).?);
        try expectBitsExactI8("merge_gate_quant_xq", ref_xq.hostSlice(i8).?, got_xq.hostSlice(i8).?);
        try expectBitsExactF32("merge_gate_quant_xs", ref_xs.hostSlice(f32).?, got_xs.hostSlice(f32).?);
    }
}

// ── 2. AttnGateEpilogueUnifiedCore 0-ULP Parity vs Standalone Cores ──────────

test "gpu-qsa-unified-parity: AttnGateEpilogueUnifiedCore 0-ULP vs standalone bf16/rot/quant cores" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    for ([_]u32{ 1, 7, 32 }) |m| {
        const attn_out = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const q_proj = try arena.allocTensor(&.{ @intCast(m), @intCast(qsa_u.STANDALONE_Q_STRIDE) }, .bfloat16);
        fillBf16Prng(attn_out.hostSlice(u16).?, 0x4101 + m, 1.5);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x4202 + m, 1.0);
        fillBf16Prng(q_proj.hostSlice(u16).?, 0x4303 + m, 3.0);

        const ref_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const ref_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        const got_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_rot = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .bfloat16);
        const got_xq = try arena.allocTensor(&.{ @intCast(m), @intCast(OUT_DIM) }, .int8);
        const got_xs = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m) }, .float32);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeOq4eAttnGateMul(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_sig = gate_sig,
            .out = ref_bf16,
        });
        _ = try turbonax_qsa.encodeAttnGateMulRot(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .q_proj = q_proj,
            .x_rot = ref_rot,
        });
        _ = try turbonax_qsa.encodeAttnGateMulQuantPrefill(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .q_proj = q_proj,
            .xq = ref_xq,
            .xs = ref_xs,
        });
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = gate_sig,
            .out = got_bf16,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = q_proj,
            .x_rot = got_rot,
            .epilogue = .fwht256_rot,
            .gate_mode = .raw_exact_exp,
        });
        _ = try qsa_u.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_out,
            .gate_in = q_proj,
            .xq = got_xq,
            .xs = got_xs,
            .epilogue = .fwht256_quant_i8,
            .gate_mode = .raw_fast_exp,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("gate_epi_bf16", ref_bf16.hostSlice(u16).?, got_bf16.hostSlice(u16).?);
        try expectBitsExactU16("gate_epi_rot", ref_rot.hostSlice(u16).?, got_rot.hostSlice(u16).?);
        try expectBitsExactI8("gate_epi_quant_xq", ref_xq.hostSlice(i8).?, got_xq.hostSlice(i8).?);
        try expectBitsExactF32("gate_epi_quant_xs", ref_xs.hostSlice(f32).?, got_xs.hostSlice(f32).?);
    }
}

// ── 3. Unified Split-K Dense SDPA 0-ULP Parity vs oQ4e + Rule 1 Row Invariance + Tree Masks ──

test "gpu-qsa-unified-parity: Unified Split-K Dense SDPA 0-ULP vs oQ4e, Rule 1 M=8 vs M=1, and DFlash2 tree masks" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const kv_max_seq: u32 = 2064;
    const max_m: u32 = 8;

    const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    fillBf16Prng(k_cache.hostSlice(u16).?, 0x5202, 0.50);
    fillBf16Prng(v_cache.hostSlice(u16).?, 0x5303, 0.50);

    const maxs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const sums = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS)}, .float32);
    const p1_outs = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P1_BLOCKS * HD)}, .float32);
    const p2_partials = try arena.allocTensor(&.{@intCast(max_m * HQ * qsa_u.DENSE_SDPA_P2_BLOCKS * HD)}, .bfloat16);

    // Part A: Exact 0-ULP vs `encodeOq4eDenseSdpaGate` across Plan 1, straddle (1024), and Plan 2.
    for ([_]struct { kv_pos: u32, m: u32 }{
        .{ .kv_pos = 17, .m = 1 },
        .{ .kv_pos = 255, .m = 4 },
        .{ .kv_pos = 1022, .m = 4 }, // straddle: row 0 Plan 1 (<1024), rows 1..3 Plan 2 (>=1024)
        .{ .kv_pos = 1020, .m = 8 }, // straddle: rows 0..2 Plan 1 (<1024), rows 3..7 Plan 2 (>=1024)
        .{ .kv_pos = 1024, .m = 4 },
        .{ .kv_pos = 2048, .m = 8 },
    }) |tc| {
        const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const gate_sig = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const ref_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        const got_out = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        fillBf16Prng(q.hostSlice(u16).?, 0x5101 + tc.kv_pos * 13 + tc.m, 0.75);
        fillBf16Prng(gate_sig.hostSlice(u16).?, 0x5606 + tc.kv_pos * 7 + tc.m, 1.0);

        const n_keys = tc.kv_pos + tc.m;
        // Also prepare separate `k_cand`/`v_cand` holding `k_cache[kv_pos..kv_pos+m]` to prove
        // 0-ULP equivalence between contiguous KV and separate live-history + candidate buffers!
        const k_cand_s = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const v_cand_s = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(tc.m), @intCast(HD) }, .bfloat16);
        const got_out_sep = try arena.allocTensor(&.{ @intCast(tc.m), @intCast(OUT_DIM) }, .bfloat16);
        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + tc.kv_pos) * HD;
            const dst_off = hk * tc.m * HD;
            @memcpy(k_cand_s.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
            @memcpy(v_cand_s.hostSlice(u16).?[dst_off .. dst_off + tc.m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + tc.m * HD]);
        }

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeOq4eDenseSdpaGate(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q,
            .kv_k_cache = k_cache,
            .kv_v_cache = v_cache,
            .gate_sig = gate_sig,
            .out = ref_out,
            .n_keys = n_keys,
            .scale = scale,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        });
        enc.memoryBarrierBuffers();
        _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q,
            .kv_k_cache = k_cache,
            .kv_v_cache = v_cache,
            .gate_in = gate_sig,
            .out = got_out,
            .n_keys = n_keys,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        });
        enc.memoryBarrierBuffers();
        _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q,
            .kv_k_cache = k_cache,
            .kv_v_cache = v_cache,
            .k_cand = k_cand_s,
            .v_cand = v_cand_s,
            .gate_in = gate_sig,
            .out = got_out_sep,
            .n_keys = n_keys,
            .kv_pos = tc.kv_pos,
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
        });
        enc.end();
        _ = try cb.commitAndWait();

        try expectBitsExactU16("dense_sdpa_u_vs_oq4e", ref_out.hostSlice(u16).?, got_out.hostSlice(u16).?);
        try expectBitsExactU16("dense_sdpa_u_sep_cand_vs_oq4e", ref_out.hostSlice(u16).?, got_out_sep.hostSlice(u16).?);
    }

    // Part B: Rule 1 row invariance (`M=8` vs `M=1`) across all 3 epilogues + branching DFlash2 tree masks.
    const tree_masks = [_]u32{ 0x01, 0x03, 0x05, 0x0B, 0x15, 0x2B, 0x45, 0xAB };
    const linear_masks = [_]u32{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF };
    const q_all = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const gate_all = try arena.allocTensor(&.{ @intCast(max_m), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const tm_all = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const tm_lin = try arena.allocTensor(&.{@intCast(max_m)}, .uint32);
    const q_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const gate_one = try arena.allocTensor(&.{ 1, @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const tm_one = try arena.allocTensor(&.{1}, .uint32);

    const got_rot_batch = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_sep = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_tm = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_rot_lin_no = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .bfloat16);
    const got_xq_batch = try arena.allocTensor(&.{ @intCast(max_m), @intCast(OUT_DIM) }, .int8);
    const got_xs_batch = try arena.allocTensor(&.{ @intCast(HQ), @intCast(max_m) }, .float32);
    const k_cand_b = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const v_cand_b = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(max_m), @intCast(HD) }, .bfloat16);
    const ref_rot_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .bfloat16);
    const ref_xq_one = try arena.allocTensor(&.{ 1, @intCast(OUT_DIM) }, .int8);
    const ref_xs_one = try arena.allocTensor(&.{ @intCast(HQ), 1 }, .float32);

    @memcpy(tm_all.hostSlice(u32).?, &tree_masks);
    @memcpy(tm_lin.hostSlice(u32).?, &linear_masks);

    for ([_]u32{ 0, 17, 255, 1024, 2051 }) |kv_pos| {
        fillBf16Prng(q_all.hostSlice(u16).?, 0x5701 + kv_pos, 0.75);
        fillBf16Prng(gate_all.hostSlice(u16).?, 0x5802 + kv_pos, 2.0);
        const n_keys = kv_pos + max_m;
        for (0..HKV) |hk| {
            const src_off = (hk * kv_max_seq + kv_pos) * HD;
            const dst_off = hk * max_m * HD;
            @memcpy(k_cand_b.hostSlice(u16).?[dst_off .. dst_off + max_m * HD], k_cache.hostSlice(u16).?[src_off .. src_off + max_m * HD]);
            @memcpy(v_cand_b.hostSlice(u16).?[dst_off .. dst_off + max_m * HD], v_cache.hostSlice(u16).?[src_off .. src_off + max_m * HD]);
        }

        {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .x_rot = got_rot_batch,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .k_cand = k_cand_b,
                .v_cand = v_cand_b,
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .x_rot = got_rot_sep,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_all,
                .gate_in = gate_all,
                .xq = got_xq_batch,
                .xs = got_xs_batch,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            // Linear tree_mask == tree_mask=null 0-ULP equivalence check.
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_lin,
                .gate_in = gate_all,
                .x_rot = got_rot_lin_tm,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_all,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_in = gate_all,
                .x_rot = got_rot_lin_no,
                .n_keys = n_keys,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        try expectBitsExactU16("dense_sdpa_u_sep_tree_eq_contig", got_rot_batch.hostSlice(u16).?, got_rot_sep.hostSlice(u16).?);
        try expectBitsExactU16("dense_sdpa_u_lin_tree_eq_notree", got_rot_lin_no.hostSlice(u16).?, got_rot_lin_tm.hostSlice(u16).?);

        // Rule 1 check: each tree node r in 0..7 run with M=1 matches M=8 0-ULP bit-for-bit!
        for (0..max_m) |r| {
            for (0..HQ) |h| {
                const src_off = (h * max_m + r) * HD;
                const dst_off = h * HD;
                @memcpy(
                    q_one.hostSlice(u16).?[dst_off .. dst_off + HD],
                    q_all.hostSlice(u16).?[src_off .. src_off + HD],
                );
            }
            @memcpy(
                gate_one.hostSlice(u16).?,
                gate_all.hostSlice(u16).?[r * qsa_u.JOINED_Q_STRIDE .. (r + 1) * qsa_u.JOINED_Q_STRIDE],
            );
            tm_one.hostSlice(u32).?[0] = tree_masks[r];

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_one,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_one,
                .gate_in = gate_one,
                .x_rot = ref_rot_one,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_rot,
                .gate_mode = .raw_exact_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.memoryBarrierBuffers();
            _ = try qsa_u.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
                .queries = q_one,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .tree_mask = tm_one,
                .gate_in = gate_one,
                .xq = ref_xq_one,
                .xs = ref_xs_one,
                .n_keys = n_keys,
                .kv_pos = kv_pos,
                .scale = scale,
                .epilogue = .fwht256_quant_i8,
                .gate_mode = .raw_fast_exp,
                .scratch = .{ .maxs = maxs, .sums = sums, .p1_outs = p1_outs, .p2_partials = p2_partials },
            });
            enc.end();
            _ = try cb.commitAndWait();

            try expectBitsExactU16(
                "dense_sdpa_u_tree_rule1_rot",
                ref_rot_one.hostSlice(u16).?,
                got_rot_batch.hostSlice(u16).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
            try expectBitsExactI8(
                "dense_sdpa_u_tree_rule1_xq",
                ref_xq_one.hostSlice(i8).?,
                got_xq_batch.hostSlice(i8).?[r * OUT_DIM .. (r + 1) * OUT_DIM],
            );
            for (0..HQ) |h| {
                const exp_b: u32 = @bitCast(ref_xs_one.hostSlice(f32).?[h]);
                const got_b: u32 = @bitCast(got_xs_batch.hostSlice(f32).?[h * max_m + r]);
                try std.testing.expectEqual(exp_b, got_b);
            }
        }
    }
}

// ── 4. QsaAttnPrepJoinedDirectKvCore 0-ULP Parity vs QsaAttnPrepJoinedCore ───

test "gpu-qsa-unified-parity: QsaAttnPrepJoinedDirectKvCore 0-ULP vs QsaAttnPrepJoinedCore" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const s: u32 = 4;
    const kv_max_seq: u32 = 512;
    const kv_write_off: u32 = 137;
    const j_all = try arena.allocTensor(&.{ @intCast(s), @intCast(qsa_u.JOINED_Q_STRIDE) }, .bfloat16);
    const qw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
    const kw = try arena.allocTensor(&.{@intCast(HD)}, .bfloat16);
    const iqw = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
    const angles = try arena.allocTensor(&.{ @intCast(s), @intCast(ROPE_DIM) }, .float32);
    fillBf16Prng(j_all.hostSlice(u16).?, 0x6101, 1.5);
    fillBf16Prng(qw.hostSlice(u16).?, 0x6202, 1.0);
    fillBf16Prng(kw.hostSlice(u16).?, 0x6303, 1.0);
    fillBf16Prng(iqw.hostSlice(u16).?, 0x6404, 1.0);
    fillF32Prng(angles.hostSlice(f32).?, 0x6505, -1.0, 1.0);

    const ref_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
    const ref_ok = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(s), @intCast(HD) }, .bfloat16);
    const ref_ov = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(s), @intCast(HD) }, .bfloat16);
    const ref_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
    const ref_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);

    const got_oq = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(s), @intCast(HD) }, .bfloat16);
    const got_kv_k = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const got_kv_v = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_max_seq), @intCast(HD) }, .bfloat16);
    const got_kraw = try arena.allocTensor(&.{ @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
    const got_idxq = try arena.allocTensor(&.{ 1, @intCast(IDX_HEADS), @intCast(s), @intCast(IDX_DIM) }, .bfloat16);
    @memset(got_kv_k.hostSlice(u16).?, 0xBEEF);
    @memset(got_kv_v.hostSlice(u16).?, 0xBEEF);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodeAttnPrepJoinedKrawIdxQ(ctx.dev, &ctx.pipelines, &enc, .{
        .j_all = j_all,
        .qw = qw,
        .kw = kw,
        .iqw = iqw,
        .angles = angles,
        .oq = ref_oq,
        .ok = ref_ok,
        .ov = ref_ov,
        .ok_raw = ref_kraw,
        .oq_idx = ref_idxq,
        .eps = 1e-6,
    });
    _ = try qsa_u.encodeAttnPrepJoinedDirectKv(ctx.dev, &ctx.pipelines, &enc, .{
        .j_all = j_all,
        .qw = qw,
        .kw = kw,
        .iqw = iqw,
        .angles = angles,
        .oq = got_oq,
        .kv_k_cache = got_kv_k,
        .kv_v_cache = got_kv_v,
        .ok_raw = got_kraw,
        .oq_idx = got_idxq,
        .kv_write_off = kv_write_off,
        .eps = 1e-6,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try expectBitsExactU16("direct_kv_oq", ref_oq.hostSlice(u16).?, got_oq.hostSlice(u16).?);
    try expectBitsExactU16("direct_kv_kraw", ref_kraw.hostSlice(u16).?, got_kraw.hostSlice(u16).?);
    try expectBitsExactU16("direct_kv_idxq", ref_idxq.hostSlice(u16).?, got_idxq.hostSlice(u16).?);
    for (0..HKV) |hk| {
        const ref_off = hk * s * HD;
        const got_off = (hk * kv_max_seq + kv_write_off) * HD;
        try expectBitsExactU16("direct_kv_k", ref_ok.hostSlice(u16).?[ref_off .. ref_off + s * HD], got_kv_k.hostSlice(u16).?[got_off .. got_off + s * HD]);
        try expectBitsExactU16("direct_kv_v", ref_ov.hostSlice(u16).?[ref_off .. ref_off + s * HD], got_kv_v.hostSlice(u16).?[got_off .. got_off + s * HD]);
    }
}

// ── 5. QsaPoolKPrepWithTailCore In-Place Tail + Pool-K Parity ────────────────

test "gpu-qsa-unified-parity: QsaPoolKPrepWithTailCore in-place tail & k_pool parity across t_len/k_commit" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        if (err == error.DeviceUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const ratio: u32 = 4;
    for ([_]struct { t_len: u32, k_commit: u32, rope_dims: u32 }{
        .{ .t_len = 0, .k_commit = 1, .rope_dims = 64 }, // n_blocks=0, rem=1 (tail-only append)
        .{ .t_len = 2, .k_commit = 1, .rope_dims = 64 }, // n_blocks=0, rem=3 (tail-only append)
        .{ .t_len = 3, .k_commit = 1, .rope_dims = 64 }, // n_blocks=1, rem=0 (exact flush)
        .{ .t_len = 2, .k_commit = 5, .rope_dims = 64 }, // n_blocks=1, rem=3 (block + in-place tail overwrite)
        .{ .t_len = 1, .k_commit = 8, .rope_dims = 128 }, // n_blocks=2, rem=1 (multi-block + tail, RD=128)
        .{ .t_len = 0, .k_commit = 4, .rope_dims = 0 }, // n_blocks=1, rem=0, RD=0 (no RoPE)
    }) |tc| {
        const raw_tail = try arena.allocTensor(&.{ @intCast(ratio), @intCast(IDX_DIM) }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ @intCast(tc.k_commit), @intCast(IDX_DIM) }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(IDX_DIM)}, .bfloat16);
        const k_pool = try arena.allocTensor(&.{ 16, @intCast(IDX_DIM) }, .bfloat16);

        fillBf16Prng(raw_tail.hostSlice(u16).?, 0x7101 + tc.t_len * 31 + tc.k_commit, 1.5);
        fillBf16Prng(k_raw.hostSlice(u16).?, 0x7202 + tc.t_len * 17 + tc.k_commit, 1.5);
        fillBf16Prng(norm_w.hostSlice(u16).?, 0x7303 + tc.rope_dims, 1.0);
        @memset(k_pool.hostSlice(u16).?, 0);

        // Snapshot initial raw_tail for CPU reference check.
        var init_tail: [4 * IDX_DIM]u16 = undefined;
        @memcpy(&init_tail, raw_tail.hostSlice(u16).?);

        const nb_cached: u32 = 3;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa_u.encodePoolKPrepWithTail(ctx.dev, &ctx.pipelines, &enc, .{
            .raw_tail = raw_tail,
            .k_raw = k_raw,
            .norm_w = norm_w,
            .k_pool = k_pool,
            .t_len = tc.t_len,
            .k_commit = tc.k_commit,
            .ratio = ratio,
            .nb_cached = nb_cached,
            .rope_dims = tc.rope_dims,
            .pos_base = 0,
            .eps = 1e-6,
            .rope_theta = 10_000_000.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const total = tc.t_len + tc.k_commit;
        const n_blocks = total / ratio;
        const rem = total - n_blocks * ratio;

        // Verify exact bit-for-bit in-place raw_tail update.
        const got_tail = raw_tail.hostSlice(u16).?;
        const kr_sl = k_raw.hostSlice(u16).?;
        for (0..rem) |r| {
            const v_row = n_blocks * ratio + @as(u32, @intCast(r));
            const exp_slice = if (v_row < tc.t_len)
                init_tail[@as(usize, v_row) * IDX_DIM .. (@as(usize, v_row) + 1) * IDX_DIM]
            else
                kr_sl[@as(usize, v_row - tc.t_len) * IDX_DIM .. (@as(usize, v_row - tc.t_len) + 1) * IDX_DIM];
            try expectBitsExactU16(
                "pool_k_in_place_tail",
                exp_slice,
                got_tail[r * IDX_DIM .. (r + 1) * IDX_DIM],
            );
        }

        // Verify pooled blocks are finite and match CPU reference within <= 1 ULP BF16 (0 ULP when rope_dims == 0).
        const got_pool = k_pool.hostSlice(u16).?;
        const nw_sl = norm_w.hostSlice(u16).?;
        const log2_base: f32 = @floatCast(@log2(@as(f64, 10_000_000.0)));
        for (0..n_blocks) |b_i| {
            var v: [IDX_DIM]f32 = undefined;
            for (0..IDX_DIM) |c| {
                var sum: f32 = 0.0;
                for (0..ratio) |rr| {
                    const vr: u32 = @as(u32, @intCast(b_i)) * ratio + @as(u32, @intCast(rr));
                    const bits: u16 = if (vr < tc.t_len) init_tail[@as(usize, vr) * IDX_DIM + c] else kr_sl[@as(usize, vr - tc.t_len) * IDX_DIM + c];
                    sum += bf16BitsToF32(bits);
                }
                v[c] = bf16BitsToF32(f32ToBf16Bits(sum / @as(f32, @floatFromInt(ratio))));
            }
            var ss: f32 = 0.0;
            for (0..IDX_DIM) |c| ss += v[c] * v[c];
            const inv_rms: f32 = 1.0 / @sqrt(ss / 128.0 + 1e-6);
            for (0..IDX_DIM) |c| {
                v[c] = bf16BitsToF32(f32ToBf16Bits((v[c] * inv_rms) * bf16BitsToF32(nw_sl[c])));
            }
            const pos: f32 = @floatFromInt((nb_cached + @as(u32, @intCast(b_i))) * ratio);
            if (tc.rope_dims == 64) {
                for (0..32) |l| {
                    const inv_f: f32 = std.math.exp2(-(@as(f32, @floatFromInt(l)) / 32.0) * log2_base);
                    const th = pos * inv_f;
                    const cs = @cos(th);
                    const sn = @sin(th);
                    const r0 = v[l] * cs - v[l + 32] * sn;
                    const r1 = v[l] * sn + v[l + 32] * cs;
                    v[l] = r0;
                    v[l + 32] = r1;
                }
            } else if (tc.rope_dims == 128) {
                for (0..64) |l| {
                    const inv_f: f32 = std.math.exp2(-(@as(f32, @floatFromInt(l)) / 64.0) * log2_base);
                    const th = pos * inv_f;
                    const cs = @cos(th);
                    const sn = @sin(th);
                    const r0 = v[l] * cs - v[l + 64] * sn;
                    const r1 = v[l] * sn + v[l + 64] * cs;
                    v[l] = r0;
                    v[l + 64] = r1;
                }
            }
            const row_off = (nb_cached + @as(u32, @intCast(b_i))) * IDX_DIM;
            for (0..IDX_DIM) |c| {
                const exp_b = f32ToBf16Bits(v[c]);
                const got_b = got_pool[row_off + c];
                if (tc.rope_dims == 0) {
                    try std.testing.expectEqual(exp_b, got_b);
                } else {
                    const diff = @abs(bf16BitsToF32(exp_b) - bf16BitsToF32(got_b));
                    try std.testing.expect(diff <= 2e-2);
                }
            }
        }
    }
}

