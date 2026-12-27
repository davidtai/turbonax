// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity and paired A/B/B/A micro-timing gate for batched linear-verify sparse QSA
//! (`encodeDecodePartsBatched` + `encodeDecodeMergeBatched`, `M = 1..8`) vs sequential `M = 1`
//! `encodeDecodeParts` + `encodeDecodeMerge` (and timing vs `encodeTreeDecSoloMultiq` + `encodeSmallSMerge`).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const HQ: u32 = 16;
const HKV: u32 = 2;
const HD: u32 = 256;
const KB: u32 = 512;
const RATIO: u32 = 4;
const NS_BATCHED: u32 = 65;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff +% lsb)) >> 16);
}

fn fillBf16Prng(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (slice) |*v| {
        const f = (rand.float(f32) * 2.0 - 1.0) * scale;
        v.* = f32ToBf16(f);
    }
}

fn fillBlocksPerRow(blocks: []i32, kv_len_base: u32, m_rows: u32, seed: u64, with_sentinels_row: ?u32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..m_rows) |r| {
        const k_len_r = kv_len_base + @as(u32, @intCast(r));
        const complete_nb = k_len_r / RATIO;
        const row_slice = blocks[r * KB .. (r + 1) * KB];
        const active_kb: usize = if (with_sentinels_row != null and with_sentinels_row.? == @as(u32, @intCast(r))) 300 else KB;
        var stride = complete_nb / @as(u32, @intCast(active_kb));
        if (stride == 0) stride = 1;
        const jitter = rand.uintLessThan(u32, @max(@as(u32, 1), complete_nb - @as(u32, @intCast(active_kb)) * stride + 1));
        for (0..active_kb) |j| {
            row_slice[j] = @intCast(@min(complete_nb - 1, jitter + @as(u32, @intCast(j)) * stride));
        }
        for (active_kb..KB) |j| {
            row_slice[j] = 0x7fffffff;
        }
    }
}

fn fillKvCacheFast(
    slice: []u16,
    kv_cap: u32,
    blocks: []const i32,
    m_rows: u32,
    kv_len_base: u32,
    seed: u64,
    scale: f32,
) void {
    if (kv_cap <= 65536) {
        fillBf16Prng(slice, seed, scale);
        return;
    }
    // For 1M-context caches (~1 GiB per K/V tensor), seed every selected block's `RATIO` keys
    // and the trailing local window across all `HKV` heads so every accessed page has non-zero
    // deterministic PRNG values without spending seconds filling untouched pages on CPU.
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const head_stride: usize = @as(usize, kv_cap) * HD;
    for (0..m_rows) |r| {
        const row_blks = blocks[r * KB .. (r + 1) * KB];
        for (row_blks) |b_raw| {
            if (b_raw < 0 or b_raw == 0x7fffffff) continue;
            const b: u32 = @intCast(b_raw);
            const k0: u32 = b * RATIO;
            if (k0 + RATIO > kv_cap) continue;
            for (0..HKV) |hk| {
                const base = hk * head_stride + @as(usize, k0) * HD;
                for (slice[base .. base + @as(usize, RATIO) * HD]) |*v| {
                    v.* = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale);
                }
            }
        }
    }
    const tail_start: u32 = kv_len_base -| 16;
    const tail_end: u32 = @min(kv_cap, kv_len_base + m_rows + 8);
    for (0..HKV) |hk| {
        const base = hk * head_stride + @as(usize, tail_start) * HD;
        const len = @as(usize, tail_end - tail_start) * HD;
        for (slice[base .. base + len]) |*v| {
            v.* = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale);
        }
    }
}

fn runParityCase(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    kv_len_base: u32,
    m_rows: u32,
    with_sentinels_row: ?u32,
    mutate_last_row_block: bool,
) !usize {
    const max_kv: u32 = kv_len_base + m_rows - 1;
    const kv_cap: u32 = ((max_kv + 63) / 64) * 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    const kv_bytes: usize = @as(usize, HKV) * @as(usize, kv_cap) * HD * 2;
    const arena_bytes: usize = @max(@as(usize, 256 * 1024 * 1024), kv_bytes * 2 + 128 * 1024 * 1024);
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const q_batched = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const blocks_batched = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(KB) }, .int32);
    const pacc_batched = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_BATCHED), @intCast(HD) }, .float32);
    const pml_batched = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_BATCHED), 2 }, .float32);
    const gate_ones = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);
    @memset(gate_ones.hostSlice(u16).?, 0x3F80);
    const out_batched = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);

    fillBlocksPerRow(blocks_batched.hostSlice(i32).?, kv_len_base, m_rows, 0x4004 + kv_len_base, with_sentinels_row);
    fillBf16Prng(q_batched.hostSlice(u16).?, 0x1001 + kv_len_base + m_rows, 0.75);
    fillKvCacheFast(k_cache.hostSlice(u16).?, kv_cap, blocks_batched.hostSlice(i32).?, m_rows, kv_len_base, 0x2002 + kv_len_base, 0.50);
    fillKvCacheFast(v_cache.hostSlice(u16).?, kv_cap, blocks_batched.hostSlice(i32).?, m_rows, kv_len_base, 0x3003 + kv_len_base, 0.50);

    // 1) Batched M-row launch (single CB): PartsBatched -> unified MergeGate (gate_ones = 1.0)
    const bplan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(kv_len_base, m_rows, KB, RATIO);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodePartsBatched(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_batched,
            .k = k_cache,
            .v = v_cache,
            .blocks = blocks_batched,
            .pacc = pacc_batched,
            .pml = pml_batched,
            .scale = scale,
            .plan = bplan,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc_batched,
            .pml = pml_batched,
            .gate_in = gate_ones,
            .out = out_batched,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // 2) Sequential M=1 reference launches (`encodeDecodeParts` + `encodeDecodeMerge`, untouched M=1 path)
    const q_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const blocks_one = try arena.allocTensor(&.{ 1, 1, @intCast(KB) }, .int32);
    const pacc_one64 = try arena.allocTensor(&.{ @intCast(HQ), 64, @intCast(HD) }, .float32);
    const pml_one64 = try arena.allocTensor(&.{ @intCast(HQ), 64, 2 }, .float32);
    const pacc_one65 = try arena.allocTensor(&.{ @intCast(HQ), 65, @intCast(HD) }, .float32);
    const pml_one65 = try arena.allocTensor(&.{ @intCast(HQ), 65, 2 }, .float32);
    const out_one = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);

    const ref_all = try alloc.alloc(u16, @as(usize, HQ) * m_rows * HD);
    defer alloc.free(ref_all);
    const qb_s = q_batched.hostSlice(u16).?;
    const bl_s = blocks_batched.hostSlice(i32).?;

    for (0..m_rows) |r| {
        const q1_s = q_one.hostSlice(u16).?;
        for (0..HQ) |h| {
            const src_off = (h * m_rows + r) * HD;
            @memcpy(q1_s[h * HD .. (h + 1) * HD], qb_s[src_off .. src_off + HD]);
        }
        const bl1_s = blocks_one.hostSlice(i32).?;
        @memcpy(bl1_s, bl_s[r * KB .. (r + 1) * KB]);
        if (mutate_last_row_block and r + 1 == m_rows) {
            bl1_s[0] = if (bl1_s[0] == 0) 1 else 0;
        }

        const k_len_r = kv_len_base + @as(u32, @intCast(r));
        const plan1 = try turbonax_qsa.QsaDecodeSplitPlan.init(k_len_r, KB, RATIO);
        const pacc1 = if (plan1.n_splits == 64) pacc_one64 else pacc_one65;
        const pml1 = if (plan1.n_splits == 64) pml_one64 else pml_one65;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q_one,
            .k = k_cache,
            .v = v_cache,
            .blocks = blocks_one,
            .pacc = pacc1,
            .pml = pml1,
            .scale = scale,
            .plan = plan1,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc1,
            .pml = pml1,
            .out = out_one,
            .plan = plan1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const o1_s = out_one.hostSlice(u16).?;
        @memcpy(ref_all[r * HQ * HD .. (r + 1) * HQ * HD], o1_s[0 .. HQ * HD]);
    }

    const got_s = out_batched.hostSlice(u16).?;
    var diffs: usize = 0;
    for (got_s, ref_all) |a, b| {
        if (a != b) diffs += 1;
    }
    return diffs;
}

test "gpu-qsa-decode-batched-parity: 0-ULP vs sequential M=1 across 2048 straddle, 17724 p01, sentinels, and mutant catch" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const d_2048 = try runParityCase(&ctx, alloc, 2048, 8, 3, false);
    std.debug.print("[qsa-decode-batched] kv=2048 M=8 (NS64+NS65+sentinel_row3) diffs={d}\n", .{d_2048});
    try std.testing.expectEqual(@as(usize, 0), d_2048);

    const d_17k = try runParityCase(&ctx, alloc, 17724, 8, null, false);
    std.debug.print("[qsa-decode-batched] kv=17724 M=8 (p01 straddle) diffs={d}\n", .{d_17k});
    try std.testing.expectEqual(@as(usize, 0), d_17k);

    const d_m1 = try runParityCase(&ctx, alloc, 17725, 1, null, false);
    std.debug.print("[qsa-decode-batched] kv=17725 M=1 diffs={d}\n", .{d_m1});
    try std.testing.expectEqual(@as(usize, 0), d_m1);

    // 1M context (258,048 complete blocks, NS64 + NS65 straddle across M=4 rows)
    const d_1m = try runParityCase(&ctx, alloc, 1_032_192, 4, null, false);
    std.debug.print("[qsa-decode-batched] kv=1032192 M=4 (1M=258048 blocks) diffs={d}\n", .{d_1m});
    try std.testing.expectEqual(@as(usize, 0), d_1m);

    const d_mut = try runParityCase(&ctx, alloc, 2048, 4, null, true);
    std.debug.print("[qsa-decode-batched] planted block mutant diffs={d}\n", .{d_mut});
    try std.testing.expect(d_mut > 0);
}

test "gpu-qsa-decode-batched-speed: standard speed gate M=1..8 vs TreeDecSoloMultiq at kv=17725 and 1M (258048 blocks)" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const CtxCase = struct { tag: []const u8, kv_base: u32, kv_cap: u32 };
    const ctx_cases = [_]CtxCase{
        .{ .tag = "17k", .kv_base = 17_725, .kv_cap = 17_792 },
        .{ .tag = "1m", .kv_base = 1_032_193, .kv_cap = 1_032_256 },
    };
    const ms = [_]u32{ 1, 2, 4, 5, 8 };
    var gate: harness.SpeedGate = .{};

    for (ctx_cases) |cc| {
        const kv_base = cc.kv_base;
        const kv_cap = cc.kv_cap;
        const kv_bytes: usize = @as(usize, HKV) * @as(usize, kv_cap) * HD * 2;
        const arena_bytes: usize = @max(@as(usize, 256 * 1024 * 1024), kv_bytes * 2 + 128 * 1024 * 1024);
        var arena = try ctx.createArena(arena_bytes);
        defer arena.deinit();

        const k_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const v_cache = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
        const ancb = try arena.allocTensor(&.{8}, .uint32);
        @memset(ancb.hostSlice(u32).?, 0);

        for (ms) |m| {
            const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
            const nk = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m), @intCast(HD) }, .bfloat16);
            const nv = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m), @intCast(HD) }, .bfloat16);
            const blocks = try arena.allocTensor(&.{ 1, @intCast(m), @intCast(KB) }, .int32);
            const pacc_b = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(NS_BATCHED), @intCast(HD) }, .float32);
            const pml_b = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ), @intCast(NS_BATCHED), 2 }, .float32);
            const out_b = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m), @intCast(HD) }, .bfloat16);
            const gate_ones_s = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ * HD) }, .bfloat16);
            @memset(gate_ones_s.hostSlice(u16).?, 0x3F80);
            const out_mg = try arena.allocTensor(&.{ @intCast(m), @intCast(HQ * HD) }, .bfloat16);

            fillBlocksPerRow(blocks.hostSlice(i32).?, kv_base, m, 0xa000 + m + kv_base, null);
            fillBf16Prng(q.hostSlice(u16).?, 0x7000 + m, 0.75);
            fillBf16Prng(nk.hostSlice(u16).?, 0x8000 + m, 0.5);
            fillBf16Prng(nv.hostSlice(u16).?, 0x9000 + m, 0.5);
            fillKvCacheFast(k_cache.hostSlice(u16).?, kv_cap, blocks.hostSlice(i32).?, m, kv_base, 0x5555 + m, 0.5);
            fillKvCacheFast(v_cache.hostSlice(u16).?, kv_cap, blocks.hostSlice(i32).?, m, kv_base, 0x6666 + m, 0.5);

            const bplan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(kv_base, m, KB, RATIO);
            var name_buf: [64]u8 = undefined;

            if (m == 1) {
                const plan1 = try turbonax_qsa.QsaDecodeSplitPlan.init(kv_base, KB, RATIO);
                const pacc1 = try arena.allocTensor(&.{ @intCast(HQ), @intCast(plan1.n_splits), @intCast(HD) }, .float32);
                const pml1 = try arena.allocTensor(&.{ @intCast(HQ), @intCast(plan1.n_splits), 2 }, .float32);
                const M1Ctx = struct {
                    ctx: *qs.Context,
                    q: qs.Tensor,
                    k: qs.Tensor,
                    v: qs.Tensor,
                    bl: qs.Tensor,
                    pacc1: qs.Tensor,
                    pml1: qs.Tensor,
                    pacc_b: qs.Tensor,
                    pml_b: qs.Tensor,
                    out: qs.Tensor,
                    gate_ones: qs.Tensor,
                    out_mg: qs.Tensor,
                    scale: f32,
                    plan1: turbonax_qsa.QsaDecodeSplitPlan,
                    bplan: turbonax_qsa.QsaDecodeBatchedSplitPlan,

                    fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try turbonax_qsa.encodeDecodeParts(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .q = self.q, .k = self.k, .v = self.v, .blocks = self.bl, .pacc = self.pacc1, .pml = self.pml1, .scale = self.scale, .plan = self.plan1,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try turbonax_qsa.encodeDecodeMerge(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .pacc = self.pacc1, .pml = self.pml1, .out = self.out, .plan = self.plan1,
                        });
                    }
                    fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try turbonax_qsa.encodeDecodePartsBatched(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .q = self.q, .k = self.k, .v = self.v, .blocks = self.bl, .pacc = self.pacc_b, .pml = self.pml_b, .scale = self.scale, .plan = self.bplan,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try turbonax_qsa.encodeDecodeMergeGate(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .pacc = self.pacc_b, .pml = self.pml_b, .gate_in = self.gate_ones, .out = self.out_mg, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
                        });
                    }
                };
                const tctx: M1Ctx = .{
                    .ctx = &ctx, .q = q, .k = k_cache, .v = v_cache, .bl = blocks,
                    .pacc1 = pacc1, .pml1 = pml1, .pacc_b = pacc_b, .pml_b = pml_b,
                    .out = out_b, .gate_ones = gate_ones_s, .out_mg = out_mg, .scale = scale, .plan1 = plan1, .bplan = bplan,
                };
                const row_name = std.fmt.bufPrint(&name_buf, "qsa_decode_batched_{s}_m{d}_vs_m1", .{ cc.tag, m }) catch "qsa_decode_batched_m1";
                _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row_name, &tctx, M1Ctx.runOld, M1Ctx.runNew, &.{}, .{});
            } else {
                const p0 = kv_base - 1;
                const ns_solo = try turbonax_qsa.planTreeDecSoloSplits(p0, m, m, KB, RATIO, 0);
                const pacc_t = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m), @intCast(ns_solo), @intCast(HD) }, .float32);
                const pml_t = try arena.allocTensor(&.{ @intCast(HQ), @intCast(m), @intCast(ns_solo), 2 }, .float32);
                var hk_act = k_cache;
                hk_act.shape[2] = @intCast(p0);
                var hv_act = v_cache;
                hv_act.shape[2] = @intCast(p0);

                const TreeCtx = struct {
                    ctx: *qs.Context,
                    q: qs.Tensor,
                    nk: qs.Tensor,
                    nv: qs.Tensor,
                    k_cache: qs.Tensor,
                    v_cache: qs.Tensor,
                    hk: qs.Tensor,
                    hv: qs.Tensor,
                    bl: qs.Tensor,
                    anc: qs.Tensor,
                    pacc_t: qs.Tensor,
                    pml_t: qs.Tensor,
                    pacc_b: qs.Tensor,
                    pml_b: qs.Tensor,
                    out: qs.Tensor,
                    gate_ones: qs.Tensor,
                    out_mg: qs.Tensor,
                    scale: f32,
                    m: u32,
                    p0: u32,
                    bplan: turbonax_qsa.QsaDecodeBatchedSplitPlan,

                    fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try turbonax_qsa.encodeTreeDecSoloMultiq(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .qb = self.q, .nkb = self.nk, .nvb = self.nv, .blkb = self.bl, .ancb = self.anc,
                            .hk0 = self.hk, .hv0 = self.hv, .pacc = self.pacc_t, .pml = self.pml_t,
                            .ratio = RATIO, .scale = self.scale, .m_chunk = self.m, .q_len = self.m,
                            .p0 = self.p0, .nb_blk_limit = 0, .nk_len = self.m, .tree_mode = false, .kb = KB,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try turbonax_qsa.encodeSmallSMerge(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .pacc = self.pacc_t, .pml = self.pml_t, .out = self.out,
                        });
                    }
                    fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                        _ = try turbonax_qsa.encodeDecodePartsBatched(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .q = self.q, .k = self.k_cache, .v = self.v_cache, .blocks = self.bl, .pacc = self.pacc_b, .pml = self.pml_b, .scale = self.scale, .plan = self.bplan,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try turbonax_qsa.encodeDecodeMergeGate(self.ctx.dev, &self.ctx.pipelines, enc, .{
                            .pacc = self.pacc_b, .pml = self.pml_b, .gate_in = self.gate_ones, .out = self.out_mg, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
                        });
                    }
                };
                const tctx: TreeCtx = .{
                    .ctx = &ctx, .q = q, .nk = nk, .nv = nv, .k_cache = k_cache, .v_cache = v_cache,
                    .hk = hk_act, .hv = hv_act, .bl = blocks, .anc = ancb,
                    .pacc_t = pacc_t, .pml_t = pml_t, .pacc_b = pacc_b, .pml_b = pml_b,
                    .out = out_b, .gate_ones = gate_ones_s, .out_mg = out_mg, .scale = scale, .m = m, .p0 = p0, .bplan = bplan,
                };
                const row_name = std.fmt.bufPrint(&name_buf, "qsa_decode_batched_{s}_m{d}_vs_tree_solo", .{ cc.tag, m }) catch "qsa_decode_batched_tree";
                _ = try harness.runStandardSpeedRow(alloc, &gate, &ctx, row_name, &tctx, TreeCtx.runOld, TreeCtx.runNew, &.{}, .{});
            }
        }
    }
    try gate.finish(ctx_cases.len * ms.len, "qsa-decode-batched");
    try harness.doneSpeedGate();
    speed_done = true;
}
