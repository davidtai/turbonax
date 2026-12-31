// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP parity and mutant gate for prefill 8,192-block striped QSA score + select + merge
//! (`encodeScoreSelectStriped`, `encodeSelectPackedStrip`, `encodeSelectStripMerge`,
//! `encodeSelectStripMergeCarry`) vs untiled single-pass `encodeScoreI8` + `encodeSelectPacked`.

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");

const TOPK: u32 = turbonax_qsa.SELECT_SPLIT_TOPK;
const STRIP_W: u32 = turbonax_qsa.SELECT_STRIP_WIDTH;
const MAX_SLOTS: u32 = turbonax_qsa.SELECT_STRIP_MAX_SLOTS;
const CARRY_SLOTS: u32 = turbonax_qsa.SELECT_STRIP_CARRY_SLOTS;
const RATIO: u32 = 4;
const SENTINEL: i32 = 2147483647;

const F16_POS_ZERO: u16 = 0x0000;
const F16_NEG_ZERO: u16 = 0x8000;
const F16_NEG_INF: u16 = 0xFC00;
const F16_POS_INF: u16 = 0x7C00;
const F16_QNAN: u16 = 0x7E00;

fn f32ToF16(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn viewAs(base: qs.Tensor, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    var t = try qs.Tensor.initContiguous(base.mtlBuf(), base.byteOffset(), base.hostPtr(), shape, dtype);
    t.owner = base.owner;
    return t;
}

/// Runs striped select + hierarchical merge from a contiguous `[1, rows, nb]` F16 score matrix
/// by slicing each strip `[blk0 .. blk0 + stripe_nb)` into `scores_strip_buf`, then compares
/// bit-for-bit against single-pass `encodeSelectPacked`.
fn checkAdversarialScoresBitExact(
    ctx: *qs.Context,
    arena: *qs.Arena,
    nb: u32,
    rows: u32,
    q_offset: i32,
    fillFn: *const fn (row: usize, dst: []u16) void,
    label: []const u8,
) !void {
    try arena.reset();
    const rows_i: i32 = @intCast(rows);
    const nb_i: i32 = @intCast(nb);
    const scores_full = try arena.allocTensor(&.{ 1, rows_i, nb_i }, .float16);
    const ids_ref = try arena.allocTensor(&.{ 1, rows_i, @intCast(TOPK) }, .int32);
    const ids_strip = try arena.allocTensor(&.{ 1, rows_i, @intCast(TOPK) }, .int32);
    const strip_ids = try arena.allocTensor(&.{ 1, rows_i, @intCast(MAX_SLOTS * TOPK) }, .int32);
    const strip_ords = try arena.allocTensor(&.{ 1, rows_i, @intCast(MAX_SLOTS * TOPK) }, .float16);
    const carry_ids = try arena.allocTensor(&.{ 1, rows_i, @intCast(CARRY_SLOTS * TOPK) }, .int32);
    const carry_ords = try arena.allocTensor(&.{ 1, rows_i, @intCast(CARRY_SLOTS * TOPK) }, .float16);

    const total_strips: u32 = (nb + STRIP_W - 1) / STRIP_W;
    const strip_bufs = try std.testing.allocator.alloc(qs.Tensor, total_strips);
    defer std.testing.allocator.free(strip_bufs);

    const full_s = scores_full.hostSlice(u16).?;
    for (0..rows) |r| {
        fillFn(r, full_s[r * nb .. (r + 1) * nb]);
    }
    for (0..total_strips) |s| {
        const blk0: u32 = @as(u32, @intCast(s)) * STRIP_W;
        const stripe_nb: u32 = @min(STRIP_W, nb - blk0);
        strip_bufs[s] = try arena.allocTensor(&.{ 1, rows_i, @intCast(stripe_nb) }, .float16);
        const dst = strip_bufs[s].hostSlice(u16).?;
        for (0..rows) |r| {
            @memcpy(
                dst[r * stripe_nb .. (r + 1) * stripe_nb],
                full_s[r * nb + blk0 .. r * nb + blk0 + stripe_nb],
            );
        }
    }

    @memset(ids_ref.hostSlice(i32).?, -999);
    @memset(ids_strip.hostSlice(i32).?, -888);
    // Poison strip and carry scratch with valid-looking IDs and near-max ords (0xFFFE) so any
    // stale slot read past `active_strips` or stale carry would immediately win top-512.
    for (strip_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
    @memset(strip_ords.hostSlice(u16).?, 0xFFFE);
    for (carry_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
    @memset(carry_ords.hostSlice(u16).?, 0xFFFE);

    const ref_policy: turbonax_qsa.SelectPackedPolicy = if (nb <= 8192) .f16_t512_k512_d8 else .f16_t512_k512_d11;
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
        .scores = scores_full,
        .ids = ids_ref,
        .q_offset = q_offset,
        .ratio = RATIO,
        .policy = ref_policy,
    });
    enc.memoryBarrierBuffers();

    const num_batches: u32 = (total_strips + MAX_SLOTS - 1) / MAX_SLOTS;
    var batch: u32 = 0;
    while (batch < num_batches) : (batch += 1) {
        const s0 = batch * MAX_SLOTS;
        const batch_n = @min(MAX_SLOTS, total_strips - s0);
        var slot: u32 = 0;
        while (slot < batch_n) : (slot += 1) {
            const s = s0 + slot;
            const blk0 = s * STRIP_W;
            _ = try turbonax_qsa.encodeSelectPackedStrip(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = strip_bufs[s],
                .strip_ids = strip_ids,
                .strip_ords = strip_ords,
                .q_offset = q_offset,
                .ratio = RATIO,
                .blk_off = blk0,
                .slot_idx = slot,
                .num_slots = MAX_SLOTS,
            });
            enc.memoryBarrierBuffers();
        }
        if (num_batches == 1) {
            _ = try turbonax_qsa.encodeSelectStripMerge(ctx.dev, &ctx.pipelines, &enc, .{
                .strip_ids = strip_ids,
                .strip_ords = strip_ords,
                .ids = ids_strip,
                .active_strips = batch_n,
                .in_num_slots = MAX_SLOTS,
            });
            enc.memoryBarrierBuffers();
        } else {
            _ = try turbonax_qsa.encodeSelectStripMergeCarry(ctx.dev, &ctx.pipelines, &enc, .{
                .strip_ids = strip_ids,
                .strip_ords = strip_ords,
                .carry_ids = carry_ids,
                .carry_ords = carry_ords,
                .active_strips = batch_n,
                .in_num_slots = MAX_SLOTS,
                .out_slot = batch,
                .out_num_slots = CARRY_SLOTS,
            });
            enc.memoryBarrierBuffers();
        }
    }
    if (num_batches > 1) {
        _ = try turbonax_qsa.encodeSelectStripMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .strip_ids = carry_ids,
            .strip_ords = carry_ords,
            .ids = ids_strip,
            .active_strips = num_batches,
            .in_num_slots = CARRY_SLOTS,
        });
        enc.memoryBarrierBuffers();
    }
    enc.end();
    _ = try cb.commitAndWait();

    const ref_s = ids_ref.hostSlice(i32).?;
    const cur_s = ids_strip.hostSlice(i32).?;
    for (0..rows) |r| {
        const a = ref_s[r * TOPK .. (r + 1) * TOPK];
        const b = cur_s[r * TOPK .. (r + 1) * TOPK];
        if (!std.mem.eql(i32, a, b)) {
            std.debug.print("[FAIL {s}] row={d} nb={d} q_off={d} first mismatch\n", .{ label, r, nb, q_offset });
            for (0..TOPK) |k| {
                if (a[k] != b[k]) {
                    std.debug.print("  k={d}: ref={d} strip={d}\n", .{ k, a[k], b[k] });
                    break;
                }
            }
            return error.TestExpectedEqual;
        }
    }
}

/// End-to-end `encodeScoreSelectStriped` vs untiled `encodeScoreI8` + `encodeSelectPacked`.
fn checkEndToEndStripedBitExact(
    ctx: *qs.Context,
    arena: *qs.Arena,
    nb: u32,
    q_tot_rows: u32,
    q_row_off: u32,
    rows: u32,
    kv_pos: u32,
    seed: u64,
    label: []const u8,
) !void {
    try arena.reset();
    const rows_i: i32 = @intCast(rows);
    const nb_i: i32 = @intCast(nb);
    const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(q_tot_rows), 128 }, .int8);
    const q_s = try arena.allocTensor(&.{@intCast(4 * q_tot_rows)}, .float32);
    const pool_q = try arena.allocTensor(&.{ 1, nb_i, 128 }, .int8);
    const pool_s = try arena.allocTensor(&.{nb_i}, .float32);
    const scores_ref = try arena.allocTensor(&.{ 1, rows_i, nb_i }, .float16);
    const scores_strip_buf = try arena.allocTensor(&.{ 1, rows_i, @intCast(@min(nb, STRIP_W)) }, .float16);
    const ids_ref = try arena.allocTensor(&.{ 1, rows_i, @intCast(TOPK) }, .int32);
    const ids_strip = try arena.allocTensor(&.{ 1, rows_i, @intCast(TOPK) }, .int32);
    const strip_ids = try arena.allocTensor(&.{ 1, rows_i, @intCast(MAX_SLOTS * TOPK) }, .int32);
    const strip_ords = try arena.allocTensor(&.{ 1, rows_i, @intCast(MAX_SLOTS * TOPK) }, .float16);
    const carry_ids = try arena.allocTensor(&.{ 1, rows_i, @intCast(CARRY_SLOTS * TOPK) }, .int32);
    const carry_ords = try arena.allocTensor(&.{ 1, rows_i, @intCast(CARRY_SLOTS * TOPK) }, .float16);

    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (q_q.hostSlice(i8).?) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
    for (q_s.hostSlice(f32).?) |*v| v.* = 0.004 + 0.02 * rand.float(f32);
    for (pool_q.hostSlice(i8).?, 0..) |*v, idx| {
        const s: u32 = @truncate((idx *% 2654435761) ^ (idx >> 7) ^ @as(usize, @truncate(seed)));
        v.* = @as(i8, @intCast(@as(i32, @intCast(s & 0xFF)) - 128));
    }
    for (pool_s.hostSlice(f32).?, 0..) |*v, idx| {
        v.* = 0.003 + 0.015 * @as(f32, @floatFromInt(idx & 63)) / 63.0;
    }

    @memset(ids_ref.hostSlice(i32).?, -999);
    @memset(ids_strip.hostSlice(i32).?, -888);
    // Poison strip and carry scratch with valid-looking IDs and near-max ords (0xFFFE) so any
    // stale slot read past `active_strips` or stale carry would immediately win top-512.
    for (strip_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
    @memset(strip_ords.hostSlice(u16).?, 0xFFFE);
    for (carry_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
    @memset(carry_ords.hostSlice(u16).?, 0xFFFE);

    const ref_policy: turbonax_qsa.SelectPackedPolicy = if (nb <= 8192) .f16_t512_k512_d8 else .f16_t512_k512_d11;
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
        .q_q = q_q,
        .q_s = q_s,
        .pool_q = pool_q,
        .pool_s = pool_s,
        .out = scores_ref,
        .q_row_off = q_row_off,
        .causal_off = @intCast(kv_pos),
        .causal_ratio = @intCast(RATIO),
    });
    enc.memoryBarrierBuffers();
    _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
        .scores = scores_ref,
        .ids = ids_ref,
        .q_offset = @intCast(kv_pos),
        .ratio = RATIO,
        .policy = ref_policy,
    });
    enc.memoryBarrierBuffers();

    try turbonax_qsa.encodeScoreSelectStriped(ctx.dev, &ctx.pipelines, &enc, .{
        .q_q = q_q,
        .q_s = q_s,
        .pool_q = pool_q,
        .pool_s = pool_s,
        .scores_strip_buf = scores_strip_buf,
        .strip_ids = strip_ids,
        .strip_ords = strip_ords,
        .carry_ids = carry_ids,
        .carry_ords = carry_ords,
        .ids = ids_strip,
        .q_row_off = q_row_off,
        .kv_pos = kv_pos,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const ref_s = ids_ref.hostSlice(i32).?;
    const cur_s = ids_strip.hostSlice(i32).?;
    try std.testing.expectEqualSlices(i32, ref_s, cur_s);
    std.debug.print("[gpu-qsa-strip-select-parity] PASS {s}: nb={d} rows={d} kv_pos={d} (0-ULP bit-exact)\n", .{ label, nb, rows, kv_pos });
}

test "gpu-qsa-strip-select-parity: negative causal_off, all -inf <512, special IEEE/ties, full 8K..256K sweep, and merge-order mutant" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal or !ctx.dev.info.supportsNax()) return error.SkipZigTest;

    // 1. FIRST: negative `causal_off` (strip starting INSIDE a prompt tile) at strip border & carry border.
    {
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();
        // Strip 1 begins at blk0=8192 (tok 32768), tile starts at kv_pos=32000 -> causal_off_strip = -768 < 0!
        // Rows 0..767 have vb_local=0 in strip 1; rows 768..1023 see blocks 8192..8255; partial last strip (nb=8300).
        try checkEndToEndStripedBitExact(&ctx, &arena, 8_300, 1024, 0, 1024, 32_000, 0x1001, "neg-causal-strip1");

        // Carry border: strip 16 begins at blk0=131072 (tok 524288), tile starts at kv_pos=524000 -> causal_off_strip = -288 < 0!
        try checkEndToEndStripedBitExact(&ctx, &arena, 131_104, 128, 0, 128, 524_000, 0x1002, "neg-causal-carry-strip16");
    }

    // 2. FIRST: all -inf row with <512 visible blocks, 0 visible blocks in trailing strips,
    //    all-equal ties, cross-strip/carry threshold ties, NaN, +0/-0, vb_local=0 and vb_local<=512 fast exits.
    {
        var arena = try ctx.createArena(160 * 1024 * 1024);
        defer arena.deinit();

        // 2a. Row with <512 visible blocks (vb_global = 300) and ALL scores == -inf, plus trailing empty strips.
        const fillNegInf = struct {
            fn f(_: usize, dst: []u16) void {
                @memset(dst, F16_NEG_INF);
            }
        }.f;
        try checkAdversarialScoresBitExact(&ctx, &arena, 16_384, 4, 1_199, fillNegInf, "all-neginf-vb300");
        // vb_global == 0 (fast exit vb_local == 0 across all strips -> 512 SENTINELs).
        try checkAdversarialScoresBitExact(&ctx, &arena, 16_384, 2, 0, fillNegInf, "all-neginf-vb0");
        // vb_global == 8192 + 5 (strip 1 has vb_local == 5 <= 512 fast exit) with strip 1 beating strip 0!
        const fillFastExitWin = struct {
            fn f(_: usize, dst: []u16) void {
                @memset(dst, F16_NEG_INF);
                for (8192..@min(dst.len, 8197)) |i| dst[i] = f32ToF16(100.0);
                // Poison future blocks past vb_global (must be causally masked out!).
                for (8197..@min(dst.len, 8210)) |i| dst[i] = F16_POS_INF;
            }
        }.f;
        try checkAdversarialScoresBitExact(&ctx, &arena, 16_384, 1, 8197 * 4 - 1, fillFastExitWin, "vb-local-5-beats-strip0");

        // 2b. Adversarial distribution across 17 strips (nb = 131,073 -> exercises carry[0] + carry[1] + final merge!):
        //     row 0: all -inf; row 1: all equal (+1.0); row 2: cross-strip+carry threshold ties;
        //     row 3: NaN, +Inf, +0.0, -0.0, -Inf across strip & carry borders.
        const fillCarryAdversarial = struct {
            fn f(r: usize, dst: []u16) void {
                switch (r) {
                    0 => @memset(dst, F16_NEG_INF),
                    1 => @memset(dst, f32ToF16(1.0)),
                    2 => {
                        @memset(dst, f32ToF16(-2.0));
                        // 300 strictly greater (+10.0) across strips 0, 15, 16 (last block 131,072!)
                        var k: usize = 0;
                        while (k < 299) : (k += 1) {
                            dst[(k * 437) % (dst.len - 1)] = f32ToF16(10.0);
                        }
                        dst[dst.len - 1] = f32ToF16(10.0); // block 131,072 in carry[1]
                        // 600 tied at +5.0 across strips 0..16 so need_eq = 212 spans strip borders.
                        var t: usize = 0;
                        while (t < 600) : (t += 1) {
                            const idx = (t * 217 + 13) % (dst.len - 1);
                            if (dst[idx] == f32ToF16(-2.0)) dst[idx] = f32ToF16(5.0);
                        }
                    },
                    else => {
                        @memset(dst, F16_NEG_INF);
                        // Mix NaN, +Inf, +0.0, -0.0 across strip 0, strip 15, and strip 16 (carry[1]).
                        for (0..40) |i| dst[i * 19] = F16_QNAN;
                        dst[dst.len - 1] = F16_QNAN;
                        for (0..40) |i| dst[122_880 + i * 23] = F16_POS_INF;
                        for (0..600) |i| {
                            const idx = 8_000 + i * 211;
                            if (idx < dst.len - 1 and dst[idx] == F16_NEG_INF) {
                                dst[idx] = if ((i & 1) == 0) F16_POS_ZERO else F16_NEG_ZERO;
                            }
                        }
                    },
                }
            }
        }.f;
        try checkAdversarialScoresBitExact(&ctx, &arena, 131_073, 4, 131_073 * 4 - 4, fillCarryAdversarial, "carry-adversarial-131073");
        std.debug.print("[gpu-qsa-strip-select-parity] PASS adversarial (all -inf <512, vb=0, vb_local=5, NaN/+0/-0/ties across carry)\n", .{});
    }

    // 3. Full `nb` sweep: 8192, 8193, 16384, 32768, 32769, 131072, 131073, 262144 + short last tile (rows=37, q_row_off=19).
    {
        var arena = try ctx.createArena(160 * 1024 * 1024);
        defer arena.deinit();

        const cases = [_]struct { nb: u32, q_tot: u32, q_off: u32, rows: u32, seed: u64, name: []const u8 }{
            .{ .nb = 8_192, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2001, .name = "nb8192" },
            .{ .nb = 8_193, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2002, .name = "nb8193-partial" },
            .{ .nb = 16_384, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2003, .name = "nb16384" },
            .{ .nb = 32_768, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2004, .name = "nb32768" },
            .{ .nb = 32_769, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2005, .name = "nb32769-partial" },
            .{ .nb = 131_072, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2006, .name = "nb131072" },
            .{ .nb = 131_073, .q_tot = 56, .q_off = 19, .rows = 37, .seed = 0x2007, .name = "nb131073-carry-short-tile" },
            .{ .nb = 262_144, .q_tot = 64, .q_off = 0, .rows = 64, .seed = 0x2008, .name = "nb262144-1m-32strips" },
        };
        for (cases) |c| {
            const kv_pos: u32 = c.nb * RATIO - c.rows;
            try checkEndToEndStripedBitExact(&ctx, &arena, c.nb, c.q_tot, c.q_off, c.rows, kv_pos, c.seed, c.name);
        }
    }

    // 3b. Served 2,048-row tile height across carry border (`nb = 131,104`, 17 strips, `kv_pos = 524,000`,
    //     negative causal_off on strip 16, stale-poisoned strip/carry scratch) vs 128-row tiled single-pass.
    {
        var arena = try ctx.createArena(256 * 1024 * 1024);
        defer arena.deinit();
        const nb: u32 = 131_104;
        const rows: u32 = 2048;
        const kv_pos: u32 = 524_000;
        const tile_rows: u32 = 128;
        const q_q = try arena.allocTensor(&.{ 1, 4, @intCast(rows), 128 }, .int8);
        const q_s = try arena.allocTensor(&.{@intCast(4 * rows)}, .float32);
        const pool_q = try arena.allocTensor(&.{ 1, @intCast(nb), 128 }, .int8);
        const pool_s = try arena.allocTensor(&.{@intCast(nb)}, .float32);
        const scores_tile = try arena.allocTensor(&.{ 1, @intCast(tile_rows), @intCast(nb) }, .float16);
        const scores_strip_buf = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(STRIP_W) }, .float16);
        const ids_ref = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(TOPK) }, .int32);
        const ids_strip = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(TOPK) }, .int32);
        const strip_ids = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(MAX_SLOTS * TOPK) }, .int32);
        const strip_ords = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(MAX_SLOTS * TOPK) }, .float16);
        const carry_ids = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(CARRY_SLOTS * TOPK) }, .int32);
        const carry_ords = try arena.allocTensor(&.{ 1, @intCast(rows), @intCast(CARRY_SLOTS * TOPK) }, .float16);

        var prng = std.Random.DefaultPrng.init(0x2048);
        const rand = prng.random();
        for (q_q.hostSlice(i8).?) |*v| v.* = rand.intRangeAtMost(i8, -127, 127);
        for (q_s.hostSlice(f32).?) |*v| v.* = 0.004 + 0.02 * rand.float(f32);
        for (pool_q.hostSlice(i8).?, 0..) |*v, idx| {
            const s: u32 = @truncate((idx *% 2654435761) ^ (idx >> 7) ^ 0x2048);
            v.* = @as(i8, @intCast(@as(i32, @intCast(s & 0xFF)) - 128));
        }
        for (pool_s.hostSlice(f32).?, 0..) |*v, idx| {
            v.* = 0.003 + 0.015 * @as(f32, @floatFromInt(idx & 63)) / 63.0;
        }
        @memset(ids_ref.hostSlice(i32).?, -999);
        @memset(ids_strip.hostSlice(i32).?, -888);
        for (strip_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
        @memset(strip_ords.hostSlice(u16).?, 0xFFFE);
        for (carry_ids.hostSlice(i32).?, 0..) |*v, idx| v.* = @intCast(idx % nb);
        @memset(carry_ords.hostSlice(u16).?, 0xFFFE);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        var r0: u32 = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const adv = try ids_ref.advanceBytes(@as(usize, r0) * TOPK * @sizeOf(i32));
            var ids_t = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ 1, @intCast(tile_rows), @intCast(TOPK) }, .int32);
            ids_t.owner = ids_ref.owner;
            _ = try turbonax_qsa.encodeScoreI8(ctx.dev, &ctx.pipelines, &enc, .{
                .q_q = q_q,
                .q_s = q_s,
                .pool_q = pool_q,
                .pool_s = pool_s,
                .out = scores_tile,
                .q_row_off = r0,
                .causal_off = @intCast(kv_pos + r0),
                .causal_ratio = @intCast(RATIO),
            });
            enc.memoryBarrierBuffers();
            _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = scores_tile,
                .ids = ids_t,
                .q_offset = @intCast(kv_pos + r0),
                .ratio = RATIO,
                .policy = .f16_t512_k512_d11,
            });
            enc.memoryBarrierBuffers();
        }
        try turbonax_qsa.encodeScoreSelectStriped(ctx.dev, &ctx.pipelines, &enc, .{
            .q_q = q_q,
            .q_s = q_s,
            .pool_q = pool_q,
            .pool_s = pool_s,
            .scores_strip_buf = scores_strip_buf,
            .strip_ids = strip_ids,
            .strip_ords = strip_ords,
            .carry_ids = carry_ids,
            .carry_ords = carry_ords,
            .ids = ids_strip,
            .q_row_off = 0,
            .kv_pos = kv_pos,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, ids_ref.hostSlice(i32).?, ids_strip.hostSlice(i32).?);
        std.debug.print("[gpu-qsa-strip-select-parity] PASS rows2048-carry-poisoned: nb={d} rows={d} kv_pos={d} (0-ULP bit-exact)\n", .{ nb, rows, kv_pos });
    }

    // 4. Live planted merge-order mutant: reverses strip order (`strip_idx` reversed -> breaks lowest-ID tie-break).
    {
        const orig_src = turbonax_qsa.SELECT_STRIP_MERGE_BUNDLE.msl_source orelse return error.MissingMslSource;
        const needle = "const uint base_t = tid * ITEMS_PER_THR;";
        const replacement = "const uint base_t = (tid ^ 64u) * ITEMS_PER_THR;";
        try std.testing.expect(std.mem.indexOf(u8, orig_src, needle) != null);
        const mut_src = try std.mem.replaceOwned(u8, alloc, orig_src, needle, replacement);
        defer alloc.free(mut_src);

        var mut_cache = qs.PipelineCache.init(alloc);
        defer mut_cache.deinit();
        const mut_pso = try mut_cache.getOrCompileLangFc(
            ctx.dev,
            .msl,
            mut_src,
            turbonax_qsa.SELECT_STRIP_MERGE_BUNDLE.fn_name_z,
            turbonax_qsa.SELECT_STRIP_MERGE_BUNDLE.math_mode,
            &.none,
        );

        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        // 2 strips of all-equal ord (0x3C00 = 1.0): strip 0 has IDs 0..511, strip 1 has IDs 8192..8703.
        // Correct merge outputs 0..511; mutant swaps strip 0 & 1 for even/odd strips -> skips 0..511 or reorders!
        const strip_ids = try arena.allocTensor(&.{ 1, 1, @intCast(MAX_SLOTS * TOPK) }, .int32);
        const strip_ords = try arena.allocTensor(&.{ 1, 1, @intCast(MAX_SLOTS * TOPK) }, .float16);
        const ids_good = try arena.allocTensor(&.{ 1, 1, @intCast(TOPK) }, .int32);
        const ids_mut = try arena.allocTensor(&.{ 1, 1, @intCast(TOPK) }, .int32);
        @memset(strip_ids.hostSlice(i32).?, SENTINEL);
        @memset(strip_ords.hostSlice(u16).?, 0);
        const sids = strip_ids.hostSlice(i32).?;
        const sords = strip_ords.hostSlice(u16).?;
        for (0..TOPK) |k| {
            sids[k] = @intCast(k);
            sords[k] = 0xBC00; // canonical ord_f16(+1.0)
            sids[TOPK + k] = @intCast(STRIP_W + k);
            sords[TOPK + k] = 0xBC00;
        }

        const root = turbonax_qsa.graphs.graph_qsa_select_strip_merge_f16_g16_t1024_k512_d8.single;
        const p: turbonax_qsa.graphs.SelectStripMergeParams = .{ .seq_len = 1, .active_strips = 2, .in_num_slots = MAX_SLOTS };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeSelectStripMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .strip_ids = strip_ids,
            .strip_ords = strip_ords,
            .ids = ids_good,
            .active_strips = 2,
            .in_num_slots = MAX_SLOTS,
        });
        const tkt = qs.op_contract.mintTestTicket();
        try enc.bindPipeline(tkt, mut_pso);
        try enc.setTensorReadOnly(strip_ids, comptime turbonax_qsa.prep.bufSlot(root, "strip_ids"));
        try enc.setTensorReadOnly(strip_ords, comptime turbonax_qsa.prep.bufSlot(root, "strip_ords"));
        try enc.setTensor(ids_mut, comptime turbonax_qsa.prep.bufSlot(root, "ids"));
        try enc.setValue(turbonax_qsa.graphs.SelectStripMergeParams, &p, comptime turbonax_qsa.prep.paramsSlot(root));
        try enc.launchThreadgroups(tkt, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Good merge MUST select 0..511; mutant MUST diverge!
        for (0..TOPK) |k| {
            try std.testing.expectEqual(@as(i32, @intCast(k)), ids_good.hostSlice(i32).?[k]);
        }
        try std.testing.expect(!std.mem.eql(i32, ids_good.hostSlice(i32).?, ids_mut.hostSlice(i32).?));
        std.debug.print("[gpu-qsa-strip-select-parity] PASS planted merge-order mutant caught (good[0]={d} vs mut[0]={d})\n", .{
            ids_good.hostSlice(i32).?[0],
            ids_mut.hostSlice(i32).?[0],
        });
    }
}
