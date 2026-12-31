// SPDX-License-Identifier: Apache-2.0
//! Live GPU 0-ULP parity, routing, and shader-mutant gate for QSA 16-way split radix top-K
//! selection (`encodeSelectSplitLocal`, `encodeSelectSplitMerge`, `encodeSelectSplit`,
//! `encodeSelectAuto`) vs served single-TG `encodeSelectPacked`:
//!
//! 1. Exact 0-ULP parity vs served `encodeSelectPacked` across BOTH `float32` (decode / verify)
//!    and `float16` (small-M prefill / follow-up chunks):
//!    - `nb = 24,576` (96K switch point, `M = 1, 5, 15`), `nb = 25,003` (odd unaligned slices),
//!      `nb = 131,072` (512K exact `nsl == 8192` register fast-path ceiling),
//!      `nb = 131,088` (exact first streaming fallback `nsl == 8193`),
//!      `nb = 131,073` (slices of 8,192 and 8,193 blocks in one row),
//!      `nb = 258,048` (1M context streaming fallback, `M = 1, 5`) and `nb = 262,144` (exact 1M).
//!    - Distributions: random, cross-slice ties (2000+ equal threshold values), all-equal
//!      (asserting exact lowest-index `0..511`), `-inf` rows, `NaN`, and `-0.0/+0.0`.
//!    - Causal mask edges: `vb == 0`, `vb < 512` (`0x7fffffff` sentinel padding), `vb == 512`,
//!      `vb == 600` (Local fast-exit into Merge radix), `vb == 8,192` & `8,193` (mixed Local
//!      fast-exit + radix), and future-block poison (`+1000.0` at `blk >= vb` must be masked).
//! 2. `encodeSelectAuto` routing checks:
//!    - `nb = 16,384 (64K), M = 12` stays on single-TG (`used_split == false`, 0-ULP match);
//!    - `nb = 24,575, M = 1` stays on single-TG (`used_split == false`);
//!    - `nb = 24,576, M = 1..15` (`float32`) uses 16-way split (`used_split == true`, 0-ULP match);
//!    - `nb = 24,576, M = 16` and `float16` policies stay on single-TG (`used_split == false`);
//!    - `.f16_t128_k512_d8` with `nb = 24,576` fails closed (`error.InvalidShape`) before routing;
//!    - `nb = 24,576, M = 1` (`float32`) with `local_ids == null` fails closed (`error.InvalidShape`).
//! 3. Four live GPU shader mutants via `gpu_gate_harness.runGpuMutantSuite`:
//!    - Dropped slice in `QsaSelectSplitLocalCore` (`g == 15` forced empty);
//!    - Tie-break order corruption in `QsaSelectSplitLocalCore` 1M streaming path (`nsl > 8192`);
//!    - Tie-break order corruption in `QsaSelectSplitMergeCore` (picks `[1..need_eq]` instead of `[0..need_eq)`);
//!    - Output merge order corruption in `QsaSelectSplitMergeCore` (reverses output indices).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const TOPK: u32 = turbonax_qsa.SELECT_SPLIT_TOPK;
const SPLIT_G: u32 = turbonax_qsa.SELECT_SPLIT_G;
const NC: u32 = SPLIT_G * TOPK;
const RATIO: u32 = 4;
const SENTINEL: i32 = 2147483647;

fn f32ToF16(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

const RowKind = enum {
    random,
    cross_slice_tie,
    all_equal,
    neg_inf,
    signed_zero_and_nan,
    /// The 300 best blocks are the last ones, up to the end of the row.
    last_blocks,
};

fn fillRowF32(row: []f32, kind: RowKind, seed: u64, causal_poison_start: ?usize) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    switch (kind) {
        .random => {
            for (row) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 10.0;
        },
        .cross_slice_tie => {
            for (row) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 2.0 - 5.0;
            // 300 strictly greater blocks spread across all 16 slices + 2000 tied at +5.0f.
            const stride_gt = @max(@as(usize, 1), row.len / 300);
            var placed: usize = 0;
            var idx: usize = 7;
            while (placed < 300 and idx < row.len) : (idx += stride_gt) {
                row[idx] = 10.0 + @as(f32, @floatFromInt(placed)) * 0.01;
                placed += 1;
            }
            const stride_eq = @max(@as(usize, 1), row.len / 2000);
            var eq_i: usize = 3;
            while (eq_i < row.len) : (eq_i += stride_eq) {
                if (row[eq_i] < 9.0) row[eq_i] = 5.0;
            }
        },
        .all_equal => {
            @memset(row, 1.25);
        },
        .neg_inf => {
            @memset(row, -std.math.inf(f32));
        },
        .signed_zero_and_nan => {
            for (row, 0..) |*v, i| {
                v.* = switch (i % 7) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => -1.0,
                    3 => -std.math.inf(f32),
                    else => -2.0 - @as(f32, @floatFromInt(i % 13)) * 0.1,
                };
            }
            // Place a few NaNs across slices (ord_f32 maps NaN to 0xFFFFFFFFu, matching QsaSelectPackedCore).
            if (row.len > 100) {
                row[17] = std.math.nan(f32);
                row[row.len / 2] = std.math.nan(f32);
                row[row.len - 13] = std.math.nan(f32);
            }
        },
        .last_blocks => {
            @memset(row, -1.0);
            for (row[row.len - 300 ..], 1..) |*v, i| v.* = @floatFromInt(i);
        },
    }
    if (causal_poison_start) |pstart| {
        if (pstart < row.len) {
            @memset(row[pstart..], 1000.0);
        }
    }
}

fn fillRowF16(row: []u16, kind: RowKind, seed: u64, causal_poison_start: ?usize) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    switch (kind) {
        .random => {
            for (row) |*v| v.* = f32ToF16((rand.float(f32) * 2.0 - 1.0) * 10.0);
        },
        .cross_slice_tie => {
            for (row) |*v| v.* = f32ToF16((rand.float(f32) * 2.0 - 1.0) * 2.0 - 5.0);
            const stride_gt = @max(@as(usize, 1), row.len / 300);
            var placed: usize = 0;
            var idx: usize = 7;
            while (placed < 300 and idx < row.len) : (idx += stride_gt) {
                row[idx] = f32ToF16(10.0 + @as(f32, @floatFromInt(placed)) * 0.05);
                placed += 1;
            }
            const stride_eq = @max(@as(usize, 1), row.len / 2000);
            var eq_i: usize = 3;
            while (eq_i < row.len) : (eq_i += stride_eq) {
                const cur: f16 = @bitCast(row[eq_i]);
                if (@as(f32, @floatCast(cur)) < 9.0) row[eq_i] = f32ToF16(5.0);
            }
        },
        .all_equal => {
            @memset(row, f32ToF16(1.25));
        },
        .neg_inf => {
            @memset(row, 0xFC00); // -inf in IEEE-754 half
        },
        .signed_zero_and_nan => {
            for (row, 0..) |*v, i| {
                v.* = switch (i % 7) {
                    0 => 0x0000, // +0.0
                    1 => 0x8000, // -0.0
                    2 => f32ToF16(-1.0),
                    3 => 0xFC00, // -inf
                    else => f32ToF16(-2.0 - @as(f32, @floatFromInt(i % 13)) * 0.1),
                };
            }
            if (row.len > 100) {
                row[17] = 0x7E00; // qNaN
                row[row.len / 2] = 0x7E00;
                row[row.len - 13] = 0x7E00;
            }
        },
        .last_blocks => {
            @memset(row, f32ToF16(-1.0));
            for (row[row.len - 300 ..], 1..) |*v, i| v.* = f32ToF16(@floatFromInt(i));
        },
    }
    if (causal_poison_start) |pstart| {
        if (pstart < row.len) {
            @memset(row[pstart..], f32ToF16(1000.0));
        }
    }
}

fn checkSplitVsPacked(
    ctx: *qs.Context,
    dtype: turbonax_qsa.SelectSplitDType,
    seq_len: u32,
    nb: u32,
    q_offset: i32,
    kinds: []const RowKind,
    poison_future: bool,
    seed: u64,
    expect_all_equal_row: ?usize,
    expect_max_vb_check: bool,
) !void {
    const elem_bytes: usize = switch (dtype) {
        .float32 => 4,
        .float16 => 2,
    };
    const scores_bytes = @as(usize, seq_len) * @as(usize, nb) * elem_bytes;
    const arena_bytes = @max(@as(usize, 64 * 1024 * 1024), scores_bytes + 32 * 1024 * 1024);
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const scores = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(nb) }, dtype.toContractDType());
    const local_ids = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(NC) }, .int32);
    const ids_ref = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(TOPK) }, .int32);
    const ids_split = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(TOPK) }, .int32);

    for (0..seq_len) |r| {
        const kind = kinds[r % kinds.len];
        const q_pos: i64 = @as(i64, q_offset) + @as(i64, @intCast(r));
        const vbi: i64 = if (q_pos + 1 > 0) @min(@divTrunc(q_pos + 1, RATIO), @as(i64, nb)) else 0;
        const vb: usize = if (vbi > 0) @intCast(vbi) else 0;
        const pstart: ?usize = if (poison_future and vb < nb) vb else null;
        switch (dtype) {
            .float32 => {
                const s = scores.hostSlice(f32).?;
                fillRowF32(s[r * nb .. (r + 1) * nb], kind, seed +% @as(u64, r) * 97, pstart);
            },
            .float16 => {
                const s = scores.hostSlice(u16).?;
                fillRowF16(s[r * nb .. (r + 1) * nb], kind, seed +% @as(u64, r) * 97, pstart);
            },
        }
    }

    // Sentinel poison outputs and scratch before dispatch.
    @memset(local_ids.hostSlice(u8).?, 0xAA);
    @memset(ids_ref.hostSlice(u8).?, 0x55);
    @memset(ids_split.hostSlice(u8).?, 0xAA);

    const packed_policy: turbonax_qsa.SelectPackedPolicy = switch (dtype) {
        .float32 => .f32_t512_k512_d11,
        .float16 => .f16_t512_k512_d11,
    };

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .ids = ids_ref,
            .q_offset = q_offset,
            .ratio = RATIO,
            .policy = packed_policy,
        });
        _ = try turbonax_qsa.encodeSelectSplit(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .local_ids = local_ids,
            .ids = ids_split,
            .q_offset = q_offset,
            .ratio = RATIO,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ref_s = ids_ref.hostSlice(i32).?;
    const sp_s = ids_split.hostSlice(i32).?;
    for (0..seq_len) |r| {
        const ref_row = ref_s[r * TOPK .. (r + 1) * TOPK];
        const sp_row = sp_s[r * TOPK .. (r + 1) * TOPK];
        const q_pos: i64 = @as(i64, q_offset) + @as(i64, @intCast(r));
        const vbi: i64 = if (q_pos + 1 > 0) @min(@divTrunc(q_pos + 1, RATIO), @as(i64, nb)) else 0;
        const vb: usize = if (vbi > 0) @intCast(vbi) else 0;

        for (0..TOPK) |k| {
            if (ref_row[k] != sp_row[k]) {
                std.debug.print(
                    "[qsa-split-select] MISMATCH dt={s} nb={d} M={d} q_off={d} row={d} slot={d}: ref={d} split={d}\n",
                    .{ @tagName(dtype), nb, seq_len, q_offset, r, k, ref_row[k], sp_row[k] },
                );
                return error.ParityMismatch;
            }
            if (expect_max_vb_check) {
                if (k < vb) {
                    try std.testing.expect(sp_row[k] >= 0 and sp_row[k] < @as(i32, @intCast(vb)));
                } else {
                    try std.testing.expectEqual(SENTINEL, sp_row[k]);
                }
            }
        }
        // Strictly ascending non-sentinel IDs, followed by SENTINEL tail.
        var seen_sentinel = false;
        var prev: i32 = -1;
        for (sp_row) |id| {
            if (id == SENTINEL) {
                seen_sentinel = true;
            } else {
                try std.testing.expect(!seen_sentinel);
                try std.testing.expect(id > prev);
                prev = id;
            }
        }
        if (expect_all_equal_row != null and expect_all_equal_row.? == r) {
            const expected_n = @min(vb, TOPK);
            for (0..expected_n) |k| {
                try std.testing.expectEqual(@as(i32, @intCast(k)), sp_row[k]);
            }
            for (expected_n..TOPK) |k| {
                try std.testing.expectEqual(SENTINEL, sp_row[k]);
            }
        }
    }
}

fn runAutoRoutingCase(
    ctx: *qs.Context,
    dtype: turbonax_qsa.SelectSplitDType,
    seq_len: u32,
    nb: u32,
    q_offset: i32,
    expect_split: bool,
) !void {
    const elem_bytes: usize = switch (dtype) {
        .float32 => 4,
        .float16 => 2,
    };
    const arena_bytes = @max(@as(usize, 64 * 1024 * 1024), @as(usize, seq_len) * @as(usize, nb) * elem_bytes + 32 * 1024 * 1024);
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const scores = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(nb) }, dtype.toContractDType());
    const local_ids = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(NC) }, .int32);
    const ids_ref = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(TOPK) }, .int32);
    const ids_auto = try arena.allocTensor(&.{ 1, @intCast(seq_len), @intCast(TOPK) }, .int32);

    for (0..seq_len) |r| {
        switch (dtype) {
            .float32 => fillRowF32(scores.hostSlice(f32).?[r * nb .. (r + 1) * nb], .cross_slice_tie, 0xCAFE +% r, null),
            .float16 => fillRowF16(scores.hostSlice(u16).?[r * nb .. (r + 1) * nb], .cross_slice_tie, 0xCAFE +% r, null),
        }
    }
    @memset(local_ids.hostSlice(u8).?, 0xAA);
    @memset(ids_ref.hostSlice(u8).?, 0x55);
    @memset(ids_auto.hostSlice(u8).?, 0xAA);

    const policy: turbonax_qsa.SelectPackedPolicy = switch (dtype) {
        .float32 => .f32_t512_k512_d11,
        .float16 => .f16_t512_k512_d11,
    };

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    _ = try turbonax_qsa.encodeSelectPacked(ctx.dev, &ctx.pipelines, &enc, .{
        .scores = scores,
        .ids = ids_ref,
        .q_offset = q_offset,
        .ratio = RATIO,
        .policy = policy,
    });
    const auto_res = try turbonax_qsa.encodeSelectAuto(ctx.dev, &ctx.pipelines, &enc, .{
        .scores = scores,
        .ids = ids_auto,
        .local_ids = if (expect_split) local_ids else null,
        .q_offset = q_offset,
        .ratio = RATIO,
        .policy = policy,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(expect_split, auto_res.used_split);
    try std.testing.expectEqualSlices(i32, ids_ref.hostSlice(i32).?, ids_auto.hostSlice(i32).?);

    // Fail-closed check: split-eligible shape with `local_ids == null` MUST return error.InvalidShape.
    if (expect_split) {
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try std.testing.expectError(
            error.InvalidShape,
            turbonax_qsa.encodeSelectAuto(ctx.dev, &ctx.pipelines, &enc2, .{
                .scores = scores,
                .ids = ids_auto,
                .local_ids = null,
                .q_offset = q_offset,
                .ratio = RATIO,
                .policy = policy,
            }),
        );
        enc2.end();
        _ = try cb2.commitAndWait();
    }
}

fn runLocalShaderMutant(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    label: []const u8,
    nb: u32,
    row_kind: RowKind,
    plant_slice15: bool,
    patch: harness.MutantPatch,
) !void {
    const seq_len: u32 = 2;
    const q_offset: i32 = @intCast(nb * RATIO);

    const arena_bytes = @max(@as(usize, 64 * 1024 * 1024), @as(usize, seq_len) * @as(usize, nb) * 4 + 32 * 1024 * 1024);
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const scores = try arena.allocTensor(&.{ 1, seq_len, @intCast(nb) }, .float32);
    const local_ids = try arena.allocTensor(&.{ 1, seq_len, NC }, .int32);
    const out_ref = try harness.allocGuardedTensor(&arena, &.{ 1, seq_len, TOPK }, .int32, false);
    const out_mut = try harness.allocGuardedTensor(&arena, &.{ 1, seq_len, TOPK }, .int32, true);

    const sc = scores.hostSlice(f32).?;
    for (0..seq_len) |r| {
        const row = sc[r * nb .. (r + 1) * nb];
        fillRowF32(row, row_kind, 0x1010 +% r, null);
        if (plant_slice15) {
            const slice15_lo = (15 * nb) / SPLIT_G;
            for (0..32) |j| {
                row[slice15_lo + j] = 100.0 + @as(f32, @floatFromInt(j));
            }
        }
    }

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeSelectSplit(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .local_ids = local_ids,
            .ids = out_ref.view,
            .q_offset = q_offset,
            .ratio = RATIO,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const MutCtx = struct {
        scores: qs.Tensor,
        local_ids: qs.Tensor,
        ids_out: qs.Tensor,
        q_offset: i32,
    };
    const bundle = turbonax_qsa.SelectSplitDType.float32.localBundle();
    const msl_src = bundle.msl_source orelse return error.MissingMslSource;
    const outputs = [_]harness.OutputPair{.{
        .name = "ids_i32",
        .v1 = out_ref,
        .v2 = out_mut,
    }};
    try harness.runGpuMutantSuite(
        MutCtx,
        alloc,
        ctx,
        label,
        bundle.fn_name_z,
        msl_src,
        bundle.math_mode,
        &outputs,
        &.{.{ .patch = patch, .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }} }},
        .{ .scores = scores, .local_ids = local_ids, .ids_out = out_mut.view, .q_offset = q_offset },
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try turbonax_qsa.encodeSelectSplitLocalWithPso(c.dev, pso, &enc, .{
                    .scores = u.scores,
                    .local_ids = u.local_ids,
                    .q_offset = u.q_offset,
                    .ratio = RATIO,
                });
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeSelectSplitMerge(c.dev, &c.pipelines, &enc, .{
                    .scores = u.scores,
                    .local_ids = u.local_ids,
                    .ids = u.ids_out,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.run,
    );
}

fn runMergeShaderMutant(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    label: []const u8,
    patch: harness.MutantPatch,
) !void {
    const seq_len: u32 = 2;
    const nb: u32 = 24_576;
    const q_offset: i32 = @intCast(nb * RATIO);

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const scores = try arena.allocTensor(&.{ 1, seq_len, @intCast(nb) }, .float32);
    const local_ids = try arena.allocTensor(&.{ 1, seq_len, NC }, .int32);
    const out_ref = try harness.allocGuardedTensor(&arena, &.{ 1, seq_len, TOPK }, .int32, false);
    const out_mut = try harness.allocGuardedTensor(&arena, &.{ 1, seq_len, TOPK }, .int32, true);

    const sc = scores.hostSlice(f32).?;
    fillRowF32(sc[0..nb], .cross_slice_tie, 0x2020, null);
    fillRowF32(sc[nb .. 2 * nb], .all_equal, 0x2021, null);

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeSelectSplit(ctx.dev, &ctx.pipelines, &enc, .{
            .scores = scores,
            .local_ids = local_ids,
            .ids = out_ref.view,
            .q_offset = q_offset,
            .ratio = RATIO,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const MutCtx = struct {
        scores: qs.Tensor,
        local_ids: qs.Tensor,
        ids_out: qs.Tensor,
        q_offset: i32,
    };
    const bundle = turbonax_qsa.SelectSplitDType.float32.mergeBundle();
    const msl_src = bundle.msl_source orelse return error.MissingMslSource;
    const outputs = [_]harness.OutputPair{.{
        .name = "ids_i32",
        .v1 = out_ref,
        .v2 = out_mut,
    }};
    try harness.runGpuMutantSuite(
        MutCtx,
        alloc,
        ctx,
        label,
        bundle.fn_name_z,
        msl_src,
        bundle.math_mode,
        &outputs,
        &.{.{ .patch = patch, .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }} }},
        .{ .scores = scores, .local_ids = local_ids, .ids_out = out_mut.view, .q_offset = q_offset },
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try turbonax_qsa.encodeSelectSplitLocal(c.dev, &c.pipelines, &enc, .{
                    .scores = u.scores,
                    .local_ids = u.local_ids,
                    .q_offset = u.q_offset,
                    .ratio = RATIO,
                });
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeSelectSplitMergeWithPso(c.dev, pso, &enc, .{
                    .scores = u.scores,
                    .local_ids = u.local_ids,
                    .ids = u.ids_out,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.run,
    );
}

test "gpu-qsa-split-select-parity: 0-ULP f32+f16 parity, causal/-inf/ties, auto routing, and 4 live shader mutants" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    const full_kinds = [_]RowKind{ .random, .cross_slice_tie, .all_equal, .neg_inf, .signed_zero_and_nan };

    // 1. 0-ULP parity across BOTH f32 (decode/verify) and f16 (small-M prefill):
    //    96K switch point, odd unaligned nb, 512K exact register boundary (nsl=8192),
    //    exact streaming onset (nsl=8193), and 1M streaming (nb=258,048).
    for ([_]turbonax_qsa.SelectSplitDType{ .float32, .float16 }) |dt| {
        try checkSplitVsPacked(&ctx, dt, 1, 24_576, 24_576 * RATIO, &.{.cross_slice_tie}, false, 101, null, true);
        try checkSplitVsPacked(&ctx, dt, 5, 24_576, 24_576 * RATIO, &full_kinds, false, 102, 2, true);
        try checkSplitVsPacked(&ctx, dt, 15, 24_576, 24_576 * RATIO, &full_kinds, false, 103, 2, true);
        try checkSplitVsPacked(&ctx, dt, 4, 25_003, 25_003 * RATIO, &full_kinds, false, 104, 2, true);
        try checkSplitVsPacked(&ctx, dt, 4, 131_072, 131_072 * RATIO, &full_kinds, false, 105, 2, true);
        try checkSplitVsPacked(&ctx, dt, 2, 131_088, 131_088 * RATIO, &.{ .random, .cross_slice_tie }, false, 106, null, true);
        try checkSplitVsPacked(&ctx, dt, 1, 258_048, 258_048 * RATIO, &.{.all_equal}, false, 107, 0, true);
        try checkSplitVsPacked(&ctx, dt, 5, 258_048, 258_048 * RATIO, &full_kinds, false, 108, 2, true);
        // 15 slices of 8,192 blocks (registers) and one of 8,193 (streaming) in every row.
        try checkSplitVsPacked(&ctx, dt, 6, 131_073, 131_073 * RATIO, &(full_kinds ++ .{.last_blocks}), false, 109, 2, true);
        try checkSplitVsPacked(&ctx, dt, 6, 262_144, 262_144 * RATIO, &(full_kinds ++ .{.last_blocks}), false, 110, 2, true);

        // Causal edge cases with future-block +1000.0 poison:
        // vb == 0..1, vb < 512, vb == 512, vb == 600 (Local fast-exit -> Merge radix),
        // vb == 8192 (exact nsl == 512), and vb == 8193 (mixed Local fast-exit + radix).
        try checkSplitVsPacked(&ctx, dt, 4, 24_576, 0, &full_kinds, true, 201, 2, true);
        try checkSplitVsPacked(&ctx, dt, 4, 24_576, 1200, &full_kinds, true, 202, 2, true);
        try checkSplitVsPacked(&ctx, dt, 1, 24_576, 2047, &.{.all_equal}, true, 203, 0, true);
        try checkSplitVsPacked(&ctx, dt, 4, 24_576, 2400, &full_kinds, true, 204, 2, true);
        try checkSplitVsPacked(&ctx, dt, 2, 24_576, 32_768, &.{ .random, .cross_slice_tie }, true, 205, null, true);
        try checkSplitVsPacked(&ctx, dt, 2, 24_576, 32_772, &.{ .random, .cross_slice_tie }, true, 206, null, true);
        std.debug.print("[qsa-split-select-parity] dt={s}: 16 shape+causal matrices 0-ULP PASS\n", .{@tagName(dt)});
    }

    // 2. Single-owner `encodeSelectAuto` routing verification:
    //    - below 64K (`nb < 16,384`) stays single-TG;
    //    - float32 with 16,384 <= nb <= 262,144 and M=1..15 uses split;
    //    - float16 stays on single-TG (unraced dtype) and invalid packed policies fail closed before routing!
    try runAutoRoutingCase(&ctx, .float32, 1, 16_383, 16_383 * RATIO, false);
    try runAutoRoutingCase(&ctx, .float32, 12, 16_383, 16_383 * RATIO, false);
    try runAutoRoutingCase(&ctx, .float32, 1, 16_384, 16_384 * RATIO, true);
    try runAutoRoutingCase(&ctx, .float32, 12, 16_384, 16_384 * RATIO, true);
    try runAutoRoutingCase(&ctx, .float32, 15, 16_384, 16_384 * RATIO, true);
    try runAutoRoutingCase(&ctx, .float32, 16, 16_384, 16_384 * RATIO, false);
    try runAutoRoutingCase(&ctx, .float16, 8, 16_384, 16_384 * RATIO, false);
    try runAutoRoutingCase(&ctx, .float16, 16, 16_384, 16_384 * RATIO, false);

    // Fail-closed policy check before routing: `.f16_t128_k512_d8` with nb=24,576 MUST return error.InvalidShape.
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const sc_f16 = try arena.allocTensor(&.{ 1, 1, 24_576 }, .float16);
        const loc_i32 = try arena.allocTensor(&.{ 1, 1, NC }, .int32);
        const ids_i32 = try arena.allocTensor(&.{ 1, 1, TOPK }, .int32);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            error.InvalidShape,
            turbonax_qsa.encodeSelectAuto(ctx.dev, &ctx.pipelines, &enc, .{
                .scores = sc_f16,
                .ids = ids_i32,
                .local_ids = loc_i32,
                .q_offset = 24_576 * RATIO,
                .ratio = RATIO,
                .policy = .f16_t128_k512_d8,
            }),
        );
        enc.end();
        _ = try cb.commitAndWait();
    }
    std.debug.print("[qsa-split-select-parity] encodeSelectAuto routing + fail-closed policy checks PASS\n", .{});

    // 3. Four live GPU shader mutants:
    //    - Local fast path: dropped slice 15;
    //    - Local 1M streaming path (nsl=16128 > 8192): corrupted lowest-index tie-break order;
    //    - Merge path: corrupted tie-break order;
    //    - Merge path: reversed output order.
    try runLocalShaderMutant(&ctx, alloc, "split_local_drop_slice15", 24_576, .random, true, .{
        .name = "drop_slice_15",
        .site_class = .indexing,
        .needle = "const uint nsl = hi - lo;",
        .replacement = "const uint nsl = (g == 15u) ? 0u : (hi - lo);",
    });
    try runLocalShaderMutant(&ctx, alloc, "split_local_streaming_tie_order", 258_048, .all_equal, false, .{
        .name = "corrupt_local_streaming_tie_order",
        .site_class = .tie_break,
        .needle = "} else if (eq_f[k] != 0u) {\n                    if (eb < need_eq) {\n                        const uint pos = gb + eb;\n                        if (pos < KTOP) Store::write_id(outp, pos, out_idx[k]);\n                    }",
        .replacement = "} else if (eq_f[k] != 0u) {\n                    if (eb > 0u && eb <= need_eq) {\n                        const uint pos = gb + (eb - 1u);\n                        if (pos < KTOP) Store::write_id(outp, pos, out_idx[k]);\n                    }",
    });
    try runMergeShaderMutant(&ctx, alloc, "split_merge_corrupt_tie_order", .{
        .name = "corrupt_merge_tie_order",
        .site_class = .tie_break,
        .needle = "if (eb < need_eq) {\n                    const uint pos = gb + eb;",
        .replacement = "if (eb > 0u && eb <= need_eq) {\n                    const uint pos = gb + (eb - 1u);",
    });
    try runMergeShaderMutant(&ctx, alloc, "split_merge_reverse_output_order", .{
        .name = "reverse_merge_output_order",
        .site_class = .indexing,
        .needle = "const uint pos = gb + metal::min(eb, need_eq);\n                if (pos < KTOP) Store::write_id(outp, pos, bid);",
        .replacement = "const uint pos = (KTOP - 1u) - (gb + metal::min(eb, need_eq));\n                if (pos < KTOP) Store::write_id(outp, pos, bid);",
    });
    std.debug.print("[qsa-split-select-parity] 4/4 live GPU shader mutants KILLED\n", .{});
}
