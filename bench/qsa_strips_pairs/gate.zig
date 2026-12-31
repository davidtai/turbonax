// SPDX-License-Identifier: Apache-2.0
//! Idea 3 Step 3 (early refutation): 8,192-block striped prefill QSA ScoreI8 + Select + Merge
//! against core-floor tiled ScoreI8 + SelectPacked (d11) from `turbonax_main`.
//!   - `qsa-strips-bits`: verifies 0 differing bytes across all 10 timed shapes (`M in {1024, 2048}`
//!     x `nb in {16K, 32K, 64K, 128K, 256K}`), a negative-causal strip-border case (`kv_pos = 524000`,
//!     `nb = 131104`), and a live input-mutation check.
//!   - `qsa-strips-paired`: times `QSA_STRIPS_NB` (`16384|32768|65536|131072|262144`) at both
//!     `M = 1024` and `M = 2048` with one matched-size `old vs copy` control (`m1024`).

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const old_qsa = @import("old_qsa");
const new_qsa = @import("new_qsa");

const IDX_HEADS: u32 = 4;
const IDX_DIM: u32 = 128;
const TOPK: u32 = 512;
const RATIO: u32 = 4;
const MAX_M: u32 = 2048;
const MAX_NB: u32 = 262_144;
const STRIP_W: u32 = new_qsa.SELECT_STRIP_WIDTH;
const MAX_SLOTS: u32 = new_qsa.SELECT_STRIP_MAX_SLOTS;
const CARRY_SLOTS: u32 = new_qsa.SELECT_STRIP_CARRY_SLOTS;
const SERVED_1M_SCORE_ELEMS: u64 = 128 * MAX_NB; // #417 M5 Ultra 1M context buffer (64 MiB F16)

const NB_LIST = [_]u32{ 16_384, 32_768, 65_536, 131_072, 262_144 };
const M_LIST = [_]u32{ 1024, 2048 };

fn copyOf(comptime b: qs.KernelBundle, comptime tag: []const u8) qs.KernelBundle {
    return .{ .fn_name_z = b.fn_name_z, .msl_source = mb.copyMsl(b.msl_source.?, tag), .math_mode = b.math_mode };
}

/// Exact `#417` served runtime tile height (`computeQsaScoreRuntimeTileRows`) for a 1M context server
/// on an 80-core M5 Ultra (`qsa_scores.elemCount() == 128 * 262,144` F16 = 64 MiB):
/// `nb=16K -> 1024/2048`, `32K -> 1024`, `64K -> 512`, `128K -> 256`, `256K -> 128`.
fn served1mCoreFloorTileRows(m: u32, nb: u32) u32 {
    if (m <= 1 or nb == 0) return @max(m, 1);
    if (@as(u64, m) * @as(u64, nb) <= SERVED_1M_SCORE_ELEMS) return m;
    const raw: u64 = SERVED_1M_SCORE_ELEMS / @as(u64, nb);
    const aligned: u64 = (raw / 64) * 64;
    return @intCast(@max(aligned, @min(@as(u64, m), 64)));
}

comptime {
    if (served1mCoreFloorTileRows(1024, 16_384) != 1024) @compileError("expected 1024");
    if (served1mCoreFloorTileRows(2048, 16_384) != 2048) @compileError("expected 2048");
    if (served1mCoreFloorTileRows(2048, 32_768) != 1024) @compileError("expected 1024");
    if (served1mCoreFloorTileRows(2048, 65_536) != 512) @compileError("expected 512");
    if (served1mCoreFloorTileRows(2048, 131_072) != 256) @compileError("expected 256");
    if (served1mCoreFloorTileRows(2048, 262_144) != 128) @compileError("expected 128");
}

fn viewSlice(base: qs.Tensor, byte_delta: usize, shape: []const i32, dtype: qs.DType) !qs.Tensor {
    const adv = try base.advanceBytes(byte_delta);
    var t = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), shape, dtype);
    t.owner = base.owner;
    return t;
}

fn bytesOf(t: qs.Tensor, nbytes: usize) []u8 {
    const ptr: [*]u8 = @ptrCast(t.hostPtr().?);
    return ptr[0..nbytes];
}

const Arm = enum { old, copy, new };
const Psos = struct {
    score: qs.Pipeline = undefined,
    select_d11: qs.Pipeline = undefined,
    select_strip: qs.Pipeline = undefined,
    merge: qs.Pipeline = undefined,
    merge_carry: qs.Pipeline = undefined,
};

fn encodeScoreI8Pso(
    comptime qsa: type,
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    pool_q: qs.Tensor,
    pool_s: qs.Tensor,
    out: qs.Tensor,
    q_row_off: u32,
    causal_off: i32,
    blk_off: u32,
) !void {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(qsa.score_select.ScoreI8Arg) = .init(.{
        .q_q = q_q.facts(),
        .q_s = q_s.facts(),
        .pool_q = pool_q.facts(),
        .pool_s = pool_s.facts(),
        .out = out.facts(),
    });
    const v = if (qsa == new_qsa)
        try qs.op_contract.validate(&qsa.score_select.SCORE_I8_CONTRACT, .metal, &facts, .{
            .q_row_off = q_row_off,
            .nsh_override = 0,
            .causal_off = causal_off,
            .causal_ratio = RATIO,
            .blk_off = blk_off,
        })
    else
        try qs.op_contract.validate(&qsa.score_select.SCORE_I8_CONTRACT, .metal, &facts, .{
            .q_row_off = q_row_off,
            .nsh_override = 0,
            .causal_off = causal_off,
            .causal_ratio = RATIO,
        });
    const root = qsa.graphs.graph_qsa_score_i8_nax_nsg4_f16.single;
    const p: qsa.graphs.ScoreI8Params = .{
        .q_tot_rows = v.dims.q_tot_rows,
        .q_row_off = q_row_off,
        .nb = v.dims.nb,
        .rows = v.dims.rows,
        .nsh = v.dims.nsh,
        .causal_off = causal_off,
        .causal_ratio = RATIO,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(q_q, comptime qsa.prep.bufSlot(root, "q_q"));
    try enc.setTensorReadOnly(q_s, comptime qsa.prep.bufSlot(root, "q_s"));
    try enc.setTensorReadOnly(pool_q, comptime qsa.prep.bufSlot(root, "pool_q"));
    try enc.setTensorReadOnly(pool_s, comptime qsa.prep.bufSlot(root, "pool_s"));
    try enc.setTensor(out, comptime qsa.prep.bufSlot(root, "out"));
    try enc.setValue(qsa.graphs.ScoreI8Params, &p, comptime qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ v.dims.nsh, v.dims.ngrp, 1 }, .{ 128, 1, 1 });
}

fn encodeSelectPackedD11Pso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    scores: qs.Tensor,
    ids: qs.Tensor,
    q_offset: i32,
) !void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(old_qsa.score_select.SelectPackedArg) = .init(.{
        .scores = scores.facts(),
        .ids = ids.facts(),
    });
    const v = try qs.op_contract.validate(&old_qsa.score_select.SELECT_PACKED_CONTRACT, .metal, &facts, .{
        .policy = .f16_t512_k512_d11,
        .q_offset = q_offset,
        .ratio = RATIO,
    });
    const root = old_qsa.graphs.graph_qsa_select_packed_f16_t512_k512_d11.single;
    const p: old_qsa.graphs.SelectPackedParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = q_offset,
        .ratio = RATIO,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(scores, comptime old_qsa.prep.bufSlot(root, "scores"));
    try enc.setTensor(ids, comptime old_qsa.prep.bufSlot(root, "ids"));
    try enc.setValue(old_qsa.graphs.SelectPackedParams, &p, comptime old_qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ 512, 1, 1 });
}

fn encodeSelectStripPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    scores: qs.Tensor,
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    q_offset: i32,
    blk_off: u32,
    slot_idx: u32,
    num_slots: u32,
) !void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(new_qsa.score_select.SelectPackedStripArg) = .init(.{
        .scores = scores.facts(),
        .strip_ids = strip_ids.facts(),
        .strip_ords = strip_ords.facts(),
    });
    const v = try qs.op_contract.validate(&new_qsa.score_select.SELECT_PACKED_STRIP_CONTRACT, .metal, &facts, .{
        .q_offset = q_offset,
        .ratio = RATIO,
        .blk_off = blk_off,
        .slot_idx = slot_idx,
        .num_slots = num_slots,
    });
    const root = new_qsa.graphs.graph_qsa_select_packed_strip_f16_t512_k512_d8.single;
    const p: new_qsa.graphs.SelectPackedStripParams = .{
        .seq_len = v.dims.seq_len,
        .nb = v.dims.nb,
        .q_offset = q_offset,
        .ratio = RATIO,
        .blk_off = blk_off,
        .slot_idx = slot_idx,
        .num_slots = num_slots,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(scores, comptime new_qsa.prep.bufSlot(root, "scores"));
    try enc.setTensor(strip_ids, comptime new_qsa.prep.bufSlot(root, "ids"));
    try enc.setTensor(strip_ords, comptime new_qsa.prep.bufSlot(root, "strip_ords"));
    try enc.setValue(new_qsa.graphs.SelectPackedStripParams, &p, comptime new_qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ 512, 1, 1 });
}

fn encodeStripMergePso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    ids: qs.Tensor,
    active_strips: u32,
    in_num_slots: u32,
) !void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(new_qsa.score_select.SelectStripMergeArg) = .init(.{
        .strip_ids = strip_ids.facts(),
        .strip_ords = strip_ords.facts(),
        .ids = ids.facts(),
    });
    const v = try qs.op_contract.validate(&new_qsa.score_select.SELECT_STRIP_MERGE_CONTRACT, .metal, &facts, .{
        .active_strips = active_strips,
        .in_num_slots = in_num_slots,
    });
    const root = new_qsa.graphs.graph_qsa_select_strip_merge_f16_g16_t1024_k512_d8.single;
    const p: new_qsa.graphs.SelectStripMergeParams = .{
        .seq_len = v.dims.seq_len,
        .active_strips = active_strips,
        .in_num_slots = in_num_slots,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(strip_ids, comptime new_qsa.prep.bufSlot(root, "strip_ids"));
    try enc.setTensorReadOnly(strip_ords, comptime new_qsa.prep.bufSlot(root, "strip_ords"));
    try enc.setTensor(ids, comptime new_qsa.prep.bufSlot(root, "ids"));
    try enc.setValue(new_qsa.graphs.SelectStripMergeParams, &p, comptime new_qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ 1024, 1, 1 });
}

fn encodeStripMergeCarryPso(
    dev: qs.Device,
    pso: qs.Pipeline,
    enc: *qs.Encoder,
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    carry_ids: qs.Tensor,
    carry_ords: qs.Tensor,
    active_strips: u32,
    in_num_slots: u32,
    out_slot: u32,
    out_num_slots: u32,
) !void {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const facts: qs.op_contract.Facts(new_qsa.score_select.SelectStripMergeCarryArg) = .init(.{
        .strip_ids = strip_ids.facts(),
        .strip_ords = strip_ords.facts(),
        .carry_ids = carry_ids.facts(),
        .carry_ords = carry_ords.facts(),
    });
    const v = try qs.op_contract.validate(&new_qsa.score_select.SELECT_STRIP_MERGE_CARRY_CONTRACT, .metal, &facts, .{
        .active_strips = active_strips,
        .in_num_slots = in_num_slots,
        .out_slot = out_slot,
        .out_num_slots = out_num_slots,
    });
    const root = new_qsa.graphs.graph_qsa_select_strip_merge_carry_f16_g16_t1024_k512_d8.single;
    const p: new_qsa.graphs.SelectStripMergeCarryParams = .{
        .seq_len = v.dims.seq_len,
        .active_strips = active_strips,
        .in_num_slots = in_num_slots,
        .out_slot = out_slot,
        .out_num_slots = out_num_slots,
    };
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(strip_ids, comptime new_qsa.prep.bufSlot(root, "strip_ids"));
    try enc.setTensorReadOnly(strip_ords, comptime new_qsa.prep.bufSlot(root, "strip_ords"));
    try enc.setTensor(carry_ids, comptime new_qsa.prep.bufSlot(root, "carry_ids"));
    try enc.setTensor(carry_ords, comptime new_qsa.prep.bufSlot(root, "carry_ords"));
    try enc.setValue(new_qsa.graphs.SelectStripMergeCarryParams, &p, comptime new_qsa.prep.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, v.dims.seq_len, 1 }, .{ 1024, 1, 1 });
}

const Bench = struct {
    ctx: qs.Context,
    arena: qs.Arena,
    caches: [3]qs.PipelineCache,
    psos: [3]Psos,
    q_q: qs.Tensor,
    q_s: qs.Tensor,
    pool_q: qs.Tensor,
    pool_s: qs.Tensor,
    scores_buf: qs.Tensor,
    strip_ids: qs.Tensor,
    strip_ords: qs.Tensor,
    carry_ids: qs.Tensor,
    carry_ords: qs.Tensor,
    ids_out: qs.Tensor,
    cur_m: u32,
    cur_nb: u32,
    cur_kv_pos: u32,

    fn init(b: *Bench, nb_max: u32) !void {
        const gpa = std.testing.allocator;
        b.ctx = try qs.Context.init(gpa);
        errdefer b.ctx.deinit();
        if (b.ctx.dev.vt.kind != .metal or !b.ctx.dev.info.supportsNax()) return error.NeedsMetalNax;
        for (&b.caches) |*c| c.* = .init(gpa);
        errdefer for (&b.caches) |*c| c.deinit();
        b.arena = try b.ctx.createArena(256 * 1024 * 1024);
        errdefer b.arena.deinit();

        const a = &b.arena;
        b.q_q = try a.allocTensor(&.{ 1, IDX_HEADS, MAX_M, IDX_DIM }, .int8);
        b.q_s = try a.allocTensor(&.{IDX_HEADS * MAX_M}, .float32);
        b.pool_q = try a.allocTensor(&.{ 1, @intCast(nb_max), IDX_DIM }, .int8);
        b.pool_s = try a.allocTensor(&.{@intCast(nb_max)}, .float32);
        // 64 MiB covers core-floor 128 x 262,144 F16 AND striped 2048 x 8192 F16 (32 MiB).
        b.scores_buf = try a.allocTensor(&.{ 1, 128, MAX_NB }, .float16);
        b.strip_ids = try a.allocTensor(&.{ 1, MAX_M, MAX_SLOTS * TOPK }, .int32);
        b.strip_ords = try a.allocTensor(&.{ 1, MAX_M, MAX_SLOTS * TOPK }, .float16);
        b.carry_ids = try a.allocTensor(&.{ 1, MAX_M, CARRY_SLOTS * TOPK }, .int32);
        b.carry_ords = try a.allocTensor(&.{ 1, MAX_M, CARRY_SLOTS * TOPK }, .float16);
        b.ids_out = try a.allocTensor(&.{ 1, MAX_M, TOPK }, .int32);
        b.cur_m = MAX_M;
        b.cur_nb = nb_max;
        b.cur_kv_pos = nb_max * RATIO - MAX_M;

        var prng = std.Random.DefaultPrng.init(0x515A_2026);
        const r = prng.random();
        for (b.q_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
        for (b.q_s.hostSlice(f32).?) |*v| v.* = 0.004 + r.float(f32) * 0.016;
        for (b.pool_q.hostSlice(i8).?) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
        for (b.pool_s.hostSlice(f32).?) |*v| v.* = 0.004 + r.float(f32) * 0.016;
    }

    fn deinit(b: *Bench) void {
        b.arena.deinit();
        for (&b.caches) |*c| c.deinit();
        b.ctx.deinit();
    }

    fn setShape(b: *Bench, m: u32, nb: u32, kv_pos: u32) void {
        b.cur_m = m;
        b.cur_nb = nb;
        b.cur_kv_pos = kv_pos;
    }

    fn make(comptime arm: Arm) fn (*Bench) anyerror!void {
        const score_b = comptime switch (arm) {
            .old => old_qsa.score_select.SCORE_I8_BUNDLE,
            .copy => copyOf(old_qsa.score_select.SCORE_I8_BUNDLE, "copy"),
            .new => copyOf(new_qsa.score_select.SCORE_I8_BUNDLE, "new"),
        };
        const d11_b = comptime switch (arm) {
            .old => old_qsa.SelectPackedPolicy.f16_t512_k512_d11.bundle(),
            .copy => copyOf(old_qsa.SelectPackedPolicy.f16_t512_k512_d11.bundle(), "copy"),
            .new => undefined,
        };
        return struct {
            fn f(b: *Bench) anyerror!void {
                const i = @backingInt(arm);
                b.psos[i].score = try b.caches[i].getOrCompileBundle(b.ctx.dev, score_b);
                if (arm == .new) {
                    b.psos[i].select_strip = try b.caches[i].getOrCompileBundle(b.ctx.dev, new_qsa.SELECT_PACKED_STRIP_BUNDLE);
                    b.psos[i].merge = try b.caches[i].getOrCompileBundle(b.ctx.dev, new_qsa.SELECT_STRIP_MERGE_BUNDLE);
                    b.psos[i].merge_carry = try b.caches[i].getOrCompileBundle(b.ctx.dev, new_qsa.SELECT_STRIP_MERGE_CARRY_BUNDLE);
                } else {
                    b.psos[i].select_d11 = try b.caches[i].getOrCompileBundle(b.ctx.dev, d11_b);
                }
            }
        }.f;
    }

    fn encodeOnce(comptime arm: Arm, b: *Bench, enc: *qs.Encoder) !void {
        const pso = b.psos[@backingInt(arm)];
        const m = b.cur_m;
        const nb = b.cur_nb;
        const kv_pos = b.cur_kv_pos;
        const pool_q_act = try viewSlice(b.pool_q, 0, &.{ 1, @intCast(nb), IDX_DIM }, .int8);
        const pool_s_act = try viewSlice(b.pool_s, 0, &.{@intCast(nb)}, .float32);

        if (arm != .new) {
            const tile_cap = served1mCoreFloorTileRows(m, nb);
            var r0: u32 = 0;
            while (r0 < m) {
                const tile_rows = @min(tile_cap, m - r0);
                const scores_tile = try viewSlice(b.scores_buf, 0, &.{ 1, @intCast(tile_rows), @intCast(nb) }, .float16);
                const ids_tile = try viewSlice(b.ids_out, @as(usize, r0) * TOPK * @sizeOf(i32), &.{ 1, @intCast(tile_rows), TOPK }, .int32);
                try encodeScoreI8Pso(old_qsa, b.ctx.dev, pso.score, enc, b.q_q, b.q_s, pool_q_act, pool_s_act, scores_tile, r0, @intCast(kv_pos + r0), 0);
                enc.memoryBarrierBuffers();
                try encodeSelectPackedD11Pso(b.ctx.dev, pso.select_d11, enc, scores_tile, ids_tile, @intCast(kv_pos + r0));
                enc.memoryBarrierBuffers();
                r0 += tile_rows;
            }
            return;
        }

        const ids_m = try viewSlice(b.ids_out, 0, &.{ 1, @intCast(m), TOPK }, .int32);
        const strip_ids_m = try viewSlice(b.strip_ids, 0, &.{ 1, @intCast(m), MAX_SLOTS * TOPK }, .int32);
        const strip_ords_m = try viewSlice(b.strip_ords, 0, &.{ 1, @intCast(m), MAX_SLOTS * TOPK }, .float16);
        const carry_ids_m = try viewSlice(b.carry_ids, 0, &.{ 1, @intCast(m), CARRY_SLOTS * TOPK }, .int32);
        const carry_ords_m = try viewSlice(b.carry_ords, 0, &.{ 1, @intCast(m), CARRY_SLOTS * TOPK }, .float16);

        const max_vis_tok: u64 = @as(u64, kv_pos) + @as(u64, m);
        const max_vis_blks: u32 = @intCast(@min(@as(u64, nb), max_vis_tok / RATIO));
        const max_possible_strips: u32 = new_qsa.prep.ceilDiv(nb, STRIP_W);
        const total_strips: u32 = @min(max_possible_strips, @max(@as(u32, 1), new_qsa.prep.ceilDiv(max_vis_blks, STRIP_W)));
        const num_batches: u32 = new_qsa.prep.ceilDiv(total_strips, MAX_SLOTS);

        var batch_i: u32 = 0;
        while (batch_i < num_batches) : (batch_i += 1) {
            const s_start = batch_i * MAX_SLOTS;
            const batch_strips = @min(MAX_SLOTS, total_strips - s_start);
            var slot: u32 = 0;
            while (slot < batch_strips) : (slot += 1) {
                const s = s_start + slot;
                const blk0: u32 = s * STRIP_W;
                const stripe_nb: u32 = @min(STRIP_W, nb - blk0);
                const pq_s = try viewSlice(pool_q_act, @as(usize, blk0) * IDX_DIM, &.{ 1, @intCast(stripe_nb), IDX_DIM }, .int8);
                const ps_s = try viewSlice(pool_s_act, @as(usize, blk0) * @sizeOf(f32), &.{@intCast(stripe_nb)}, .float32);
                const sc_s = try viewSlice(b.scores_buf, 0, &.{ 1, @intCast(m), @intCast(stripe_nb) }, .float16);
                const causal_off_strip: i32 = @intCast(@as(i64, kv_pos) - @as(i64, blk0) * @as(i64, RATIO));
                try encodeScoreI8Pso(new_qsa, b.ctx.dev, pso.score, enc, b.q_q, b.q_s, pq_s, ps_s, sc_s, 0, causal_off_strip, blk0);
                enc.memoryBarrierBuffers();
                try encodeSelectStripPso(b.ctx.dev, pso.select_strip, enc, sc_s, strip_ids_m, strip_ords_m, @intCast(kv_pos), blk0, slot, MAX_SLOTS);
                enc.memoryBarrierBuffers();
            }
            if (num_batches == 1) {
                try encodeStripMergePso(b.ctx.dev, pso.merge, enc, strip_ids_m, strip_ords_m, ids_m, batch_strips, MAX_SLOTS);
                enc.memoryBarrierBuffers();
            } else {
                try encodeStripMergeCarryPso(b.ctx.dev, pso.merge_carry, enc, strip_ids_m, strip_ords_m, carry_ids_m, carry_ords_m, batch_strips, MAX_SLOTS, batch_i, CARRY_SLOTS);
                enc.memoryBarrierBuffers();
            }
        }
        if (num_batches > 1) {
            try encodeStripMergePso(b.ctx.dev, pso.merge, enc, carry_ids_m, carry_ords_m, ids_m, num_batches, CARRY_SLOTS);
            enc.memoryBarrierBuffers();
        }
    }

    fn submit(comptime arm: Arm) fn (*Bench, usize) anyerror!void {
        return struct {
            fn f(b: *Bench, batch: usize) anyerror!void {
                var cb = try b.ctx.beginCommandBuffer(true);
                var enc = try cb.beginComputeConcurrent();
                for (0..batch) |_| try encodeOnce(arm, b, &enc);
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
    }
};

test "qsa-strips-bits: 0-ULP parity across all 10 timed shapes and negative-causal border" {
    const a = std.testing.allocator;
    var b: Bench = undefined;
    try b.init(MAX_NB);
    defer b.deinit();
    try Bench.make(.old)(&b);
    try Bench.make(.copy)(&b);
    try Bench.make(.new)(&b);

    var cases: usize = 0;
    var checked_bytes: usize = 0;
    var valid_ids: usize = 0;
    var differ: usize = 0;

    for (NB_LIST) |nb| {
        for (M_LIST) |m| {
            const kv_pos: u32 = nb * RATIO - m;
            b.setShape(m, nb, kv_pos);
            const nbytes = @as(usize, m) * TOPK * @sizeOf(i32);
            @memset(bytesOf(b.ids_out, nbytes), 0xA5);
            try Bench.submit(.old)(&b, 1);
            const want = try a.dupe(u8, bytesOf(b.ids_out, nbytes));
            defer a.free(want);

            inline for (.{ Arm.copy, Arm.new }) |arm| {
                @memset(bytesOf(b.ids_out, nbytes), 0x5A);
                try Bench.submit(arm)(&b, 1);
                const got = bytesOf(b.ids_out, nbytes);
                for (want, got) |w, g| differ += @intFromBool(w != g);
            }
            const out_i32 = b.ids_out.hostSlice(i32).?[0 .. @as(usize, m) * TOPK];
            for (out_i32) |id| {
                valid_ids += @intFromBool(id >= 0 and id < @as(i32, @intCast(nb)));
            }
            checked_bytes += nbytes;
            cases += 1;
        }
    }

    // Negative-causal strip border (strip 16 starts at block 131,072 = tok 524,288, inside tile).
    {
        const nb: u32 = 131_104;
        const m: u32 = 1024;
        const kv_pos: u32 = 524_000;
        b.setShape(m, nb, kv_pos);
        const nbytes = @as(usize, m) * TOPK * @sizeOf(i32);
        @memset(bytesOf(b.ids_out, nbytes), 0xA5);
        try Bench.submit(.old)(&b, 1);
        const want = try a.dupe(u8, bytesOf(b.ids_out, nbytes));
        defer a.free(want);

        @memset(bytesOf(b.ids_out, nbytes), 0x5A);
        try Bench.submit(.new)(&b, 1);
        const got = bytesOf(b.ids_out, nbytes);
        for (want, got) |w, g| differ += @intFromBool(w != g);
        const out_i32 = b.ids_out.hostSlice(i32).?[0 .. @as(usize, m) * TOPK];
        for (out_i32) |id| {
            valid_ids += @intFromBool(id >= 0 and id < @as(i32, @intCast(nb)));
        }
        checked_bytes += nbytes;
        cases += 1;

        // Live input-mutation check: boost block 131,080 (inside strip 16, visible to row 1023) so output must change.
        const saved_s = b.pool_s.hostSlice(f32).?[131_080];
        const saved_q = b.pool_q.hostSlice(i8).?[131_080 * IDX_DIM .. (131_080 + 1) * IDX_DIM];
        var backup_q: [IDX_DIM]i8 = undefined;
        @memcpy(&backup_q, saved_q);
        const qq_all = b.q_q.hostSlice(i8).?;
        const last_row: usize = m - 1;
        for (0..IDX_DIM) |d| {
            var acc: i32 = 0;
            for (0..IDX_HEADS) |h| {
                acc += qq_all[(h * MAX_M + last_row) * IDX_DIM + d];
            }
            saved_q[d] = if (acc >= 0) 127 else -127;
        }
        b.pool_s.hostSlice(f32).?[131_080] = 500.0;
        defer {
            b.pool_s.hostSlice(f32).?[131_080] = saved_s;
            @memcpy(saved_q, &backup_q);
        }
        try Bench.submit(.new)(&b, 1);
        if (std.mem.eql(u8, want, bytesOf(b.ids_out, nbytes))) return error.ChangedInputNotSeen;
    }

    std.debug.print(
        "[QSA-STRIPS-BITS] {d} cases, {d} bytes checked, {d} valid ids, {d} bytes differ\n",
        .{ cases, checked_bytes, valid_ids, differ },
    );
    try std.testing.expectEqual(@as(usize, 0), differ);
    try std.testing.expectEqual(checked_bytes / @sizeOf(i32), valid_ids);
}

test "qsa-strips-paired: time QSA_STRIPS_NB at M=1024 and M=2048" {
    const nb_str = std.mem.span(std.c.getenv("QSA_STRIPS_NB") orelse return error.NoNbGiven);
    const nb = try std.fmt.parseInt(u32, nb_str, 10);
    var ok_nb = false;
    for (NB_LIST) |v| if (v == nb) {
        ok_nb = true;
    };
    if (!ok_nb) return error.UnknownNb;

    if (!mb.init()) return error.MicrobenchUnavailable;
    var b: Bench = undefined;
    try b.init(nb);
    defer b.deinit();

    const cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = if (std.c.getenv("QSA_STRIPS_SHORT") != null) 250_000.0 else 1_000_000.0,
        .max_batch = 64,
        .max_noise_retries = 0,
    };

    var gate: mb.PairedGate = .{};
    try gate.build(&b, &.{
        .{ .name = "old", .make = Bench.make(.old) },
        .{ .name = "copy", .make = Bench.make(.copy) },
        .{ .name = "new", .make = Bench.make(.new) },
    });

    // Matched control at M=1024 (within ~2x < 3x of M=2048) + both M=1024 and M=2048 pairs.
    var ctl_buf: [64]u8 = undefined;
    const ctl_label = try std.fmt.bufPrint(&ctl_buf, "old vs copy (m1024_nb{d})", .{nb});
    b.setShape(1024, nb, nb * RATIO - 1024);
    const out1024 = [_]mb.ParityBuffer{.{ .name = "ids", .bytes = bytesOf(b.ids_out, 1024 * TOPK * @sizeOf(i32)) }};
    _ = try gate.time(std.testing.allocator, .control, ctl_label, &b, Bench.submit(.old), Bench.submit(.copy), &out1024, cfg);

    var p1_buf: [64]u8 = undefined;
    const p1_label = try std.fmt.bufPrint(&p1_buf, "m1024_nb{d}", .{nb});
    _ = try gate.time(std.testing.allocator, .pair, p1_label, &b, Bench.submit(.old), Bench.submit(.new), &out1024, cfg);

    b.setShape(2048, nb, nb * RATIO - 2048);
    const out2048 = [_]mb.ParityBuffer{.{ .name = "ids", .bytes = bytesOf(b.ids_out, 2048 * TOPK * @sizeOf(i32)) }};
    var p2_buf: [64]u8 = undefined;
    const p2_label = try std.fmt.bufPrint(&p2_buf, "m2048_nb{d}", .{nb});
    _ = try gate.time(std.testing.allocator, .pair, p2_label, &b, Bench.submit(.old), Bench.submit(.new), &out2048, cfg);

    try gate.finish(2, "qsa prefill score+select striped vs core-floor tiled");
    try mb.done();
}
