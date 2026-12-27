// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP parity & live shader-mutant gate for batched tree/linear separate-KV sparse QSA
//! decode (`encodeDecodePartsTree` + `encodeDecodeMergeTree`, `M = 2..8`, `NS = 65`):
//!   1. 0-ULP bit-exact parity vs sequential `M = 1` `encodeDecodeParts` + `encodeDecodeMerge`
//!      on each tree node's materialized ancestor KV sequence `[hk0[0..p0); nkb[anc_path]]`,
//!      asserting exact row counts compared on every case:
//!      - `p0 = 2047` (`n_htail = 3`), `M = 5` branching tree with extra blocks crossing `p0`;
//!      - `p0 = 17,724..17,727` (`n_htail = 0,1,2,3`), `M = 8` 3-branch tree + extra blocks + sentinel row;
//!      - `p0 = 17,724`, `M = 3`, `nb_blk_limit = hist_complete` (`n_extra == 0`);
//!      - `p0 = 17,725`, `M = 5` linear (`tree_mode = false`) matching BOTH `M = 1` AND `encodeDecodePartsBatched`;
//!      - `p0 = 1,032,193` (`1M`, `n_htail = 1`), `M = 5` branching tree with active extra block `258,048`;
//!   2. Block-limit clip & row-extra-range guard parity (`0-ULP` vs `M = 1` with clipped blocks masked):
//!      - `tree_mode = true` row extra-range clip (`b_id >= hist_complete + n_extra_node_w` while `< nb_blk_limit`);
//!      - `tree_mode = true` `nb_blk_limit` clip (`b_id >= nb_blk_limit` while `< hist_complete + n_extra_node_w`);
//!      - `tree_mode = false` `nb_blk_limit` clip (`b_id >= nb_blk_limit` while `b_id * 4 < tok_end_lin`).
//!   3. Four live GPU shader mutants via `gpu_gate_harness.runGpuMutantSuite` killing:
//!      - drop `b_id < nb_blk_limit` in `tree_mode`;
//!      - drop `b_id < hist_complete + n_extra_node_w` in `tree_mode`;
//!      - drop `b_id < nb_blk_limit` in linear `tree_mode == false`;
//!      - corrupt `nth_set_bit16` ancestor decode (`ai >= c` -> `ai > c`).

const std = @import("std");
const qs = @import("quicksilver");
const turbonax_qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const HQ: u32 = 16;
const HKV: u32 = 2;
const HD: u32 = 256;
const KB: u32 = 512;
const RATIO: u32 = 4;
const NS_TREE: u32 = 65;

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

/// Branching tree ancestor masks for `M = 2..8` (parents strictly lower index than children):
///   - `M = 3`: `{0}`, `{0,1}`, `{0,2}`
///   - `M = 5`: `{0}`, `{0,1}`, `{0,2}`, `{0,1,3}`, `{0,1,3,4}` (depth 3, 4 ancestors!)
///   - `M = 8`: 3 branches, depths 0..4, row 7 `{0,1,3,6,7}` (5 ancestors!)
fn fillBranchingAncMasks(anc: []u32, m_rows: u32) void {
    const masks8 = [8]u32{
        0b0000_0001, // 0: {0}
        0b0000_0011, // 1: {0, 1}
        0b0000_0101, // 2: {0, 2} (sibling of 1)
        0b0000_1011, // 3: {0, 1, 3}
        0b0001_0101, // 4: {0, 2, 4} (or {0,1,3,4} for M=5 below)
        0b0010_0001, // 5: {0, 5} (3rd branch)
        0b0100_1011, // 6: {0, 1, 3, 6}
        0b1100_1011, // 7: {0, 1, 3, 6, 7} (depth 4, 5 ancestors)
    };
    @memset(anc, 0);
    for (0..m_rows) |r| anc[r] = masks8[r];
    if (m_rows == 5) anc[4] = 0b0001_1011;
}

fn fillTreeBlocksPerRow(
    blocks: []i32,
    p0: u32,
    m_rows: u32,
    anc_masks: []const u32,
    tree_mode: bool,
    nb_blk_limit: u32,
    seed: u64,
    with_sentinels_row: ?u32,
) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const hist_complete = p0 / RATIO;
    const n_htail = p0 % RATIO;
    for (0..m_rows) |r| {
        const row_slice = blocks[r * KB .. (r + 1) * KB];
        const n_anc_w: u32 = if (tree_mode) @popCount(anc_masks[r]) else @intCast(r + 1);
        const n_extra_w: u32 = (n_htail + n_anc_w) / RATIO;
        const max_nb_w: u32 = @min(nb_blk_limit, hist_complete + n_extra_w);
        const use_extra: u32 = if (max_nb_w > hist_complete) (max_nb_w - hist_complete) else 0;
        const active_kb: usize = if (with_sentinels_row != null and with_sentinels_row.? == @as(u32, @intCast(r))) 300 else KB;
        const hist_slots: usize = @min(active_kb - @as(usize, use_extra), hist_complete);

        var stride: u32 = if (hist_slots > 0) hist_complete / @as(u32, @intCast(hist_slots)) else 1;
        if (stride == 0) stride = 1;
        if (stride > 1 and @as(u64, hist_slots) * stride >= hist_complete) stride -= 1;
        const span: u32 = @intCast(@as(u64, hist_slots -| 1) * stride);
        const max_jit: u32 = if (hist_complete > span) (hist_complete - span) else 1;
        const jitter: u32 = rand.uintLessThan(u32, max_jit);

        for (0..hist_slots) |j| {
            row_slice[j] = @intCast(@min(hist_complete - 1, jitter + @as(u32, @intCast(j)) * stride));
        }
        for (0..use_extra) |e| {
            row_slice[hist_slots + e] = @intCast(hist_complete + @as(u32, @intCast(e)));
        }
        for (hist_slots + use_extra .. KB) |j| {
            row_slice[j] = 0x7fffffff;
        }
    }
}

fn fillHistoryKvFast(
    slice: []u16,
    kv_cap: u32,
    blocks: []const i32,
    m_rows: u32,
    p0: u32,
    seed: u64,
    scale: f32,
) void {
    if (kv_cap <= 65536) {
        fillBf16Prng(slice, seed, scale);
        return;
    }
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const head_stride: usize = @as(usize, kv_cap) * HD;
    const hist_complete = p0 / RATIO;
    for (0..m_rows) |r| {
        const row_blks = blocks[r * KB .. (r + 1) * KB];
        for (row_blks) |b_raw| {
            if (b_raw < 0 or b_raw == 0x7fffffff) continue;
            const b: u32 = @intCast(b_raw);
            if (b >= hist_complete) continue;
            const k0: u32 = b * RATIO;
            for (0..HKV) |hk| {
                const base = hk * head_stride + @as(usize, k0) * HD;
                for (slice[base .. base + @as(usize, RATIO) * HD]) |*v| {
                    v.* = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale);
                }
            }
        }
    }
    const tail_start: u32 = p0 -| 16;
    const tail_end: u32 = @min(kv_cap, p0 + 16);
    for (0..HKV) |hk| {
        const base = hk * head_stride + @as(usize, tail_start) * HD;
        const len = @as(usize, tail_end - tail_start) * HD;
        for (slice[base .. base + len]) |*v| {
            v.* = f32ToBf16((rand.float(f32) * 2.0 - 1.0) * scale);
        }
    }
}

const ExtraBlockInject = struct {
    row: u32,
    slot: u32,
    block_id: i32,
};

const ParityOutcome = struct {
    m1_exact_diffs: usize,
    batched_exact_diffs: usize,
    rows_compared: u32,
    extra_blocks_seen: u32,
};

fn runTreeParityCase(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    p0: u32,
    m_rows: u32,
    tree_mode: bool,
    nb_blk_limit: u32,
    with_sentinels_row: ?u32,
    inject_clip: ?ExtraBlockInject,
    check_batched_linear: bool,
) !ParityOutcome {
    const hist_complete: u32 = p0 / RATIO;
    const n_htail: u32 = p0 % RATIO;
    const kv_cap: u32 = ((p0 + 63) / 64) * 64;
    const flat_cap: u32 = ((p0 + m_rows + 63) / 64) * 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    const kv_bytes: usize = @as(usize, HKV) * @as(usize, flat_cap) * HD * 2;
    const arena_bytes: usize = @max(@as(usize, 256 * 1024 * 1024), kv_bytes * 2 + 160 * 1024 * 1024);
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();

    const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const k_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const v_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const nk = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const nv = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(KB) }, .int32);
    const ancb = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
    const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_TREE), @intCast(HD) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_TREE), 2 }, .float32);
    const out_tree = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m_rows), @intCast(HD) }, .bfloat16);

    const anc_host = ancb.hostSlice(u32).?;
    fillBranchingAncMasks(anc_host, m_rows);
    fillTreeBlocksPerRow(blocks.hostSlice(i32).?, p0, m_rows, anc_host, tree_mode, nb_blk_limit, 0x3100 + p0 + m_rows, with_sentinels_row);

    var extra_blocks_seen: u32 = 0;
    for (blocks.hostSlice(i32).?) |b_id| {
        if (b_id >= @as(i32, @intCast(hist_complete)) and b_id != 0x7fffffff) extra_blocks_seen += 1;
    }

    if (inject_clip) |ic| {
        blocks.hostSlice(i32).?[@as(usize, ic.row) * KB + ic.slot] = ic.block_id;
    }

    fillBf16Prng(q.hostSlice(u16).?, 0x4100 + p0 + m_rows, 0.75);
    fillBf16Prng(nk.hostSlice(u16).?, 0x5100 + p0 + m_rows, 0.65);
    fillBf16Prng(nv.hostSlice(u16).?, 0x6100 + p0 + m_rows, 0.65);
    fillHistoryKvFast(k_hist.hostSlice(u16).?, kv_cap, blocks.hostSlice(i32).?, m_rows, p0, 0x7100 + p0 + m_rows, 0.5);
    fillHistoryKvFast(v_hist.hostSlice(u16).?, kv_cap, blocks.hostSlice(i32).?, m_rows, p0, 0x8100 + p0 + m_rows, 0.5);

    const plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(p0, m_rows, m_rows, nb_blk_limit, tree_mode, KB, RATIO);
    const gate_ones = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);
    @memset(gate_ones.hostSlice(u16).?, 0x3F80);
    const out_tree_mg = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k_hist, .v = v_hist, .nk = nk, .nv = nv, .blocks = blocks, .ancb = ancb,
            .pacc = pacc, .pml = pml, .scale = scale, .plan = plan,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc, .pml = pml, .gate_in = gate_ones, .out = out_tree_mg, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    _ = out_tree;

    const got_copy = try alloc.dupe(u16, out_tree_mg.hostSlice(u16).?);
    defer alloc.free(got_copy);

    const k_flat_t = if (kv_cap >= p0 + m_rows) k_hist else try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(flat_cap), @intCast(HD) }, .bfloat16);
    const v_flat_t = if (kv_cap >= p0 + m_rows) v_hist else try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(flat_cap), @intCast(HD) }, .bfloat16);
    const fcap: usize = @intCast(k_flat_t.shape[2]);
    if (kv_cap < p0 + m_rows) {
        for (0..HKV) |hk| {
            @memcpy(
                k_flat_t.hostSlice(u16).?[hk * fcap * HD .. (hk * fcap + p0) * HD],
                k_hist.hostSlice(u16).?[hk * kv_cap * HD .. (hk * kv_cap + p0) * HD],
            );
            @memcpy(
                v_flat_t.hostSlice(u16).?[hk * fcap * HD .. (hk * fcap + p0) * HD],
                v_hist.hostSlice(u16).?[hk * kv_cap * HD .. (hk * kv_cap + p0) * HD],
            );
        }
    }

    const q_all = q.hostSlice(u16).?;
    const bl_all = blocks.hostSlice(i32).?;
    const nk_all = nk.hostSlice(u16).?;
    const nv_all = nv.hostSlice(u16).?;
    const kf_all = k_flat_t.hostSlice(u16).?;
    const vf_all = v_flat_t.hostSlice(u16).?;

    // Optional 0-ULP comparison against `encodeDecodePartsBatched` + `encodeDecodeMergeBatched` for linear mode.
    var batched_diffs: usize = 0;
    if (check_batched_linear) {
        std.debug.assert(!tree_mode);
        for (0..m_rows) |u| {
            for (0..HKV) |hk| {
                const s_off = (hk * m_rows + u) * HD;
                const d_off = (hk * fcap + p0 + u) * HD;
                @memcpy(kf_all[d_off .. d_off + HD], nk_all[s_off .. s_off + HD]);
                @memcpy(vf_all[d_off .. d_off + HD], nv_all[s_off .. s_off + HD]);
            }
        }
        const out_bat = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);
        const bplan = try turbonax_qsa.QsaDecodeBatchedSplitPlan.init(p0 + 1, m_rows, KB, RATIO);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodePartsBatched(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k_flat_t, .v = v_flat_t, .blocks = blocks,
            .pacc = pacc, .pml = pml, .scale = scale, .plan = bplan,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc, .pml = pml, .gate_in = gate_ones, .out = out_bat, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();
        for (got_copy, out_bat.hostSlice(u16).?) |g, e| {
            if (g != e) batched_diffs += 1;
        }
    }

    // Authoritative 0-ULP reference: sequential `M = 1` `encodeDecodeParts` + `encodeDecodeMerge`
    // on each row's materialized ancestor sequence `[hk0[0..p0); nkb[anc_path]]`.
    const q1 = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const bl1 = try arena.allocTensor(&.{ 1, 1, @intCast(KB) }, .int32);
    const out1 = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const pacc65 = try arena.allocTensor(&.{ @intCast(HQ), 65, @intCast(HD) }, .float32);
    const pml65 = try arena.allocTensor(&.{ @intCast(HQ), 65, 2 }, .float32);
    const pacc64 = try arena.allocTensor(&.{ @intCast(HQ), 64, @intCast(HD) }, .float32);
    const pml64 = try arena.allocTensor(&.{ @intCast(HQ), 64, 2 }, .float32);

    var exact_diffs: usize = 0;
    var rows_compared: u32 = 0;
    for (0..m_rows) |r| {
        var n_anc_w: u32 = 0;
        if (tree_mode) {
            const msk = anc_host[r];
            for (0..m_rows) |u| {
                if (((msk >> @intCast(u)) & 1) != 0) {
                    for (0..HKV) |hk| {
                        const s_off = (hk * m_rows + u) * HD;
                        const d_off = (hk * fcap + p0 + n_anc_w) * HD;
                        @memcpy(kf_all[d_off .. d_off + HD], nk_all[s_off .. s_off + HD]);
                        @memcpy(vf_all[d_off .. d_off + HD], nv_all[s_off .. s_off + HD]);
                    }
                    n_anc_w += 1;
                }
            }
        } else {
            n_anc_w = @intCast(r + 1);
            for (0..n_anc_w) |u| {
                for (0..HKV) |hk| {
                    const s_off = (hk * m_rows + u) * HD;
                    const d_off = (hk * fcap + p0 + u) * HD;
                    @memcpy(kf_all[d_off .. d_off + HD], nk_all[s_off .. s_off + HD]);
                    @memcpy(vf_all[d_off .. d_off + HD], nv_all[s_off .. s_off + HD]);
                }
            }
        }

        const k_len_r: u32 = p0 + n_anc_w;
        const plan1 = try turbonax_qsa.QsaDecodeSplitPlan.init(k_len_r, KB, RATIO);
        const q1_s = q1.hostSlice(u16).?;
        for (0..HQ) |h| {
            @memcpy(q1_s[h * HD .. (h + 1) * HD], q_all[(h * m_rows + r) * HD .. (h * m_rows + r + 1) * HD]);
        }
        const bl1_s = bl1.hostSlice(i32).?;
        const n_extra_w: u32 = (n_htail + n_anc_w) / RATIO;
        const row_lim: u32 = @min(nb_blk_limit, hist_complete + n_extra_w);
        for (0..KB) |j| {
            const b_id = bl_all[r * KB + j];
            // Any block ID clipped by `row_lim` (`hist_complete + n_extra_w` or `nb_blk_limit`) is masked
            // invalid (`-1`) in `QsaDecodePartsTree`; pass `-1` to `M = 1` to assert exact 0-ULP masking.
            bl1_s[j] = if (b_id != 0x7fffffff and b_id >= @as(i32, @intCast(row_lim))) -1 else b_id;
        }

        const pacc_r = if (plan1.n_splits == 64) pacc64 else pacc65;
        const pml_r = if (plan1.n_splits == 64) pml64 else pml65;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q1, .k = k_flat_t, .v = v_flat_t, .blocks = bl1,
            .pacc = pacc_r, .pml = pml_r, .scale = scale, .plan = plan1,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc_r, .pml = pml_r, .out = out1, .plan = plan1,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const exp_r = out1.hostSlice(u16).?;
        for (0..HQ) |h| {
            const g_off = (r * HQ + h) * HD;
            for (0..HD) |d| {
                if (got_copy[g_off + d] != exp_r[h * HD + d]) exact_diffs += 1;
            }
        }
        rows_compared += 1;
    }

    return .{
        .m1_exact_diffs = exact_diffs,
        .batched_exact_diffs = batched_diffs,
        .rows_compared = rows_compared,
        .extra_blocks_seen = extra_blocks_seen,
    };
}

fn runLiveShaderMutant(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    label: []const u8,
    p0: u32,
    m_rows: u32,
    tree_mode: bool,
    nb_blk_limit: u32,
    inject_clip: ?ExtraBlockInject,
    patch: harness.MutantPatch,
) !void {
    const kv_cap: u32 = ((p0 + 63) / 64) * 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const q = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const k_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const v_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const nk = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const nv = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(m_rows), @intCast(HD) }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, @intCast(m_rows), @intCast(KB) }, .int32);
    const ancb = try arena.allocTensor(&.{@intCast(m_rows)}, .uint32);
    const pacc = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_TREE), @intCast(HD) }, .float32);
    const pml = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ), @intCast(NS_TREE), 2 }, .float32);

    const out_ref = try harness.allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16, false);
    const out_mut = try harness.allocGuardedTensor(&arena, &.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16, true);
    const gate_ones = try arena.allocTensor(&.{ @intCast(m_rows), @intCast(HQ * HD) }, .bfloat16);
    @memset(gate_ones.hostSlice(u16).?, 0x3F80);

    fillBranchingAncMasks(ancb.hostSlice(u32).?, m_rows);
    fillTreeBlocksPerRow(blocks.hostSlice(i32).?, p0, m_rows, ancb.hostSlice(u32).?, tree_mode, nb_blk_limit, 0x9100 + p0, null);
    if (inject_clip) |ic| {
        blocks.hostSlice(i32).?[@as(usize, ic.row) * KB + ic.slot] = ic.block_id;
    }
    fillBf16Prng(q.hostSlice(u16).?, 0x9200 + p0, 0.75);
    fillBf16Prng(nk.hostSlice(u16).?, 0x9300 + p0, 0.65);
    fillBf16Prng(nv.hostSlice(u16).?, 0x9400 + p0, 0.65);
    fillBf16Prng(k_hist.hostSlice(u16).?, 0x9500 + p0, 0.5);
    fillBf16Prng(v_hist.hostSlice(u16).?, 0x9600 + p0, 0.5);

    const plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(p0, m_rows, m_rows, nb_blk_limit, tree_mode, KB, RATIO);
    const spec_ref: turbonax_qsa.DecodePartsTreeSpec = .{
        .q = q, .k = k_hist, .v = v_hist, .nk = nk, .nv = nv, .blocks = blocks, .ancb = ancb,
        .pacc = pacc, .pml = pml, .scale = scale, .plan = plan,
    };
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, spec_ref);
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc, .pml = pml, .gate_in = gate_ones, .out = out_ref.view, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    const MutCtx = struct {
        spec: turbonax_qsa.DecodePartsTreeSpec,
        gate_ones: qs.Tensor,
        out_v: qs.Tensor,
    };
    const bundle = turbonax_qsa.DECODE_PARTS_TREE_BUNDLE;
    const msl_src = bundle.msl_source orelse return error.MissingMslSource;
    const outputs = [_]harness.OutputPair{.{
        .name = "out_bf16",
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
        .{ .spec = spec_ref, .gate_ones = gate_ones, .out_v = out_mut.view },
        struct {
            fn run(c: *qs.Context, pso: qs.Pipeline, u: MutCtx) !void {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                _ = try turbonax_qsa.encodeDecodePartsTreeWithPso(c.dev, pso, &enc, u.spec);
                enc.memoryBarrierBuffers();
                _ = try turbonax_qsa.encodeDecodeMergeGate(c.dev, &c.pipelines, &enc, .{
                    .pacc = u.spec.pacc, .pml = u.spec.pml, .gate_in = u.gate_ones, .out = u.out_v, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.run,
    );
}

test "gpu-qsa-decode-tree-parity: 0-ULP vs M=1 ancestor path, batched linear, 1M, clipping, and 4 live shader mutants" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    // 1. p0=2047 (n_htail=3 < 2048!) M=5 branching tree with extra blocks crossing p0 into nkb/nvb.
    const c_2047 = try runTreeParityCase(&ctx, alloc, 2047, 5, true, 513, null, null, false);
    std.debug.print("[qsa-decode-tree-parity] p0=2047 M=5 branching+extra: rows={d}/5 extra_blks={d} m1_diffs={d}\n", .{ c_2047.rows_compared, c_2047.extra_blocks_seen, c_2047.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 5), c_2047.rows_compared);
    try std.testing.expect(c_2047.extra_blocks_seen > 0);
    try std.testing.expectEqual(@as(usize, 0), c_2047.m1_exact_diffs);

    // 2. All four n_htail residues (0, 1, 2, 3) at 17.7K with M=8 3-branch tree + extra blocks + sentinel row 3.
    for ([_]u32{ 17724, 17725, 17726, 17727 }) |p0| {
        const nb_lim: u32 = (p0 / RATIO) + ((p0 % RATIO) + 8) / RATIO;
        const c_res = try runTreeParityCase(&ctx, alloc, p0, 8, true, nb_lim, 3, null, false);
        std.debug.print("[qsa-decode-tree-parity] p0={d} (tail={d}) M=8 branching+extra+sentinel: rows={d}/8 extra_blks={d} m1_diffs={d}\n", .{ p0, p0 % 4, c_res.rows_compared, c_res.extra_blocks_seen, c_res.m1_exact_diffs });
        try std.testing.expectEqual(@as(u32, 8), c_res.rows_compared);
        try std.testing.expect(c_res.extra_blocks_seen > 0);
        try std.testing.expectEqual(@as(usize, 0), c_res.m1_exact_diffs);
    }

    // 3. Exact hist_complete limit (n_extra == 0) at p0=17724 M=3 branching tree.
    const c_no_extra = try runTreeParityCase(&ctx, alloc, 17724, 3, true, 4431, null, null, false);
    std.debug.print("[qsa-decode-tree-parity] p0=17724 M=3 branching n_extra=0: rows={d}/3 extra_blks={d} m1_diffs={d}\n", .{ c_no_extra.rows_compared, c_no_extra.extra_blocks_seen, c_no_extra.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 3), c_no_extra.rows_compared);
    try std.testing.expectEqual(@as(u32, 0), c_no_extra.extra_blocks_seen);
    try std.testing.expectEqual(@as(usize, 0), c_no_extra.m1_exact_diffs);

    // 4. Linear separate-KV mode (tree_mode=false) at p0=17725 M=5 vs BOTH M=1 AND encodeDecodePartsBatched.
    const c_lin = try runTreeParityCase(&ctx, alloc, 17725, 5, false, 4432, null, null, true);
    std.debug.print("[qsa-decode-tree-parity] p0=17725 M=5 linear separate-KV: rows={d}/5 m1_diffs={d} batched_diffs={d}\n", .{ c_lin.rows_compared, c_lin.m1_exact_diffs, c_lin.batched_exact_diffs });
    try std.testing.expectEqual(@as(u32, 5), c_lin.rows_compared);
    try std.testing.expectEqual(@as(usize, 0), c_lin.m1_exact_diffs);
    try std.testing.expectEqual(@as(usize, 0), c_lin.batched_exact_diffs);

    // 5. 1M context (p0=1,032,193, n_htail=1) M=5 branching tree actively building extra block 258,048!
    const c_1m = try runTreeParityCase(&ctx, alloc, 1_032_193, 5, true, 258_049, null, null, false);
    std.debug.print("[qsa-decode-tree-parity] p0=1032193 (1M, tail=1) M=5 branching+extra: rows={d}/5 extra_blks={d} m1_diffs={d}\n", .{ c_1m.rows_compared, c_1m.extra_blocks_seen, c_1m.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 5), c_1m.rows_compared);
    try std.testing.expect(c_1m.extra_blocks_seen > 0);
    try std.testing.expectEqual(@as(usize, 0), c_1m.m1_exact_diffs);

    // 6a. Tree row extra-range clip: p0=17724 (n_htail=0, hist_complete=4431), nb_blk_limit=4432,
    //     row 0 ({0}, n_extra_node_w=0) given block 4431 (< nb_blk_limit, >= hist_complete + n_extra_node_w).
    const c_row_clip = try runTreeParityCase(&ctx, alloc, 17724, 8, true, 4432, null, .{ .row = 0, .slot = 511, .block_id = 4431 }, false);
    std.debug.print("[qsa-decode-tree-parity] tree row-extra clip (b=4431 on n_extra=0 row): rows={d}/8 m1_diffs={d}\n", .{ c_row_clip.rows_compared, c_row_clip.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 8), c_row_clip.rows_compared);
    try std.testing.expectEqual(@as(usize, 0), c_row_clip.m1_exact_diffs);

    // 6b. Tree nb_blk_limit clip: p0=17727 (n_htail=3, hist_complete=4431), M=8, nb_blk_limit=4432 (< 4433),
    //     row 7 ({0,1,3,6,7}, n_extra_node_w=2) given block 4432 (< hist_complete + 2, >= nb_blk_limit).
    const c_lim_clip = try runTreeParityCase(&ctx, alloc, 17727, 8, true, 4432, null, .{ .row = 7, .slot = 511, .block_id = 4432 }, false);
    std.debug.print("[qsa-decode-tree-parity] tree nb_blk_limit clip (b=4432 vs lim=4432): rows={d}/8 m1_diffs={d}\n", .{ c_lim_clip.rows_compared, c_lim_clip.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 8), c_lim_clip.rows_compared);
    try std.testing.expectEqual(@as(usize, 0), c_lim_clip.m1_exact_diffs);

    // 6c. Linear nb_blk_limit clip: p0=17727 (n_htail=3, hist_complete=4431), M=6, nb_blk_limit=4432,
    //     row 5 (tok_end_lin=17733, 4432*4=17728 < tok_end_lin) given block 4432 (>= nb_blk_limit).
    const c_lin_clip = try runTreeParityCase(&ctx, alloc, 17727, 6, false, 4432, null, .{ .row = 5, .slot = 511, .block_id = 4432 }, false);
    std.debug.print("[qsa-decode-tree-parity] linear nb_blk_limit clip (b=4432 vs lim=4432): rows={d}/6 m1_diffs={d}\n", .{ c_lin_clip.rows_compared, c_lin_clip.m1_exact_diffs });
    try std.testing.expectEqual(@as(u32, 6), c_lin_clip.rows_compared);
    try std.testing.expectEqual(@as(usize, 0), c_lin_clip.m1_exact_diffs);

    // 7. Four LIVE GPU shader mutants via `gpu_gate_harness.runGpuMutantSuite` (dual-sentinel positive
    //    controls + compiled mutated Metal PSOs killed on live GPU).
    try runLiveShaderMutant(&ctx, alloc, "tree_drop_nb_blk_limit", 17727, 8, true, 4432, .{ .row = 7, .slot = 511, .block_id = 4432 }, .{
        .name = "drop_tree_nb_blk_limit",
        .site_class = .bounds,
        .needle = "if (b_id < hist_complete + n_extra_node_w && b_id < nb_blk_limit)",
        .replacement = "if (b_id < hist_complete + n_extra_node_w)",
    });
    try runLiveShaderMutant(&ctx, alloc, "tree_drop_row_extra_bound", 17724, 8, true, 4432, .{ .row = 0, .slot = 511, .block_id = 4431 }, .{
        .name = "drop_tree_row_extra_bound",
        .site_class = .bounds,
        .needle = "if (b_id < hist_complete + n_extra_node_w && b_id < nb_blk_limit)",
        .replacement = "if (b_id < nb_blk_limit)",
    });
    try runLiveShaderMutant(&ctx, alloc, "linear_drop_nb_blk_limit", 17727, 6, false, 4432, .{ .row = 5, .slot = 511, .block_id = 4432 }, .{
        .name = "drop_linear_nb_blk_limit",
        .site_class = .bounds,
        .needle = "b_ok = (b_id >= 0) && (b_id < nb_blk_limit);",
        .replacement = "b_ok = (b_id >= 0);",
    });
    try runLiveShaderMutant(&ctx, alloc, "tree_corrupt_nth_set_bit16", 17725, 8, true, 4433, null, .{
        .name = "corrupt_nth_set_bit16_step2",
        .site_class = .indexing,
        .needle = "if (ai >= c) { ai -= c; idx += 2; m >>= 2; }",
        .replacement = "if (ai > c) { ai -= c; idx += 2; m >>= 2; }",
    });
}

fn runM1OverlayParityCase(
    ctx: *qs.Context,
    alloc: std.mem.Allocator,
    p0: u32,
    n_ovlp: u32,
) !ParityOutcome {
    const hist_complete: u32 = p0 / RATIO;
    const n_htail: u32 = p0 % RATIO;
    const n_extra: u32 = (n_htail + n_ovlp) / RATIO;
    const nb_blk_limit: u32 = hist_complete + n_extra;
    const kv_cap: u32 = ((p0 + n_ovlp + 63) / 64) * 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var arena = try ctx.createArena(256 * 1024 * 1024);
    defer arena.deinit();

    const q = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    const k_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const v_hist = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(kv_cap), @intCast(HD) }, .bfloat16);
    const nk = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(n_ovlp), @intCast(HD) }, .bfloat16);
    const nv = try arena.allocTensor(&.{ 1, @intCast(HKV), @intCast(n_ovlp), @intCast(HD) }, .bfloat16);
    const blocks = try arena.allocTensor(&.{ 1, 1, @intCast(KB) }, .int32);
    const ancb = try arena.allocTensor(&.{1}, .uint32);
    const pacc = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(NS_TREE), @intCast(HD) }, .float32);
    const pml = try arena.allocTensor(&.{ 1, @intCast(HQ), @intCast(NS_TREE), 2 }, .float32);
    const out_tree = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);

    const anc_host = ancb.hostSlice(u32).?;
    anc_host[0] = (@as(u32, 1) << @intCast(n_ovlp)) - 1;
    fillTreeBlocksPerRow(blocks.hostSlice(i32).?, p0, 1, anc_host, true, nb_blk_limit, 0xa100 + p0 * 16 + n_ovlp, null);

    var extra_blocks_seen: u32 = 0;
    for (blocks.hostSlice(i32).?) |b_id| {
        if (b_id >= @as(i32, @intCast(hist_complete)) and b_id != 0x7fffffff) extra_blocks_seen += 1;
    }

    fillBf16Prng(q.hostSlice(u16).?, 0xb100 + p0 + n_ovlp, 0.75);
    fillBf16Prng(nk.hostSlice(u16).?, 0xc100 + p0 + n_ovlp, 0.65);
    fillBf16Prng(nv.hostSlice(u16).?, 0xd100 + p0 + n_ovlp, 0.65);
    fillBf16Prng(k_hist.hostSlice(u16).?, 0xe100 + p0 + n_ovlp, 0.5);
    fillBf16Prng(v_hist.hostSlice(u16).?, 0xf100 + p0 + n_ovlp, 0.5);

    const plan = try turbonax_qsa.QsaDecodeTreeSplitPlan.init(p0, 1, n_ovlp, nb_blk_limit, true, KB, RATIO);
    const gate_ones = try arena.allocTensor(&.{ 1, @intCast(HQ * HD) }, .bfloat16);
    @memset(gate_ones.hostSlice(u16).?, 0x3F80);
    const out_tree_mg = try arena.allocTensor(&.{ 1, @intCast(HQ * HD) }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodePartsTree(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k_hist, .v = v_hist, .nk = nk, .nv = nv, .blocks = blocks, .ancb = ancb,
            .pacc = pacc, .pml = pml, .scale = scale, .plan = plan,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMergeGate(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc, .pml = pml, .gate_in = gate_ones, .out = out_tree_mg, .epilogue = .bf16, .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }
    _ = out_tree;

    const got_copy = try alloc.dupe(u16, out_tree_mg.hostSlice(u16).?);
    defer alloc.free(got_copy);

    // Materialize concatenated `[k_hist[0..p0); nk[0..n_ovlp)]` and compare 0-ULP vs M=1 `encodeDecodeParts` + `encodeDecodeMerge`.
    const kf_all = k_hist.hostSlice(u16).?;
    const vf_all = v_hist.hostSlice(u16).?;
    const nk_all = nk.hostSlice(u16).?;
    const nv_all = nv.hostSlice(u16).?;
    for (0..n_ovlp) |u| {
        for (0..HKV) |hk| {
            const s_off = (hk * n_ovlp + u) * HD;
            const d_off = (hk * kv_cap + p0 + u) * HD;
            @memcpy(kf_all[d_off .. d_off + HD], nk_all[s_off .. s_off + HD]);
            @memcpy(vf_all[d_off .. d_off + HD], nv_all[s_off .. s_off + HD]);
        }
    }

    const k_len: u32 = p0 + n_ovlp;
    const plan1 = try turbonax_qsa.QsaDecodeSplitPlan.init(k_len, KB, RATIO);
    const pacc1 = try arena.allocTensor(&.{ @intCast(HQ), @intCast(plan1.n_splits), @intCast(HD) }, .float32);
    const pml1 = try arena.allocTensor(&.{ @intCast(HQ), @intCast(plan1.n_splits), 2 }, .float32);
    const out1 = try arena.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(HD) }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try turbonax_qsa.encodeDecodeParts(ctx.dev, &ctx.pipelines, &enc, .{
            .q = q, .k = k_hist, .v = v_hist, .blocks = blocks,
            .pacc = pacc1, .pml = pml1, .scale = scale, .plan = plan1,
        });
        enc.memoryBarrierBuffers();
        _ = try turbonax_qsa.encodeDecodeMerge(ctx.dev, &ctx.pipelines, &enc, .{
            .pacc = pacc1, .pml = pml1, .out = out1, .plan = plan1,
        });
        enc.end();
        _ = try cb.commitAndWait();
    }

    var exact_diffs: usize = 0;
    for (got_copy, out1.hostSlice(u16).?) |g, e| {
        if (g != e) exact_diffs += 1;
    }
    return .{
        .m1_exact_diffs = exact_diffs,
        .batched_exact_diffs = 0,
        .rows_compared = 1,
        .extra_blocks_seen = extra_blocks_seen,
    };
}

test "gpu-qsa-decode-tree-parity: m_rows=1 separate-KV overlay (n_ovlp 1..7 x all p0 % 4)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.SkipZigTest;

    // Boundary p0=2047 (hist_complete=511 < 512, crossing into extra blocks for n_ovlp=1..7 -> total_kv=2048..2054).
    for (1..8) |ov_u| {
        const n_ovlp: u32 = @intCast(ov_u);
        const res = try runM1OverlayParityCase(&ctx, alloc, 2047, n_ovlp);
        std.debug.print("[qsa-decode-tree-parity] m_rows=1 p0=2047 n_ovlp={d}: extra_blks={d} m1_diffs={d}\n", .{ n_ovlp, res.extra_blocks_seen, res.m1_exact_diffs });
        try std.testing.expect(res.extra_blocks_seen > 0);
        try std.testing.expectEqual(@as(usize, 0), res.m1_exact_diffs);
    }

    // All four p0 % 4 residues (0, 1, 2, 3) x all MTP overlay depths n_ovlp = 1..7 at 2K and 17.7K.
    for ([_]u32{ 2048, 2049, 2050, 2051, 17724, 17725, 17726, 17727 }) |p0| {
        for (1..8) |ov_u| {
            const n_ovlp: u32 = @intCast(ov_u);
            const expected_extra: u32 = ((p0 % RATIO) + n_ovlp) / RATIO;
            const res = try runM1OverlayParityCase(&ctx, alloc, p0, n_ovlp);
            try std.testing.expectEqual(@as(u32, 1), res.rows_compared);
            if (expected_extra > 0) try std.testing.expectEqual(expected_extra, res.extra_blocks_seen);
            try std.testing.expectEqual(@as(usize, 0), res.m1_exact_diffs);
        }
    }
    std.debug.print("[qsa-decode-tree-parity] m_rows=1 overlay sweep PASS: 63 cases (p0%4=0..3 x n_ovlp=1..7 + p0=2047 boundary), 0 ULP diffs\n", .{});
}
