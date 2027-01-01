// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, Neighbor-Invariance, NaN-Isolation, Live-Mutant & PairedGate Suite
//! for Pooled / Packed-Ragged Multi-Request DFlash2 Draft Forward & Selector (PR 1):
//!   1. `encodeQkvNormRopeRaggedWithPso` (`dflash2_qkv_norm_rope_ragged_bf16`, `kPosMode = 1`)
//!   2. `encodeDynConvRaggedWithPso` (`dflash2_dyn_conv_v2_s0_ragged_bf16`, stage 0 only)
//!   3. `encodeAttnPartPoolWithPso` + `encodeAttnMergeWithPso` (split-K `splits >= 2`, 0-ULP vs solo)
//!   4. `encodeEdgesProbsBatchWithPso` (`dflash2_edges_probs_batch_bf16`)
//!
//! Bit reference: independent `N` solo runs on `main`'s served `turbonax_dflash2` encoders matching
//! `qwen4`'s `src/shared/drafter_dflash2.zig` consumer call path (`planDraftAttn`, `anchor_pos`,
//! `l_len = lb_len = req.rows`, `edges_probs`).
//! Speed reference: `N`x solo launches and verbatim `CommunityServe/plugins@e5746bb3`
//! `DFLASH_ATTN_POOL_PART_SP_SOURCE` (under `microbench_core.PairedGate`, driven by `paired.py`).

const std = @import("std");
const qs = @import("quicksilver");
const dflash2 = @import("turbonax_dflash2");
const req_table = dflash2.request_table;
const gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");
const mb = @import("microbench_core");

const H: usize = dflash2.graphs.SUPPORTED_HIDDEN; // 2048
const HQ: usize = dflash2.graphs.SUPPORTED_HQ; // 16
const HKV: usize = dflash2.graphs.SUPPORTED_HKV; // 2
const D: usize = dflash2.graphs.SUPPORTED_HEAD_DIM; // 128
const CONV_KS: usize = dflash2.graphs.SUPPORTED_CONV_KS; // 2
const CONV_G: usize = dflash2.graphs.SUPPORTED_CONV_GROUPS; // 128
const RANK: usize = dflash2.graphs.SUPPORTED_SELECTOR_RANK; // 256
const RING_CAP: u32 = dflash2.graphs.SUPPORTED_WINDOW; // 2048

const Rng = struct {
    s: u64,
    fn nextU32(self: *Rng) u32 {
        self.s = self.s *% 6364136223846793005 +% 1442695040888963407;
        return @truncate(self.s >> 32);
    }
    fn nextF32(self: *Rng, scale: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(self.nextU32() & 0xFFFF)) / 32768.0 - 1.0;
        return u * scale;
    }
};

fn fillBf16(t: qs.Tensor, rng: *Rng, scale: f32) !void {
    const s = t.hostSlice(u16) orelse return error.NullHostSlice;
    for (s) |*v| v.* = harness.f32ToBf16Bits(rng.nextF32(scale));
}

fn fillF32(t: qs.Tensor, rng: *Rng, scale: f32) !void {
    const s = t.hostSlice(f32) orelse return error.NullHostSlice;
    for (s) |*v| v.* = rng.nextF32(scale);
}

fn fillPosWeightBf16(t: qs.Tensor, rng: *Rng) !void {
    const s = t.hostSlice(u16) orelse return error.NullHostSlice;
    for (s) |*v| v.* = harness.f32ToBf16Bits(0.75 + 0.5 * @abs(rng.nextF32(1.0)));
}

fn expectSlicesEqualU16(label: []const u8, got: []const u16, want: []const u16) !void {
    if (got.len != want.len) return error.LengthMismatch;
    for (got, want, 0..) |g, w, idx| {
        if (g != w) {
            std.debug.print("[DFLASH2-POOL-PARITY] {s} mismatch at {d}: got=0x{x:0>4} ({d:.6}) want=0x{x:0>4} ({d:.6})\n", .{
                label, idx, g, harness.bf16BitsToF32(g), w, harness.bf16BitsToF32(w),
            });
            return error.ParityMismatch;
        }
    }
}

fn expectSlicesEqualF32Bits(label: []const u8, got: []const f32, want: []const f32) !void {
    if (got.len != want.len) return error.LengthMismatch;
    for (got, want, 0..) |g, w, idx| {
        const gb: u32 = @bitCast(g);
        const wb: u32 = @bitCast(w);
        if (gb != wb) {
            std.debug.print("[DFLASH2-POOL-PARITY] {s} mismatch at {d}: got=0x{x:0>8} ({d:.6}) want=0x{x:0>8} ({d:.6})\n", .{
                label, idx, gb, g, wb, w,
            });
            return error.ParityMismatch;
        }
    }
}

fn hasNonFiniteBf16(s: []const u16) bool {
    for (s) |b| {
        if ((b & 0x7F80) == 0x7F80) return true;
    }
    return false;
}

fn hasNonFiniteF32(s: []const f32) bool {
    for (s) |x| {
        if (!std.math.isFinite(x)) return true;
    }
    return false;
}

fn runQkvNormRopeParityCase(
    ctx: *qs.Context,
    arena: *qs.Arena,
    places: u32,
    requests: []const req_table.Request,
    total_rows: u32,
    seed: u64,
) !void {
    const mark = arena.offset;
    defer arena.offset = mark;

    var rng: Rng = .{ .s = seed };
    const tr: usize = total_rows;
    const qkv_cols: usize = (HQ + 2 * HKV) * D;
    const eps: f32 = 1e-6;
    const rope_theta: f32 = 10_000_000.0;

    const qkv = try arena.allocTensor(&.{ @intCast(tr), @intCast(qkv_cols) }, .bfloat16);
    const q_norm = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
    const k_norm = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
    const pos_arr = try arena.allocTensor(&.{@intCast(tr)}, .int32);
    const q_out = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
    const k_out = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
    const v_out = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);

    try fillBf16(qkv, &rng, 1.5);
    try fillPosWeightBf16(q_norm, &rng);
    try fillPosWeightBf16(k_norm, &rng);
    @memset(pos_arr.hostSlice(i32).?, 0x7F7F7F7F);

    const ragged_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_ragged_bundle);
    const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_bundle);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try dflash2.encodeQkvNormRopeRaggedWithPso(&enc, ragged_pso, .{
        .requests = requests,
        .places = places,
        .total_rows = total_rows,
        .eps = eps,
        .rope_theta = rope_theta,
    }, qkv, q_norm, k_norm, pos_arr, q_out, k_out, v_out);
    enc.end();
    _ = try cb.commitAndWait();

    const pos_host = pos_arr.hostSlice(i32).?;
    for (requests) |r| {
        for (0..r.rows) |t| {
            try std.testing.expectEqual(@as(i32, @intCast(r.pos + @as(u32, @intCast(t)))), pos_host[r.row0 + t]);
        }
    }

    const qkv_all = qkv.hostSlice(u16).?;
    const q_got = q_out.hostSlice(u16).?;
    const k_got = k_out.hostSlice(u16).?;
    const v_got = v_out.hostSlice(u16).?;
    for (requests) |r| {
        const smark = arena.offset;
        defer arena.offset = smark;
        const ql: usize = r.rows;
        const s_qkv = try arena.allocTensor(&.{ @intCast(ql), @intCast(qkv_cols) }, .bfloat16);
        const s_pos = try arena.allocTensor(&.{1}, .int32);
        const s_q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(ql), @intCast(D) }, .bfloat16);
        const s_k = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);
        const s_v = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);

        @memcpy(s_qkv.hostSlice(u16).?, qkv_all[@as(usize, r.row0) * qkv_cols .. (@as(usize, r.row0) + ql) * qkv_cols]);
        s_pos.hostSlice(i32).?[0] = @intCast(r.pos);

        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeQkvNormRopeWithPso(&senc, solo_pso, .{
            .q_len = r.rows,
            .eps = eps,
            .rope_theta = rope_theta,
        }, s_qkv, q_norm, k_norm, s_pos, s_q, s_k, s_v);
        senc.end();
        _ = try scb.commitAndWait();

        const sq = s_q.hostSlice(u16).?;
        const sk = s_k.hostSlice(u16).?;
        const sv = s_v.hostSlice(u16).?;
        for (0..HQ) |h_idx| {
            const g_off = (h_idx * tr + @as(usize, r.row0)) * D;
            const w_off = h_idx * ql * D;
            try expectSlicesEqualU16("qkv_norm_rope.q", q_got[g_off .. g_off + ql * D], sq[w_off .. w_off + ql * D]);
        }
        for (0..HKV) |kh| {
            const g_off = (kh * tr + @as(usize, r.row0)) * D;
            const w_off = kh * ql * D;
            try expectSlicesEqualU16("qkv_norm_rope.k", k_got[g_off .. g_off + ql * D], sk[w_off .. w_off + ql * D]);
            try expectSlicesEqualU16("qkv_norm_rope.v", v_got[g_off .. g_off + ql * D], sv[w_off .. w_off + ql * D]);
        }
    }
}

fn runDynConvParityCase(
    ctx: *qs.Context,
    arena: *qs.Arena,
    places: u32,
    requests: []const req_table.Request,
    total_rows: u32,
    seed: u64,
) !void {
    const mark = arena.offset;
    defer arena.offset = mark;

    var rng: Rng = .{ .s = seed };
    const tr: usize = total_rows;
    const dyn_row: usize = 2 * CONV_KS * CONV_G;

    const x = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
    const dyn_flat = try arena.allocTensor(&.{ @intCast(tr * 2 * CONV_KS), @intCast(CONV_G) }, .bfloat16);
    const base = try arena.allocTensor(&.{ @intCast(2 * CONV_KS), @intCast(H) }, .bfloat16);
    const row_pos = try arena.allocTensor(&.{@intCast(tr)}, .uint32);
    const y = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);

    try fillBf16(x, &rng, 1.5);
    try fillBf16(dyn_flat, &rng, 0.5);
    try fillBf16(base, &rng, 0.5);
    @memset(row_pos.hostSlice(u32).?, 0xDEADBEEF);

    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dyn_conv_s0_ragged_bundle);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try dflash2.encodeDynConvRaggedWithPso(&enc, pso, .{
        .requests = requests,
        .places = places,
        .total_rows = total_rows,
    }, x, dyn_flat, base, row_pos, y);
    enc.end();
    _ = try cb.commitAndWait();

    const rp = row_pos.hostSlice(u32).?;
    for (requests) |r| {
        for (0..r.rows) |t| try std.testing.expectEqual(@as(u32, @intCast(t)), rp[r.row0 + t]);
    }

    const x_all = x.hostSlice(u16).?;
    const df_all = dyn_flat.hostSlice(u16).?;
    const y_got = y.hostSlice(u16).?;
    for (requests) |r| {
        const smark = arena.offset;
        defer arena.offset = smark;
        const ql: usize = r.rows;
        const sx = try arena.allocTensor(&.{ @intCast(ql), @intCast(H) }, .bfloat16);
        const sdf = try arena.allocTensor(&.{ @intCast(ql * 2 * CONV_KS), @intCast(CONV_G) }, .bfloat16);
        const sy = try arena.allocTensor(&.{ @intCast(ql), @intCast(H) }, .bfloat16);

        @memcpy(sx.hostSlice(u16).?, x_all[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H]);
        @memcpy(sdf.hostSlice(u16).?, df_all[@as(usize, r.row0) * dyn_row .. (@as(usize, r.row0) + ql) * dyn_row]);

        const solo_bundle = try dflash2.dynConvBundleFor(0, r.rows);
        const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, solo_bundle);
        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeDynConvWithPso(&senc, solo_pso, .{
            .l_len = r.rows,
            .lb_len = r.rows,
            .stage = 0,
        }, sx, sdf, base, null, sy);
        senc.end();
        _ = try scb.commitAndWait();

        try expectSlicesEqualU16("dyn_conv_s0_ragged", y_got[@as(usize, r.row0) * H .. (@as(usize, r.row0) + ql) * H], sy.hostSlice(u16).?);
    }
}

fn runAttnPoolParityCase(
    ctx: *qs.Context,
    arena: *qs.Arena,
    places: u32,
    requests: []const req_table.Request,
    attn_reqs: []const dflash2.AttnPoolReqMeta,
    total_rows: u32,
    ring_cap: u32,
    seed: u64,
) !void {
    const mark = arena.offset;
    defer arena.offset = mark;

    var rng: Rng = .{ .s = seed };
    const tr: usize = total_rows;
    const b_cnt: usize = requests.len;

    const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
    const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
    const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
    const k_pool = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(ring_cap), @intCast(D) }, .bfloat16);
    const v_pool = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(ring_cap), @intCast(D) }, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(req_table.WORDS) }, .uint32);
    const am_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
    const out = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);

    try fillBf16(q, &rng, 0.8);
    try fillBf16(kb, &rng, 0.8);
    try fillBf16(vb, &rng, 0.8);
    try fillBf16(k_pool, &rng, 0.8);
    try fillBf16(v_pool, &rng, 0.8);
    @memset(rt_t.hostSlice(u32).?, 0xDEADBEEF);
    @memset(am_t.hostSlice(i32).?, -999);

    const plan = try dflash2.planAttnPoolSplits(requests, attn_reqs, ring_cap, 0);
    const spec: dflash2.AttnPartPoolSpec = .{
        .requests = requests,
        .attn_reqs = attn_reqs,
        .places = places,
        .total_rows = total_rows,
        .ring_cap = ring_cap,
        .window = ring_cap,
        .splits_cfg = 0,
        .is_causal = true,
    };

    const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_pool_bundle);
    const merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);
    const part = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), @intCast(D) }, .float32);
    const ml = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), 2 }, .float32);
    @memset(part.hostSlice(f32).?, std.math.nan(f32));
    @memset(ml.hostSlice(f32).?, std.math.nan(f32));

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try dflash2.encodeAttnPartPoolWithPso(&enc, pool_pso, spec, q, kb, vb, k_pool, v_pool, rt_t, am_t, part, ml);
    enc.memoryBarrierBuffers();
    try dflash2.encodeAttnMergeWithPso(&enc, merge_pso, .{
        .splits = plan.max_splits,
        .rows = total_rows * dflash2.graphs.SUPPORTED_HQ,
    }, part, ml, out);
    enc.end();
    _ = try cb.commitAndWait();

    const rt_words = rt_t.hostSlice(u32).?;
    const am_words = am_t.hostSlice(i32).?;
    for (requests, attn_reqs, 0..) |r, m, bi| {
        try std.testing.expectEqual(r.place, rt_words[bi * 4 + 0]);
        try std.testing.expectEqual(r.row0, rt_words[bi * 4 + 1]);
        try std.testing.expectEqual(r.rows, rt_words[bi * 4 + 2]);
        try std.testing.expectEqual(@as(i32, @intCast(m.ctx_start)), am_words[bi * 4 + 0]);
        try std.testing.expectEqual(@as(i32, @intCast(m.eff_ctx_len)), am_words[bi * 4 + 1]);
    }

    const solo_part_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_bundle);
    const solo_merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);
    const q_all = q.hostSlice(u16).?;
    const kb_all = kb.hostSlice(u16).?;
    const vb_all = vb.hostSlice(u16).?;
    const kp_all = k_pool.hostSlice(u16).?;
    const vp_all = v_pool.hostSlice(u16).?;
    const out_got = out.hostSlice(u16).?;
    const place_kv_elems: usize = HKV * @as(usize, ring_cap) * D;

    for (requests, attn_reqs) |r, m| {
        const smark = arena.offset;
        defer arena.offset = smark;
        const ql: usize = r.rows;
        const sp = try dflash2.planAttnSplits(m.eff_ctx_len + r.rows, 0);
        const s_splits: u32 = @max(@as(u32, 2), sp.splits);

        const sq = try arena.allocTensor(&.{ @intCast(HQ), @intCast(ql), @intCast(D) }, .bfloat16);
        const skb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);
        const svb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);
        const skc = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ring_cap), @intCast(D) }, .bfloat16);
        const svc = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ring_cap), @intCast(D) }, .bfloat16);
        const smeta = try arena.allocTensor(&.{5}, .int32);
        const spart = try arena.allocTensor(&.{ @intCast(s_splits), @intCast(ql * HQ), @intCast(D) }, .float32);
        const sml = try arena.allocTensor(&.{ @intCast(s_splits), @intCast(ql * HQ), 2 }, .float32);
        const sout = try arena.allocTensor(&.{ @intCast(ql), @intCast(HQ * D) }, .bfloat16);

        const sq_s = sq.hostSlice(u16).?;
        for (0..HQ) |h_idx| {
            const g_off = (h_idx * tr + @as(usize, r.row0)) * D;
            @memcpy(sq_s[h_idx * ql * D .. (h_idx + 1) * ql * D], q_all[g_off .. g_off + ql * D]);
        }
        const skb_s = skb.hostSlice(u16).?;
        const svb_s = svb.hostSlice(u16).?;
        for (0..HKV) |kh| {
            const g_off = (kh * tr + @as(usize, r.row0)) * D;
            @memcpy(skb_s[kh * ql * D .. (kh + 1) * ql * D], kb_all[g_off .. g_off + ql * D]);
            @memcpy(svb_s[kh * ql * D .. (kh + 1) * ql * D], vb_all[g_off .. g_off + ql * D]);
        }
        const p_off = @as(usize, r.place) * place_kv_elems;
        @memcpy(skc.hostSlice(u16).?, kp_all[p_off .. p_off + place_kv_elems]);
        @memcpy(svc.hostSlice(u16).?, vp_all[p_off .. p_off + place_kv_elems]);
        const sm = smeta.hostSlice(i32).?;
        sm[0] = @intCast(m.ctx_start);
        sm[1] = @intCast(m.eff_ctx_len);
        sm[2] = @intCast(ring_cap);
        sm[3] = @intCast(sp.kps);
        sm[4] = @intCast(ring_cap);

        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeAttnPartWithPso(&senc, solo_part_pso, .{
            .q_len = r.rows,
            .cap = ring_cap,
            .splits = s_splits,
            .is_causal = true,
        }, sq, skb, svb, skc, svc, smeta, spart, sml);
        senc.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&senc, solo_merge_pso, .{
            .splits = s_splits,
            .rows = r.rows * dflash2.graphs.SUPPORTED_HQ,
        }, spart, sml, sout);
        senc.end();
        _ = try scb.commitAndWait();

        try expectSlicesEqualU16(
            "attn_part_pool",
            out_got[@as(usize, r.row0) * HQ * D .. (@as(usize, r.row0) + ql) * HQ * D],
            sout.hostSlice(u16).?,
        );
    }
}

fn runEdgesProbsBatchParityCase(
    ctx: *qs.Context,
    arena: *qs.Arena,
    places: u32,
    requests: []const req_table.Request,
    total_draft_rows: u32,
    k_sel: u32,
    vocab_size: u32,
    true_mass: bool,
    seed: u64,
) !void {
    const mark = arena.offset;
    defer arena.offset = mark;

    var rng: Rng = .{ .s = seed };
    const tr: usize = total_draft_rows;
    const k: usize = k_sel;
    const b_cnt: usize = requests.len;

    const cands = try arena.allocTensor(&.{@intCast(tr * k)}, .int32);
    const unary = try arena.allocTensor(&.{@intCast(tr * k)}, .float32);
    const hp = try arena.allocTensor(&.{ @intCast(tr), @intCast(RANK) }, .bfloat16);
    const pred = try arena.allocTensor(&.{ @intCast(vocab_size), @intCast(RANK) }, .bfloat16);
    const succ = try arena.allocTensor(&.{ @intCast(vocab_size), @intCast(RANK) }, .bfloat16);
    const anchors = try arena.allocTensor(&.{@intCast(b_cnt)}, .int32);
    const rt_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(req_table.WORDS) }, .uint32);
    const probs = try arena.allocTensor(&.{ @intCast(tr), @intCast(k), @intCast(k) }, .float32);

    const cs = cands.hostSlice(i32).?;
    for (cs, 0..) |*v, idx| {
        if (idx == 1) {
            v.* = @intCast(vocab_size + 5);
        } else if (idx == 2) {
            v.* = -3;
        } else {
            v.* = @intCast(rng.nextU32() % vocab_size);
        }
    }
    try fillF32(unary, &rng, 2.0);
    for (unary.hostSlice(f32).?) |*u| u.* -= 3.5;
    try fillBf16(hp, &rng, 0.8);
    try fillBf16(pred, &rng, 0.8);
    try fillBf16(succ, &rng, 0.8);
    for (anchors.hostSlice(i32).?, 0..) |*a, bi| {
        a.* = if (bi == 1) @intCast(vocab_size) else @intCast(rng.nextU32() % vocab_size);
    }
    @memset(rt_t.hostSlice(u32).?, 0xCAFEBABE);

    const batch_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_batch_bundle);
    const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_bundle);
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try dflash2.encodeEdgesProbsBatchWithPso(&enc, batch_pso, .{
        .requests = requests,
        .places = places,
        .total_draft_rows = total_draft_rows,
        .k_sel = k_sel,
        .vocab_size = vocab_size,
        .true_mass = true_mass,
    }, cands, unary, hp, pred, succ, anchors, rt_t, probs);
    enc.end();
    _ = try cb.commitAndWait();

    const rt_w = rt_t.hostSlice(u32).?;
    for (requests, 0..) |r, bi| {
        try std.testing.expectEqual(r.place, rt_w[bi * 4 + 0]);
        try std.testing.expectEqual(r.row0, rt_w[bi * 4 + 1]);
        try std.testing.expectEqual(r.rows, rt_w[bi * 4 + 2]);
    }

    const u_all = unary.hostSlice(f32).?;
    const hp_all = hp.hostSlice(u16).?;
    const anc_all = anchors.hostSlice(i32).?;
    const p_got = probs.hostSlice(f32).?;
    for (requests, 0..) |r, bi| {
        const smark = arena.offset;
        defer arena.offset = smark;
        const nr: usize = r.rows;
        const sc = try arena.allocTensor(&.{@intCast(nr * k)}, .int32);
        const su = try arena.allocTensor(&.{@intCast(nr * k)}, .float32);
        const shp = try arena.allocTensor(&.{ @intCast(nr), @intCast(RANK) }, .bfloat16);
        const sa = try arena.allocTensor(&.{1}, .int32);
        const sp = try arena.allocTensor(&.{ @intCast(nr), @intCast(k), @intCast(k) }, .float32);

        @memcpy(sc.hostSlice(i32).?, cs[@as(usize, r.row0) * k .. (@as(usize, r.row0) + nr) * k]);
        @memcpy(su.hostSlice(f32).?, u_all[@as(usize, r.row0) * k .. (@as(usize, r.row0) + nr) * k]);
        @memcpy(shp.hostSlice(u16).?, hp_all[@as(usize, r.row0) * RANK .. (@as(usize, r.row0) + nr) * RANK]);
        sa.hostSlice(i32).?[0] = anc_all[bi];

        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeEdgesProbsWithPso(&senc, solo_pso, .{
            .r = r.rows,
            .k_sel = k_sel,
            .vocab_size = vocab_size,
            .true_mass = true_mass,
        }, sc, su, shp, pred, succ, sa, sp);
        senc.end();
        _ = try scb.commitAndWait();

        try expectSlicesEqualF32Bits(
            "edges_probs_batch",
            p_got[@as(usize, r.row0) * k * k .. (@as(usize, r.row0) + nr) * k * k],
            sp.hostSlice(f32).?,
        );
    }
}

test "gpu-dflash2-pool-parity: 1. 0-ULP parity vs N solo qwen4 calls across B=1,4,16,64" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    // B = 1 (place 0, P = 1)
    const req1 = [_]req_table.Request{
        .{ .place = 0, .row0 = 0, .rows = 4, .pos = 128 },
    };
    const am1 = [_]dflash2.AttnPoolReqMeta{
        .{ .ctx_start = 2040, .eff_ctx_len = 128 },
    };
    try runQkvNormRopeParityCase(&ctx, &arena, 1, &req1, 4, 0x101);
    try runDynConvParityCase(&ctx, &arena, 1, &req1, 4, 0x102);
    try runAttnPoolParityCase(&ctx, &arena, 1, &req1, &am1, 4, RING_CAP, 0x104);
    const ereq1 = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 3, .pos = 0 }};
    try runEdgesProbsBatchParityCase(&ctx, &arena, 1, &ereq1, 3, 16, 256, true, 0x106);

    // B = 4: mixed ragged rows {2, 8, 4, 3}, mixed ctx {0, 12, 300 wrap, 2040}, non-contiguous places in P = 8
    const req4 = [_]req_table.Request{
        .{ .place = 5, .row0 = 0, .rows = 2, .pos = 0 },
        .{ .place = 1, .row0 = 2, .rows = 8, .pos = 12 },
        .{ .place = 7, .row0 = 10, .rows = 4, .pos = 5000 },
        .{ .place = 2, .row0 = 14, .rows = 3, .pos = 16384 },
    };
    const am4 = [_]dflash2.AttnPoolReqMeta{
        .{ .ctx_start = 0, .eff_ctx_len = 0 },
        .{ .ctx_start = 4, .eff_ctx_len = 12 },
        .{ .ctx_start = 2030, .eff_ctx_len = 300 },
        .{ .ctx_start = 100, .eff_ctx_len = 2040 },
    };
    try runQkvNormRopeParityCase(&ctx, &arena, 8, &req4, 17, 0x201);
    try runDynConvParityCase(&ctx, &arena, 8, &req4, 17, 0x202);
    try runAttnPoolParityCase(&ctx, &arena, 8, &req4, &am4, 17, RING_CAP, 0x204);
    const ereq4 = [_]req_table.Request{
        .{ .place = 5, .row0 = 0, .rows = 1, .pos = 0 },
        .{ .place = 1, .row0 = 1, .rows = 7, .pos = 0 },
        .{ .place = 7, .row0 = 8, .rows = 3, .pos = 0 },
        .{ .place = 2, .row0 = 11, .rows = 2, .pos = 0 },
    };
    try runEdgesProbsBatchParityCase(&ctx, &arena, 8, &ereq4, 13, 16, 256, false, 0x206);
    try runEdgesProbsBatchParityCase(&ctx, &arena, 8, &ereq4, 13, 64, 512, true, 0x207);

    // B = 16: ragged rows 2..8, mixed ctx (0..2040) in P = 20
    var req16: [16]req_table.Request = undefined;
    var am16: [16]dflash2.AttnPoolReqMeta = undefined;
    var ereq16: [16]req_table.Request = undefined;
    var off16: u32 = 0;
    var eoff16: u32 = 0;
    const widths = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 4 };
    const ctxs = [_]u32{ 0, 15, 32, 64, 127, 512, 1024, 2040 };
    for (0..16) |i| {
        const w = widths[i % widths.len];
        const c = ctxs[i % ctxs.len];
        const pl: u32 = @intCast((i * 3 + 1) % 20);
        req16[i] = .{ .place = pl, .row0 = off16, .rows = w, .pos = c + @as(u32, @intCast(i * 17)) };
        am16[i] = .{ .ctx_start = if (c == 0) 0 else @intCast((2048 - 13 + i * 29) % 2048), .eff_ctx_len = c };
        ereq16[i] = .{ .place = pl, .row0 = eoff16, .rows = w - 1, .pos = 0 };
        off16 += w;
        eoff16 += w - 1;
    }
    try runQkvNormRopeParityCase(&ctx, &arena, 20, &req16, off16, 0x301);
    try runDynConvParityCase(&ctx, &arena, 20, &req16, off16, 0x302);
    try runAttnPoolParityCase(&ctx, &arena, 20, &req16, &am16, off16, RING_CAP, 0x304);
    try runEdgesProbsBatchParityCase(&ctx, &arena, 20, &ereq16, eoff16, 16, 256, true, 0x306);

    // B = 64: scale proof above 16 (ring_cap = 256, mixed ragged rows 2..8, wraparound & mixed splits)
    var req64: [64]req_table.Request = undefined;
    var am64: [64]dflash2.AttnPoolReqMeta = undefined;
    var off64: u32 = 0;
    for (0..64) |i| {
        const w: u32 = 2 + @as(u32, @intCast(i % 7));
        const c: u32 = if (i % 8 == 0) 0 else @as(u32, @intCast((i * 19) % 248));
        const pl: u32 = @intCast((i * 5 + 3) % 64);
        req64[i] = .{ .place = pl, .row0 = off64, .rows = w, .pos = c };
        am64[i] = .{ .ctx_start = if (c == 0) 0 else @intCast((256 - 7 + i * 11) % 256), .eff_ctx_len = c };
        off64 += w;
    }
    try runAttnPoolParityCase(&ctx, &arena, 64, &req64, &am64, off64, 256, 0x401);

    // Mixed-splits -0.0 preservation check (claude-review-kernels point b):
    // Short-context request (eff_ctx_len=0 -> splits_i=1, V = -0.0) in the same launch as a
    // long-context request (eff_ctx_len=2040 -> splits_i=33, max_splits=33). Inactive splits write
    // ml={-1e30, 0}; merge must skip them so -0.0 (0x8000) is preserved bit-for-bit vs solo merge.
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        var rng: Rng = .{ .s = 0x403 };
        const mreqs = [_]req_table.Request{
            .{ .place = 1, .row0 = 0, .rows = 3, .pos = 0 }, // short: splits_i = 1
            .{ .place = 0, .row0 = 3, .rows = 4, .pos = 2040 }, // long: splits_i = 33
        };
        const mam = [_]dflash2.AttnPoolReqMeta{
            .{ .ctx_start = 0, .eff_ctx_len = 0 },
            .{ .ctx_start = 100, .eff_ctx_len = 2040 },
        };
        const mtr: usize = 7;
        const neg_zero_bf16: u16 = 0x8000;
        const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(mtr), @intCast(D) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(mtr), @intCast(D) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(mtr), @intCast(D) }, .bfloat16);
        const kp = try arena.allocTensor(&.{ 2, @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const vp = try arena.allocTensor(&.{ 2, @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ 2, @intCast(req_table.WORDS) }, .uint32);
        const am_t = try arena.allocTensor(&.{ 2, @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
        const out_pool = try arena.allocTensor(&.{ @intCast(mtr), @intCast(HQ * D) }, .bfloat16);
        try fillBf16(q, &rng, 0.7);
        try fillBf16(kb, &rng, 0.7);
        try fillBf16(vb, &rng, 0.7);
        try fillBf16(kp, &rng, 0.7);
        try fillBf16(vp, &rng, 0.7);
        // Force V = -0.0 on request 0 (rows 0..3) and its ring place 1.
        const vb_s = vb.hostSlice(u16).?;
        for (0..HKV) |kh| {
            @memset(vb_s[(kh * mtr + 0) * D .. (kh * mtr + 3) * D], neg_zero_bf16);
        }
        const vp_s = vp.hostSlice(u16).?;
        @memset(vp_s[HKV * RING_CAP * D .. 2 * HKV * RING_CAP * D], neg_zero_bf16);

        const plan = try dflash2.planAttnPoolSplits(&mreqs, &mam, RING_CAP, 0);
        try std.testing.expect(plan.max_splits > 2);
        const part = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(mtr * HQ), @intCast(D) }, .float32);
        const ml = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(mtr * HQ), 2 }, .float32);
        // Poison `part` and `ml` with NaN so any fold of an inactive split (`sp >= splits_i`,
        // where `attn_part_pool` leaves `part` untouched and writes `ml = {-1e30f, 0.0f}`)
        // would immediately propagate NaN into `out_pool`.
        @memset(part.hostSlice(f32).?, std.math.nan(f32));
        @memset(ml.hostSlice(f32).?, std.math.nan(f32));
        const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_pool_bundle);
        const merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);
        const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_bundle);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try dflash2.encodeAttnPartPoolWithPso(&enc, pool_pso, .{
            .requests = &mreqs,
            .attn_reqs = &mam,
            .places = 2,
            .total_rows = mtr,
            .ring_cap = RING_CAP,
            .window = RING_CAP,
            .splits_cfg = 0,
            .is_causal = true,
        }, q, kb, vb, kp, vp, rt_t, am_t, part, ml);
        enc.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&enc, merge_pso, .{
            .splits = plan.max_splits,
            .rows = mtr * dflash2.graphs.SUPPORTED_HQ,
        }, part, ml, out_pool);
        enc.end();
        _ = try cb.commitAndWait();

        // Confirm first inactive split `sp = s_splits0` (req 0 has splits_i = 2, launch has max_splits > 2)
        // wrote `ml = {-1e30, 0}` and left `part` NaN.
        const sp0 = try dflash2.planAttnSplits(mam[0].eff_ctx_len + mreqs[0].rows, 0);
        const s_splits0: u32 = @max(@as(u32, 2), sp0.splits);
        try std.testing.expect(plan.max_splits > s_splits0);
        const ml_s = ml.hostSlice(f32).?;
        const part_s = part.hostSlice(f32).?;
        const inact_row = @as(usize, s_splits0) * (mtr * HQ) + 0;
        try std.testing.expectEqual(@as(f32, -1e30), ml_s[inact_row * 2 + 0]);
        try std.testing.expectEqual(@as(f32, 0.0), ml_s[inact_row * 2 + 1]);
        try std.testing.expect(std.math.isNan(part_s[inact_row * D]));

        // Solo reference for request 0 (splits = 2 as qwen4 planDraftAttn runs).
        const sq0 = try arena.allocTensor(&.{ @intCast(HQ), 3, @intCast(D) }, .bfloat16);
        const skb0 = try arena.allocTensor(&.{ @intCast(HKV), 3, @intCast(D) }, .bfloat16);
        const svb0 = try arena.allocTensor(&.{ @intCast(HKV), 3, @intCast(D) }, .bfloat16);
        const skc0 = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const svc0 = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const smeta0 = try arena.allocTensor(&.{5}, .int32);
        const spart0 = try arena.allocTensor(&.{ @intCast(s_splits0), @intCast(3 * HQ), @intCast(D) }, .float32);
        const sml0 = try arena.allocTensor(&.{ @intCast(s_splits0), @intCast(3 * HQ), 2 }, .float32);
        const sout0 = try arena.allocTensor(&.{ 3, @intCast(HQ * D) }, .bfloat16);
        for (0..HQ) |h_idx| {
            @memcpy(sq0.hostSlice(u16).?[h_idx * 3 * D .. (h_idx + 1) * 3 * D], q.hostSlice(u16).?[(h_idx * mtr) * D .. (h_idx * mtr + 3) * D]);
        }
        for (0..HKV) |kh| {
            @memcpy(skb0.hostSlice(u16).?[kh * 3 * D .. (kh + 1) * 3 * D], kb.hostSlice(u16).?[(kh * mtr) * D .. (kh * mtr + 3) * D]);
            @memset(svb0.hostSlice(u16).?[kh * 3 * D .. (kh + 1) * 3 * D], neg_zero_bf16);
        }
        @memcpy(skc0.hostSlice(u16).?, kp.hostSlice(u16).?[HKV * RING_CAP * D .. 2 * HKV * RING_CAP * D]);
        @memset(svc0.hostSlice(u16).?, neg_zero_bf16);
        const sm0 = smeta0.hostSlice(i32).?;
        sm0[0] = 0;
        sm0[1] = 0;
        sm0[2] = @intCast(RING_CAP);
        sm0[3] = @intCast(sp0.kps);
        sm0[4] = @intCast(RING_CAP);
        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeAttnPartWithPso(&senc, solo_pso, .{ .q_len = 3, .cap = RING_CAP, .splits = s_splits0, .is_causal = true }, sq0, skb0, svb0, skc0, svc0, smeta0, spart0, sml0);
        senc.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&senc, merge_pso, .{ .splits = s_splits0, .rows = 3 * dflash2.graphs.SUPPORTED_HQ }, spart0, sml0, sout0);
        senc.end();
        _ = try scb.commitAndWait();

        const got0 = out_pool.hostSlice(u16).?[0 .. 3 * HQ * D];
        try expectSlicesEqualU16("attn_pool.mixed_splits.neg_zero", got0, sout0.hostSlice(u16).?);
        try std.testing.expect(!hasNonFiniteBf16(got0));
    }
}

test "gpu-dflash2-pool-parity: 2. neighbor invariance and NaN isolation across all 4 ops" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    var rng: Rng = .{ .s = 0x505 };

    const reqs = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 4, .pos = 40 },
        .{ .place = 1, .row0 = 4, .rows = 3, .pos = 80 }, // poisoned request (bi = 1, place = 1)
        .{ .place = 0, .row0 = 7, .rows = 5, .pos = 120 },
        .{ .place = 2, .row0 = 12, .rows = 2, .pos = 10 },
    };
    const am = [_]dflash2.AttnPoolReqMeta{
        .{ .ctx_start = 240, .eff_ctx_len = 64 },
        .{ .ctx_start = 250, .eff_ctx_len = 80 },
        .{ .ctx_start = 10, .eff_ctx_len = 120 },
        .{ .ctx_start = 0, .eff_ctx_len = 0 },
    };
    const tr: usize = 14;
    const rc: u32 = 256;
    const nan_bf16: u16 = 0x7FC0;

    // 2A. DynConv stage 0 NaN isolation
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const x = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        const df = try arena.allocTensor(&.{ @intCast(tr * 2 * CONV_KS), @intCast(CONV_G) }, .bfloat16);
        const base = try arena.allocTensor(&.{ @intCast(2 * CONV_KS), @intCast(H) }, .bfloat16);
        const rp = try arena.allocTensor(&.{@intCast(tr)}, .uint32);
        const y_clean = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        const y_nan = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        try fillBf16(x, &rng, 1.0);
        try fillBf16(df, &rng, 0.5);
        try fillBf16(base, &rng, 0.5);

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dyn_conv_s0_ragged_bundle);
        var cb1 = try ctx.beginCommandBuffer(false);
        var enc1 = try cb1.beginCompute();
        try dflash2.encodeDynConvRaggedWithPso(&enc1, pso, .{ .requests = &reqs, .places = 4, .total_rows = tr }, x, df, base, rp, y_clean);
        enc1.end();
        _ = try cb1.commitAndWait();

        x.hostSlice(u16).?[6 * H + 17] = nan_bf16;
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        try dflash2.encodeDynConvRaggedWithPso(&enc2, pso, .{ .requests = &reqs, .places = 4, .total_rows = tr }, x, df, base, rp, y_nan);
        enc2.end();
        _ = try cb2.commitAndWait();

        const yc = y_clean.hostSlice(u16).?;
        const yn = y_nan.hostSlice(u16).?;
        try std.testing.expect(hasNonFiniteBf16(yn[4 * H .. 7 * H]));
        try expectSlicesEqualU16("dyn_conv.nan.bi0", yn[0 .. 4 * H], yc[0 .. 4 * H]);
        try expectSlicesEqualU16("dyn_conv.nan.bi2", yn[7 * H .. 12 * H], yc[7 * H .. 12 * H]);
        try expectSlicesEqualU16("dyn_conv.nan.bi3", yn[12 * H .. 14 * H], yc[12 * H .. 14 * H]);
    }

    // 2B. AttnPartPool (split-K) NaN isolation
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const kp = try arena.allocTensor(&.{ 4, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const vp = try arena.allocTensor(&.{ 4, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ 4, @intCast(req_table.WORDS) }, .uint32);
        const am_t = try arena.allocTensor(&.{ 4, @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
        const out_clean = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        const out_nan = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);

        try fillBf16(q, &rng, 0.7);
        try fillBf16(kb, &rng, 0.7);
        try fillBf16(vb, &rng, 0.7);
        try fillBf16(kp, &rng, 0.7);
        try fillBf16(vp, &rng, 0.7);

        const plan = try dflash2.planAttnPoolSplits(&reqs, &am, rc, 0);
        const part = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), @intCast(D) }, .float32);
        const ml = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), 2 }, .float32);

        const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_pool_bundle);
        const merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);

        const split_spec: dflash2.AttnPartPoolSpec = .{
            .requests = &reqs,
            .attn_reqs = &am,
            .places = 4,
            .total_rows = tr,
            .ring_cap = rc,
            .window = rc,
            .splits_cfg = 0,
            .is_causal = true,
        };

        var cb1 = try ctx.beginCommandBuffer(false);
        var enc1 = try cb1.beginCompute();
        _ = try dflash2.encodeAttnPartPoolWithPso(&enc1, pool_pso, split_spec, q, kb, vb, kp, vp, rt_t, am_t, part, ml);
        enc1.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&enc1, merge_pso, .{ .splits = plan.max_splits, .rows = tr * dflash2.graphs.SUPPORTED_HQ }, part, ml, out_clean);
        enc1.end();
        _ = try cb1.commitAndWait();

        // Poison bi=1's Q row 4 AND place=1's V ring entry (wrapped index 2).
        q.hostSlice(u16).?[(0 * tr + 4) * D + 5] = nan_bf16;
        vp.hostSlice(u16).?[((1 * HKV + 0) * rc + 2) * D + 11] = nan_bf16;

        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        _ = try dflash2.encodeAttnPartPoolWithPso(&enc2, pool_pso, split_spec, q, kb, vb, kp, vp, rt_t, am_t, part, ml);
        enc2.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&enc2, merge_pso, .{ .splits = plan.max_splits, .rows = tr * dflash2.graphs.SUPPORTED_HQ }, part, ml, out_nan);
        enc2.end();
        _ = try cb2.commitAndWait();

        const oc = out_clean.hostSlice(u16).?;
        const on = out_nan.hostSlice(u16).?;
        try std.testing.expect(hasNonFiniteBf16(on[4 * HQ * D .. 7 * HQ * D]));
        try expectSlicesEqualU16("attn_pool.nan.bi0", on[0 .. 4 * HQ * D], oc[0 .. 4 * HQ * D]);
        try expectSlicesEqualU16("attn_pool.nan.bi2", on[7 * HQ * D .. 12 * HQ * D], oc[7 * HQ * D .. 12 * HQ * D]);
        try expectSlicesEqualU16("attn_pool.nan.bi3", on[12 * HQ * D .. 14 * HQ * D], oc[12 * HQ * D .. 14 * HQ * D]);
    }

    // 2C. EdgesProbsBatch neighbor invariance
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const ereqs = [_]req_table.Request{
            .{ .place = 3, .row0 = 0, .rows = 3, .pos = 0 },
            .{ .place = 1, .row0 = 3, .rows = 2, .pos = 0 },
            .{ .place = 0, .row0 = 5, .rows = 4, .pos = 0 },
        };
        const etr: usize = 9;
        const k: usize = 16;
        const v_len: u32 = 128;
        const cands = try arena.allocTensor(&.{@intCast(etr * k)}, .int32);
        const unary = try arena.allocTensor(&.{@intCast(etr * k)}, .float32);
        const hp = try arena.allocTensor(&.{ @intCast(etr), @intCast(RANK) }, .bfloat16);
        const pred = try arena.allocTensor(&.{ @intCast(v_len), @intCast(RANK) }, .bfloat16);
        const succ = try arena.allocTensor(&.{ @intCast(v_len), @intCast(RANK) }, .bfloat16);
        const anc = try arena.allocTensor(&.{3}, .int32);
        const rt_t = try arena.allocTensor(&.{ 3, @intCast(req_table.WORDS) }, .uint32);
        const p_clean = try arena.allocTensor(&.{ @intCast(etr), @intCast(k), @intCast(k) }, .float32);
        const p_mut = try arena.allocTensor(&.{ @intCast(etr), @intCast(k), @intCast(k) }, .float32);

        for (cands.hostSlice(i32).?) |*c| c.* = @intCast(rng.nextU32() % v_len);
        try fillF32(unary, &rng, 2.0);
        try fillBf16(hp, &rng, 0.7);
        try fillBf16(pred, &rng, 0.7);
        try fillBf16(succ, &rng, 0.7);
        for (anc.hostSlice(i32).?) |*a| a.* = @intCast(rng.nextU32() % v_len);

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_batch_bundle);
        const espec: dflash2.EdgesProbsBatchSpec = .{
            .requests = &ereqs,
            .places = 4,
            .total_draft_rows = etr,
            .k_sel = k,
            .vocab_size = v_len,
            .true_mass = true,
        };
        var cb1 = try ctx.beginCommandBuffer(false);
        var enc1 = try cb1.beginCompute();
        try dflash2.encodeEdgesProbsBatchWithPso(&enc1, pso, espec, cands, unary, hp, pred, succ, anc, rt_t, p_clean);
        enc1.end();
        _ = try cb1.commitAndWait();

        anc.hostSlice(i32).?[1] = @intCast((@as(u32, @intCast(anc.hostSlice(i32).?[1])) + 17) % v_len);
        unary.hostSlice(f32).?[3 * k + 0] = std.math.nan(f32);
        hp.hostSlice(u16).?[4 * RANK + 5] = nan_bf16;

        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        try dflash2.encodeEdgesProbsBatchWithPso(&enc2, pso, espec, cands, unary, hp, pred, succ, anc, rt_t, p_mut);
        enc2.end();
        _ = try cb2.commitAndWait();

        const pc = p_clean.hostSlice(f32).?;
        const pm = p_mut.hostSlice(f32).?;
        try expectSlicesEqualF32Bits("edges.nan.bi0", pm[0 .. 3 * k * k], pc[0 .. 3 * k * k]);
        try expectSlicesEqualF32Bits("edges.nan.bi2", pm[5 * k * k .. 9 * k * k], pc[5 * k * k .. 9 * k * k]);
        try std.testing.expect(!hasNonFiniteF32(pm[0 .. 3 * k * k]));
        try std.testing.expect(!hasNonFiniteF32(pm[5 * k * k .. 9 * k * k]));
    }

    // 2D. QkvNormRopeRagged NaN isolation
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const qkv_cols: usize = (HQ + 2 * HKV) * D;
        const qkv = try arena.allocTensor(&.{ @intCast(tr), @intCast(qkv_cols) }, .bfloat16);
        const qn = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const kn = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const pa = try arena.allocTensor(&.{@intCast(tr)}, .int32);
        const q_c = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const k_c = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const v_c = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const q_n = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const k_n = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const v_n = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        try fillBf16(qkv, &rng, 1.0);
        try fillPosWeightBf16(qn, &rng);
        try fillPosWeightBf16(kn, &rng);

        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.qkv_norm_rope_ragged_bundle);
        const qspec: dflash2.QkvNormRopeRaggedSpec = .{ .requests = &reqs, .places = 4, .total_rows = tr, .eps = 1e-6, .rope_theta = 10_000_000.0 };
        var cb1 = try ctx.beginCommandBuffer(false);
        var enc1 = try cb1.beginCompute();
        try dflash2.encodeQkvNormRopeRaggedWithPso(&enc1, pso, qspec, qkv, qn, kn, pa, q_c, k_c, v_c);
        enc1.end();
        _ = try cb1.commitAndWait();

        qkv.hostSlice(u16).?[5 * qkv_cols + 7] = nan_bf16;
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        try dflash2.encodeQkvNormRopeRaggedWithPso(&enc2, pso, qspec, qkv, qn, kn, pa, q_n, k_n, v_n);
        enc2.end();
        _ = try cb2.commitAndWait();

        const qc = q_c.hostSlice(u16).?;
        const qng = q_n.hostSlice(u16).?;
        try std.testing.expect(hasNonFiniteBf16(qng[5 * D .. 6 * D]));
        for (0..HQ) |h_idx| {
            try expectSlicesEqualU16("qkv.nan.bi0", qng[(h_idx * tr + 0) * D .. (h_idx * tr + 4) * D], qc[(h_idx * tr + 0) * D .. (h_idx * tr + 4) * D]);
            try expectSlicesEqualU16("qkv.nan.bi2", qng[(h_idx * tr + 7) * D .. (h_idx * tr + 12) * D], qc[(h_idx * tr + 7) * D .. (h_idx * tr + 12) * D]);
            try expectSlicesEqualU16("qkv.nan.bi3", qng[(h_idx * tr + 12) * D .. (h_idx * tr + 14) * D], qc[(h_idx * tr + 12) * D .. (h_idx * tr + 14) * D]);
        }
        try expectSlicesEqualU16("qkv.nan.k", k_n.hostSlice(u16).?, k_c.hostSlice(u16).?);
        try expectSlicesEqualU16("qkv.nan.v", v_n.hostSlice(u16).?, v_c.hostSlice(u16).?);
    }
}

fn mutateOnce(alloc: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const first = std.mem.indexOf(u8, src, needle) orelse return error.MutantNeedleMissing;
    if (std.mem.indexOfPos(u8, src, first + 1, needle) != null) return error.MutantNeedleAmbiguous;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, src[0..first]);
    try out.appendSlice(alloc, repl);
    try out.appendSlice(alloc, src[first + needle.len ..]);
    return out.toOwnedSlice(alloc);
}

test "gpu-dflash2-pool-parity: 3. live GPU mutants caught across dyn_conv, attn_pool, and edges_probs" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();
    var rng: Rng = .{ .s = 0x707 };

    const reqs = [_]req_table.Request{
        .{ .place = 2, .row0 = 0, .rows = 3, .pos = 20 },
        .{ .place = 1, .row0 = 3, .rows = 2, .pos = 60 },
    };
    const tr: usize = 5;

    // Mutant 1: dyn_conv_s0_ragged ignores row_pos[t] and uses global t -> leaks row 2 into row 3.
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const x = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        const df = try arena.allocTensor(&.{ @intCast(tr * 2 * CONV_KS), @intCast(CONV_G) }, .bfloat16);
        const base = try arena.allocTensor(&.{ @intCast(2 * CONV_KS), @intCast(H) }, .bfloat16);
        const rp = try arena.allocTensor(&.{@intCast(tr)}, .uint32);
        const y_good = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        const y_mut = try arena.allocTensor(&.{ @intCast(tr), @intCast(H) }, .bfloat16);
        try fillBf16(x, &rng, 1.5);
        try fillBf16(df, &rng, 0.8);
        try fillBf16(base, &rng, 0.8);

        const good_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.dyn_conv_s0_ragged_bundle);
        const mut_src = try mutateOnce(alloc, gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_msl, "const qs_u32 pos = ctx.qs__op_row_pos[t];", "const qs_u32 pos = t;");
        defer alloc.free(mut_src);
        const mut_pso = try harness.compileRuntimeMsl(&ctx, mut_src, gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_fn, gen.dflash2_dyn_conv_v2_s0_ragged_bf16_metal_math_mode);

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.encodeDynConvRaggedWithPso(&enc, good_pso, .{ .requests = &reqs, .places = 4, .total_rows = tr }, x, df, base, rp, y_good);
        try dflash2.encodeDynConvRaggedWithPso(&enc, mut_pso, .{ .requests = &reqs, .places = 4, .total_rows = tr }, x, df, base, rp, y_mut);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!std.mem.eql(u16, y_good.hostSlice(u16).?[3 * H .. 4 * H], y_mut.hostSlice(u16).?[3 * H .. 4 * H]));
    }

    // Mutant 2: attn_part_pool ignores req.place (reads place 0 instead of req.place).
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const am = [_]dflash2.AttnPoolReqMeta{
            .{ .ctx_start = 4, .eff_ctx_len = 24 },
            .{ .ctx_start = 8, .eff_ctx_len = 24 },
        };
        const rc: u32 = 64;
        const plan = try dflash2.planAttnPoolSplits(&reqs, &am, rc, 0);
        const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const kp = try arena.allocTensor(&.{ 4, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const vp = try arena.allocTensor(&.{ 4, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ 2, @intCast(req_table.WORDS) }, .uint32);
        const am_t = try arena.allocTensor(&.{ 2, @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
        const part_good = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), @intCast(D) }, .float32);
        const ml_good = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), 2 }, .float32);
        const part_mut = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), @intCast(D) }, .float32);
        const ml_mut = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), 2 }, .float32);
        const out_good = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        const out_mut = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        try fillBf16(q, &rng, 0.8);
        try fillBf16(kb, &rng, 0.8);
        try fillBf16(vb, &rng, 0.8);
        try fillBf16(kp, &rng, 0.8);
        try fillBf16(vp, &rng, 0.8);

        const good_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_pool_bundle);
        const merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);
        const mut_src = try mutateOnce(alloc, gen.dflash2_attn_part_pool_bf16_metal_msl, "b.qs__op_k_ctx) + (size_t(req.place) * size_t(HKV)", "b.qs__op_k_ctx) + (size_t(0u) * size_t(HKV)");
        defer alloc.free(mut_src);
        const mut_pso = try harness.compileRuntimeMsl(&ctx, mut_src, gen.dflash2_attn_part_pool_bf16_metal_fn, gen.dflash2_attn_part_pool_bf16_metal_math_mode);

        const pool_spec: dflash2.AttnPartPoolSpec = .{
            .requests = &reqs,
            .attn_reqs = &am,
            .places = 4,
            .total_rows = tr,
            .ring_cap = rc,
            .window = rc,
            .splits_cfg = 0,
            .is_causal = true,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        _ = try dflash2.encodeAttnPartPoolWithPso(&enc, good_pso, pool_spec, q, kb, vb, kp, vp, rt_t, am_t, part_good, ml_good);
        _ = try dflash2.encodeAttnPartPoolWithPso(&enc, mut_pso, pool_spec, q, kb, vb, kp, vp, rt_t, am_t, part_mut, ml_mut);
        enc.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&enc, merge_pso, .{ .splits = plan.max_splits, .rows = tr * dflash2.graphs.SUPPORTED_HQ }, part_good, ml_good, out_good);
        try dflash2.encodeAttnMergeWithPso(&enc, merge_pso, .{ .splits = plan.max_splits, .rows = tr * dflash2.graphs.SUPPORTED_HQ }, part_mut, ml_mut, out_mut);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!std.mem.eql(u16, out_good.hostSlice(u16).?, out_mut.hostSlice(u16).?));
    }

    // Mutant 3: edges_probs_batch reads anchor[0] instead of anchor[bi].
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        const k: usize = 16;
        const v_len: u32 = 128;
        const cands = try arena.allocTensor(&.{@intCast(tr * k)}, .int32);
        const unary = try arena.allocTensor(&.{@intCast(tr * k)}, .float32);
        const hp = try arena.allocTensor(&.{ @intCast(tr), @intCast(RANK) }, .bfloat16);
        const pred = try arena.allocTensor(&.{ @intCast(v_len), @intCast(RANK) }, .bfloat16);
        const succ = try arena.allocTensor(&.{ @intCast(v_len), @intCast(RANK) }, .bfloat16);
        const anc = try arena.allocTensor(&.{2}, .int32);
        const rt_t = try arena.allocTensor(&.{ 2, @intCast(req_table.WORDS) }, .uint32);
        const p_good = try arena.allocTensor(&.{ @intCast(tr), @intCast(k), @intCast(k) }, .float32);
        const p_mut = try arena.allocTensor(&.{ @intCast(tr), @intCast(k), @intCast(k) }, .float32);
        for (cands.hostSlice(i32).?) |*c| c.* = @intCast(rng.nextU32() % v_len);
        try fillF32(unary, &rng, 2.0);
        try fillBf16(hp, &rng, 0.8);
        try fillBf16(pred, &rng, 0.8);
        try fillBf16(succ, &rng, 0.8);
        anc.hostSlice(i32).?[0] = 3;
        anc.hostSlice(i32).?[1] = 97;

        const good_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_batch_bundle);
        const mut_src = try mutateOnce(alloc, gen.dflash2_edges_probs_batch_bf16_metal_msl, "InLoader::kBatched ? b.qs__op_anchor[bi] : b.qs__op_anchor[0]", "InLoader::kBatched ? b.qs__op_anchor[0] : b.qs__op_anchor[0]");
        defer alloc.free(mut_src);
        const mut_pso = try harness.compileRuntimeMsl(&ctx, mut_src, gen.dflash2_edges_probs_batch_bf16_metal_fn, gen.dflash2_edges_probs_batch_bf16_metal_math_mode);

        const espec: dflash2.EdgesProbsBatchSpec = .{
            .requests = &reqs,
            .places = 4,
            .total_draft_rows = tr,
            .k_sel = k,
            .vocab_size = v_len,
            .true_mass = false,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.encodeEdgesProbsBatchWithPso(&enc, good_pso, espec, cands, unary, hp, pred, succ, anc, rt_t, p_good);
        try dflash2.encodeEdgesProbsBatchWithPso(&enc, mut_pso, espec, cands, unary, hp, pred, succ, anc, rt_t, p_mut);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(!std.mem.eql(f32, p_good.hostSlice(f32).?[3 * k * k .. 4 * k * k], p_mut.hostSlice(f32).?[3 * k * k .. 4 * k * k]));
    }
}

test "gpu-dflash2-pool-parity: 4. kv_norm_rope_ring_pool 0-ULP parity vs solo ring, guard sentinels, NaN isolation, and repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_pool_bundle);
    const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);

    const eps: f32 = 1e-6;
    const theta: f32 = 10_000_000.0;
    const SENTINEL_K: u16 = 0x3D55;
    const SENTINEL_V: u16 = 0xBEAA;

    // 4A. 0-ULP parity vs N solo `encodeKvNormRopeRingWithPso` across B = {1, 4, 16, 64},
    // ragged keep lengths (1..8), wrap-around ring starts, non-contiguous src_row subsets,
    // and untouched sentinel places/rows.
    for ([_]u32{ 1, 4, 16, 64 }) |b_cnt| {
        const mark = arena.offset;
        defer arena.offset = mark;
        var rng: Rng = .{ .s = 0x700 + b_cnt };
        const places: u32 = b_cnt + 2; // leave extra sentinel places untouched
        const rc: u32 = 256;

        // Build ragged requests with intentional gaps in src_row (simulating multi-block subsets).
        var rows_buf: [512]dflash2.KvNormRopeRingPoolRow = undefined;
        var n_rows: usize = 0;
        var src_cursor: u32 = 0;
        var req_src0: [64]u32 = undefined;
        var req_len: [64]u32 = undefined;
        var req_place: [64]u32 = undefined;
        var req_wstart: [64]u32 = undefined;
        var req_pos0: [64]u32 = undefined;

        for (0..b_cnt) |bi| {
            const keep: u32 = 1 + @as(u32, @intCast(rng.nextU32() % 8));
            const gap: u32 = @intCast(rng.nextU32() % 2);
            src_cursor += gap;
            const pl: u32 = (places - 1) - @as(u32, @intCast(bi)); // reverse place order
            const wstart: u32 = if (bi % 2 == 0) (rc - 1 - @as(u32, @intCast(bi % 5))) else @as(u32, @intCast((bi * 19) % rc));
            const pos0: u32 = @intCast((bi * 137 + 7) % 10000);
            req_src0[bi] = src_cursor;
            req_len[bi] = keep;
            req_place[bi] = pl;
            req_wstart[bi] = wstart;
            req_pos0[bi] = pos0;
            for (0..keep) |ri| {
                const ri_u: u32 = @intCast(ri);
                rows_buf[n_rows] = .{
                    .src_row = src_cursor + ri_u,
                    .place = pl,
                    .dst_row = (wstart + ri_u) % rc,
                    .pos = pos0 + ri_u,
                };
                n_rows += 1;
            }
            src_cursor += keep;
        }
        const total_kv_rows = src_cursor + 2;

        const kv_all = try arena.allocTensor(&.{ @intCast(total_kv_rows), @intCast(2 * HKV * D) }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const row_meta = try arena.allocTensor(&.{ @intCast(n_rows), 4 }, .uint32);
        const k_pool = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const v_pool = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const k_ref = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const v_ref = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const pos_solo = try arena.allocTensor(&.{ @intCast(b_cnt), 2 }, .int32);
        try fillBf16(kv_all, &rng, 0.9);
        try fillBf16(k_norm, &rng, 0.8);
        @memset(k_pool.hostSlice(u16).?, SENTINEL_K);
        @memset(v_pool.hostSlice(u16).?, SENTINEL_V);
        @memset(k_ref.hostSlice(u16).?, SENTINEL_K);
        @memset(v_ref.hostSlice(u16).?, SENTINEL_V);

        const spec: dflash2.KvNormRopeRingPoolSpec = .{
            .rows = rows_buf[0..n_rows],
            .total_kv_rows = total_kv_rows,
            .places = places,
            .ring_cap = rc,
            .eps = eps,
            .rope_theta = theta,
        };

        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.encodeKvNormRopeRingPoolWithPso(&enc, pool_pso, spec, kv_all, k_norm, row_meta, k_pool, v_pool);
        for (0..b_cnt) |bi| {
            const p_slice = try pos_solo.advanceBytes(bi * 2 * 4);
            var pos_t = try qs.Tensor.initContiguous(p_slice.mtlBuf(), p_slice.byteOffset(), p_slice.hostPtr(), &.{2}, .int32);
            pos_t.owner = pos_solo.owner;
            pos_t.hostSlice(i32).?[0] = @intCast(req_pos0[bi]);
            pos_t.hostSlice(i32).?[1] = @intCast(req_len[bi]);

            const kv_off_b: usize = @as(usize, req_src0[bi]) * 2 * HKV * D * 2;
            const kv_raw = try kv_all.advanceBytes(kv_off_b);
            var kv_t = try qs.Tensor.initContiguous(kv_raw.mtlBuf(), kv_raw.byteOffset(), kv_raw.hostPtr(), &.{ @intCast(req_len[bi]), @intCast(2 * HKV * D) }, .bfloat16);
            kv_t.owner = kv_all.owner;

            const place_bytes: usize = HKV * @as(usize, rc) * D * 2;
            const kr_raw = try k_ref.advanceBytes(@as(usize, req_place[bi]) * place_bytes);
            var kr_t = try qs.Tensor.initContiguous(kr_raw.mtlBuf(), kr_raw.byteOffset(), kr_raw.hostPtr(), &.{ @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
            kr_t.owner = k_ref.owner;
            const vr_raw = try v_ref.advanceBytes(@as(usize, req_place[bi]) * place_bytes);
            var vr_t = try qs.Tensor.initContiguous(vr_raw.mtlBuf(), vr_raw.byteOffset(), vr_raw.hostPtr(), &.{ @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
            vr_t.owner = v_ref.owner;

            try dflash2.encodeKvNormRopeRingWithPso(&enc, solo_pso, .{
                .b_len = req_len[bi],
                .write_start = req_wstart[bi],
                .ring_cap = rc,
                .eps = eps,
                .rope_theta = theta,
            }, kv_t, k_norm, pos_t, kr_t, vr_t);
        }
        enc.end();
        _ = try cb.commitAndWait();

        try expectSlicesEqualU16("kv_norm_rope_ring_pool.k", k_pool.hostSlice(u16).?, k_ref.hostSlice(u16).?);
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.v", v_pool.hostSlice(u16).?, v_ref.hostSlice(u16).?);

        // Repeat determinism: run a second time into a fresh buffer and verify 0-bit diff.
        const k_pool2 = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const v_pool2 = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        @memset(k_pool2.hostSlice(u16).?, SENTINEL_K);
        @memset(v_pool2.hostSlice(u16).?, SENTINEL_V);
        var cb2 = try ctx.beginCommandBuffer(false);
        var enc2 = try cb2.beginCompute();
        try dflash2.encodeKvNormRopeRingPoolWithPso(&enc2, pool_pso, spec, kv_all, k_norm, row_meta, k_pool2, v_pool2);
        enc2.end();
        _ = try cb2.commitAndWait();
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.repeat.k", k_pool2.hostSlice(u16).?, k_pool.hostSlice(u16).?);
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.repeat.v", v_pool2.hostSlice(u16).?, v_pool.hostSlice(u16).?);
    }

    // 4B. Per-row NaN / +Inf isolation: poison row 1 (place 1) with NaN/+Inf; healthy places 0 and 2 stay 0-ULP identical.
    {
        const mark = arena.offset;
        defer arena.offset = mark;
        var rng: Rng = .{ .s = 0x777 };
        const rc: u32 = 32;
        const rows = [_]dflash2.KvNormRopeRingPoolRow{
            .{ .src_row = 0, .place = 0, .dst_row = 31, .pos = 10 },
            .{ .src_row = 1, .place = 0, .dst_row = 0, .pos = 11 },
            .{ .src_row = 2, .place = 1, .dst_row = 5, .pos = 20 },
            .{ .src_row = 3, .place = 2, .dst_row = 15, .pos = 30 },
        };
        const kv_clean = try arena.allocTensor(&.{ 4, @intCast(2 * HKV * D) }, .bfloat16);
        const kv_pois = try arena.allocTensor(&.{ 4, @intCast(2 * HKV * D) }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const row_meta = try arena.allocTensor(&.{ 4, 4 }, .uint32);
        const k_clean = try arena.allocTensor(&.{ 3, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const v_clean = try arena.allocTensor(&.{ 3, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const k_pois = try arena.allocTensor(&.{ 3, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        const v_pois = try arena.allocTensor(&.{ 3, @intCast(HKV), @intCast(rc), @intCast(D) }, .bfloat16);
        try fillBf16(kv_clean, &rng, 0.8);
        @memcpy(kv_pois.hostSlice(u16).?, kv_clean.hostSlice(u16).?);
        kv_pois.hostSlice(u16).?[2 * (2 * HKV * D) + 0] = 0x7FC0; // NaN in K of place 1
        kv_pois.hostSlice(u16).?[2 * (2 * HKV * D) + 2 * D] = 0x7F80; // +Inf in V of place 1
        try fillBf16(k_norm, &rng, 0.8);
        @memset(k_clean.hostSlice(u16).?, SENTINEL_K);
        @memset(v_clean.hostSlice(u16).?, SENTINEL_V);
        @memset(k_pois.hostSlice(u16).?, SENTINEL_K);
        @memset(v_pois.hostSlice(u16).?, SENTINEL_V);

        const spec: dflash2.KvNormRopeRingPoolSpec = .{
            .rows = &rows,
            .total_kv_rows = 4,
            .places = 3,
            .ring_cap = rc,
            .eps = eps,
            .rope_theta = theta,
        };
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try dflash2.encodeKvNormRopeRingPoolWithPso(&enc, pool_pso, spec, kv_clean, k_norm, row_meta, k_clean, v_clean);
        enc.memoryBarrierBuffers();
        try dflash2.encodeKvNormRopeRingPoolWithPso(&enc, pool_pso, spec, kv_pois, k_norm, row_meta, k_pois, v_pois);
        enc.end();
        _ = try cb.commitAndWait();

        const p_elems: usize = HKV * rc * D;
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.nan.place0.k", k_pois.hostSlice(u16).?[0..p_elems], k_clean.hostSlice(u16).?[0..p_elems]);
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.nan.place0.v", v_pois.hostSlice(u16).?[0..p_elems], v_clean.hostSlice(u16).?[0..p_elems]);
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.nan.place2.k", k_pois.hostSlice(u16).?[2 * p_elems .. 3 * p_elems], k_clean.hostSlice(u16).?[2 * p_elems .. 3 * p_elems]);
        try expectSlicesEqualU16("kv_norm_rope_ring_pool.nan.place2.v", v_pois.hostSlice(u16).?[2 * p_elems .. 3 * p_elems], v_clean.hostSlice(u16).?[2 * p_elems .. 3 * p_elems]);
    }
}

test "gpu-dflash2-pool-parity: 5. attn_pool ragged gap rows NaN-poisoned and unchanged" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    var rng: Rng = .{ .s = 0x909 };

    // Two requests separated by a 2-row gap (rows 3..4) plus a trailing gap row (row 9),
    // with mixed splits (req 0: splits_i = 2, req 1: splits_i = 33) so inactive splits
    // execute directly adjacent to the gap.
    const places: u32 = 4;
    const tr: usize = 10;
    const reqs = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 3, .pos = 12 },
        .{ .place = 1, .row0 = 5, .rows = 4, .pos = 2040 },
    };
    const am = [_]dflash2.AttnPoolReqMeta{
        .{ .ctx_start = 2040, .eff_ctx_len = 8 },
        .{ .ctx_start = 100, .eff_ctx_len = 2040 },
    };
    const gap_rows = [_]usize{ 3, 4, 9 };

    const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
    const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
    const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
    const kp = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
    const vp = try arena.allocTensor(&.{ @intCast(places), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
    const rt_t = try arena.allocTensor(&.{ @intCast(reqs.len), @intCast(req_table.WORDS) }, .uint32);
    const am_t = try arena.allocTensor(&.{ @intCast(reqs.len), @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
    const out = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);

    try fillBf16(q, &rng, 0.75);
    try fillBf16(kb, &rng, 0.75);
    try fillBf16(vb, &rng, 0.75);
    try fillBf16(kp, &rng, 0.75);
    try fillBf16(vp, &rng, 0.75);

    const nan_bf16: u16 = 0x7FC0;
    const part_gap_bits: u32 = 0x7FC0A55A;
    const ml_gap_bits: u32 = 0x7FC05AA5;
    const part_gap_nan: f32 = @bitCast(part_gap_bits);
    const ml_gap_nan: f32 = @bitCast(ml_gap_bits);

    // Poison gap rows in q/kb/vb and unused ring places {0, 2} with NaN.
    const q_s = q.hostSlice(u16).?;
    const kb_s = kb.hostSlice(u16).?;
    const vb_s = vb.hostSlice(u16).?;
    for (gap_rows) |gr| {
        for (0..HQ) |h_idx| {
            @memset(q_s[(h_idx * tr + gr) * D .. (h_idx * tr + gr + 1) * D], nan_bf16);
        }
        for (0..HKV) |kh| {
            @memset(kb_s[(kh * tr + gr) * D .. (kh * tr + gr + 1) * D], nan_bf16);
            @memset(vb_s[(kh * tr + gr) * D .. (kh * tr + gr + 1) * D], nan_bf16);
        }
    }
    const place_kv_elems: usize = HKV * @as(usize, RING_CAP) * D;
    for ([_]usize{ 0, 2 }) |unused_p| {
        @memset(kp.hostSlice(u16).?[unused_p * place_kv_elems .. (unused_p + 1) * place_kv_elems], nan_bf16);
        @memset(vp.hostSlice(u16).?[unused_p * place_kv_elems .. (unused_p + 1) * place_kv_elems], nan_bf16);
    }

    const plan = try dflash2.planAttnPoolSplits(&reqs, &am, RING_CAP, 0);
    try std.testing.expect(plan.max_splits > 2);
    const part = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), @intCast(D) }, .float32);
    const ml = try arena.allocTensor(&.{ @intCast(plan.max_splits), @intCast(tr * HQ), 2 }, .float32);
    @memset(part.hostSlice(f32).?, part_gap_nan);
    @memset(ml.hostSlice(f32).?, ml_gap_nan);

    const pool_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_pool_bundle);
    const merge_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_merge_bundle);
    const solo_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.attn_part_bundle);

    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    _ = try dflash2.encodeAttnPartPoolWithPso(&enc, pool_pso, .{
        .requests = &reqs,
        .attn_reqs = &am,
        .places = places,
        .total_rows = tr,
        .ring_cap = RING_CAP,
        .window = RING_CAP,
        .splits_cfg = 0,
        .is_causal = true,
    }, q, kb, vb, kp, vp, rt_t, am_t, part, ml);
    enc.memoryBarrierBuffers();
    try dflash2.encodeAttnMergeWithPso(&enc, merge_pso, .{
        .splits = plan.max_splits,
        .rows = tr * dflash2.graphs.SUPPORTED_HQ,
    }, part, ml, out);
    enc.end();
    _ = try cb.commitAndWait();

    // 1) Every NaN-poisoned gap row in `part` and `ml` MUST be bit-for-bit unchanged across all splits and heads.
    const part_s = part.hostSlice(f32).?;
    const ml_s = ml.hostSlice(f32).?;
    for (0..plan.max_splits) |sp_i| {
        for (gap_rows) |gr| {
            for (0..HQ) |h_idx| {
                const row_idx = sp_i * (tr * HQ) + gr * HQ + h_idx;
                for (part_s[row_idx * D .. (row_idx + 1) * D]) |v| {
                    try std.testing.expectEqual(part_gap_bits, @as(u32, @bitCast(v)));
                }
                try std.testing.expectEqual(ml_gap_bits, @as(u32, @bitCast(ml_s[row_idx * 2 + 0])));
                try std.testing.expectEqual(ml_gap_bits, @as(u32, @bitCast(ml_s[row_idx * 2 + 1])));
            }
        }
    }

    // 2) Both active requests on either side of the gap MUST match solo 0-ULP and remain 100% finite.
    const out_got = out.hostSlice(u16).?;
    for (reqs, am) |r, m| {
        const smark = arena.offset;
        defer arena.offset = smark;
        const ql: usize = r.rows;
        const sp = try dflash2.planAttnSplits(m.eff_ctx_len + r.rows, 0);
        const s_splits: u32 = @max(@as(u32, 2), sp.splits);

        const sq = try arena.allocTensor(&.{ @intCast(HQ), @intCast(ql), @intCast(D) }, .bfloat16);
        const skb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);
        const svb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(ql), @intCast(D) }, .bfloat16);
        const skc = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const svc = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const smeta = try arena.allocTensor(&.{5}, .int32);
        const spart = try arena.allocTensor(&.{ @intCast(s_splits), @intCast(ql * HQ), @intCast(D) }, .float32);
        const sml = try arena.allocTensor(&.{ @intCast(s_splits), @intCast(ql * HQ), 2 }, .float32);
        const sout = try arena.allocTensor(&.{ @intCast(ql), @intCast(HQ * D) }, .bfloat16);

        for (0..HQ) |h_idx| {
            const g_off = (h_idx * tr + @as(usize, r.row0)) * D;
            @memcpy(sq.hostSlice(u16).?[h_idx * ql * D .. (h_idx + 1) * ql * D], q_s[g_off .. g_off + ql * D]);
        }
        for (0..HKV) |kh| {
            const g_off = (kh * tr + @as(usize, r.row0)) * D;
            @memcpy(skb.hostSlice(u16).?[kh * ql * D .. (kh + 1) * ql * D], kb_s[g_off .. g_off + ql * D]);
            @memcpy(svb.hostSlice(u16).?[kh * ql * D .. (kh + 1) * ql * D], vb_s[g_off .. g_off + ql * D]);
        }
        const p_off = @as(usize, r.place) * place_kv_elems;
        @memcpy(skc.hostSlice(u16).?, kp.hostSlice(u16).?[p_off .. p_off + place_kv_elems]);
        @memcpy(svc.hostSlice(u16).?, vp.hostSlice(u16).?[p_off .. p_off + place_kv_elems]);
        const sm = smeta.hostSlice(i32).?;
        sm[0] = @intCast(m.ctx_start);
        sm[1] = @intCast(m.eff_ctx_len);
        sm[2] = @intCast(RING_CAP);
        sm[3] = @intCast(sp.kps);
        sm[4] = @intCast(RING_CAP);

        var scb = try ctx.beginCommandBuffer(false);
        var senc = try scb.beginCompute();
        try dflash2.encodeAttnPartWithPso(&senc, solo_pso, .{
            .q_len = r.rows,
            .cap = RING_CAP,
            .splits = s_splits,
            .is_causal = true,
        }, sq, skb, svb, skc, svc, smeta, spart, sml);
        senc.memoryBarrierBuffers();
        try dflash2.encodeAttnMergeWithPso(&senc, merge_pso, .{
            .splits = s_splits,
            .rows = r.rows * dflash2.graphs.SUPPORTED_HQ,
        }, spart, sml, sout);
        senc.end();
        _ = try scb.commitAndWait();

        const got_slice = out_got[@as(usize, r.row0) * HQ * D .. (@as(usize, r.row0) + ql) * HQ * D];
        try std.testing.expect(!hasNonFiniteBf16(got_slice));
        try expectSlicesEqualU16("attn_pool.ragged_gap", got_slice, sout.hostSlice(u16).?);
    }
}

// ============================================================================
// PairedGate (4 deciding rows: attn_16_pool_v1, attn_64_pool_v1, attn_64_solo, edges_64_solo)
// Driven externally by `paired.py` via `TNX_PAIRED_CASE`.
// ============================================================================

// Verbatim single-pass pooled DFlash2 attention kernel from `CommunityServe/plugins@e5746bb3`
// (`plugins/qwen4_hint8/src/dflash2.zig`: `DFLASH_ATTN_POOL_PART_SP_SOURCE`, MIT license),
// adapted only to direct Metal buffer slots (identical arithmetic, layout, grid & TG).
const V1_POOL_SP_MSL: []const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\kernel void v1_dflash2_attn_pool_sp(
    \\    const device bfloat* q [[buffer(0)]],
    \\    const device bfloat* kb [[buffer(1)]],
    \\    const device bfloat* vb [[buffer(2)]],
    \\    const device int* meta [[buffer(3)]],
    \\    const device bfloat* pool_kv [[buffer(4)]],
    \\    device bfloat* out [[buffer(5)]],
    \\    constant uint& q_len_u [[buffer(6)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint3 tid3 [[thread_position_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    const uint tid = tid3.x;
    \\    constexpr int D = 128;
    \\    constexpr int HQ = 16;
    \\    constexpr int HKV = 2;
    \\    constexpr int G = HQ / HKV;
    \\    constexpr int BK = 16;
    \\    constexpr int LDK = BK + 8;
    \\    constexpr int LDV = D + 8;
    \\    constexpr float LOG2E = 1.4426950408889634f;
    \\    const int Q_LEN = int(q_len_u);
    \\    const int split = int(tgid.x);
    \\    const int kvh = int(tgid.y);
    \\    const int bi = int(tgid.z);
    \\    const int ctx_start = meta[bi * 6 + 0];
    \\    const int n = meta[bi * 6 + 1];
    \\    const int cap = meta[bi * 6 + 2];
    \\    const int kps = meta[bi * 6 + 3];
    \\    const int window = meta[bi * 6 + 4];
    \\    const int pool_row = max(0, meta[bi * 6 + 5]);
    \\    const device bfloat* kv_lane = pool_kv + size_t(pool_row) * size_t(2 * HKV) * size_t(cap) * size_t(D);
    \\    const int head = kvh * G + int(sg);
    \\    const device bfloat* q_head = q + (size_t(bi) * size_t(HQ) + size_t(head)) * size_t(Q_LEN) * size_t(D);
    \\    const device bfloat* k_ring = kv_lane + size_t(kvh) * size_t(cap) * size_t(D);
    \\    const device bfloat* v_ring = kv_lane + (size_t(HKV) + size_t(kvh)) * size_t(cap) * size_t(D);
    \\    const device bfloat* k_own = kb + (size_t(bi) * size_t(HKV) + size_t(kvh)) * size_t(Q_LEN) * size_t(D);
    \\    const device bfloat* v_own = vb + (size_t(bi) * size_t(HKV) + size_t(kvh)) * size_t(Q_LEN) * size_t(D);
    \\    const int kbeg = split * kps;
    \\    const int kend = min(n + Q_LEN, kbeg + kps);
    \\    const float qscale = metal::rsqrt(float(D)) * LOG2E;
    \\    const short fm = short(((lane / 4) & 4) + (lane / 2) % 4);
    \\    const short fn = short(((lane / 4) & 2) * 2 + (lane % 2) * 2);
    \\    const bool row_ok = fm < Q_LEN;
    \\    threadgroup half Ks[D * LDK];
    \\    threadgroup half Vs[BK * LDV];
    \\    simdgroup_matrix<half, 8, 8> q_frag[D / 8];
    \\    for (int db = 0; db < D / 8; ++db) {
    \\        half q0 = half(0), q1 = half(0);
    \\        if (row_ok) {
    \\            const device bfloat* qr = q_head + fm * D + db * 8 + fn;
    \\            q0 = half(float(qr[0]));
    \\            q1 = half(float(qr[1]));
    \\        }
    \\        q_frag[db].thread_elements()[0] = q0;
    \\        q_frag[db].thread_elements()[1] = q1;
    \\    }
    \\    simdgroup_float8x8 acc[D / 8];
    \\    for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    float row_max = -1e30f, row_sum = 0.0f;
    \\    for (int k0i = kbeg; k0i < kend; k0i += BK) {
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (int c = int(tid); c < BK * D / 8; c += 32 * G) {
    \\            const int r = c / (D / 8);
    \\            const int col = (c % (D / 8)) * 8;
    \\            const int key = k0i + r;
    \\            vec<bfloat, 4> kv[2] = {vec<bfloat, 4>(0), vec<bfloat, 4>(0)};
    \\            vec<bfloat, 4> vv[2] = {vec<bfloat, 4>(0), vec<bfloat, 4>(0)};
    \\            if (key < kend) {
    \\                const int rp = ctx_start + key;
    \\                const int ri = rp >= cap ? (rp - cap) : rp;
    \\                const size_t at = key < n ? size_t(ri) * D : size_t(key - n) * D;
    \\                auto kq = (const device vec<bfloat, 4>*)((key < n ? k_ring : k_own) + at + col);
    \\                auto vq = (const device vec<bfloat, 4>*)((key < n ? v_ring : v_own) + at + col);
    \\                kv[0] = kq[0]; kv[1] = kq[1]; vv[0] = vq[0]; vv[1] = vq[1];
    \\            }
    \\            for (int j = 0; j < 8; ++j) {
    \\                Ks[(col + j) * LDK + r] = half(float(kv[j / 4][j % 4]));
    \\                Vs[r * LDV + col + j] = half(float(vv[j / 4][j % 4]));
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        simdgroup_float8x8 scores[BK / 8];
    \\        for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\            scores[kb8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            for (int db = 0; db < D / 8; ++db) {
    \\                simdgroup_matrix<half, 8, 8> k_frag;
    \\                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb8 * 8, LDK);
    \\                simdgroup_multiply_accumulate(scores[kb8], q_frag[db], k_frag, scores[kb8]);
    \\            }
    \\        }
    \\        float tile_max = -INFINITY;
    \\        for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\            for (int e = 0; e < 2; ++e) {
    \\                const int key = k0i + kb8 * 8 + fn + e;
    \\                bool visible = false;
    \\                if (row_ok && key < kend) {
    \\                    const int diff = (n + int(fm)) - key;
    \\                    visible = (diff >= 0 && diff < window);
    \\                }
    \\                const float s = visible ? scores[kb8].thread_elements()[e] * qscale : -INFINITY;
    \\                scores[kb8].thread_elements()[e] = s;
    \\                tile_max = max(tile_max, s);
    \\            }
    \\        }
    \\        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    \\        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
    \\        const float new_max = max(row_max, tile_max);
    \\        const float factor = fast::exp2(row_max - new_max);
    \\        float tile_sum = 0.0f;
    \\        simdgroup_matrix<half, 8, 8> probs[BK / 8];
    \\        for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\            for (int e = 0; e < 2; ++e) {
    \\                const float p = fast::exp2(scores[kb8].thread_elements()[e] - new_max);
    \\                probs[kb8].thread_elements()[e] = half(p);
    \\                tile_sum += p;
    \\            }
    \\        }
    \\        tile_sum += simd_shuffle_xor(tile_sum, 1);
    \\        tile_sum += simd_shuffle_xor(tile_sum, 8);
    \\        row_sum = row_sum * factor + tile_sum;
    \\        row_max = new_max;
    \\        for (int db = 0; db < D / 8; ++db) {
    \\            acc[db].thread_elements()[0] *= factor;
    \\            acc[db].thread_elements()[1] *= factor;
    \\            for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\                simdgroup_matrix<half, 8, 8> v_frag;
    \\                simdgroup_load(v_frag, Vs + kb8 * 8 * LDV + db * 8, LDV);
    \\                simdgroup_multiply_accumulate(acc[db], probs[kb8], v_frag, acc[db]);
    \\            }
    \\        }
    \\    }
    \\    if (row_ok) {
    \\        const size_t at = (size_t(bi) * size_t(Q_LEN) + size_t(fm)) * size_t(HQ) + size_t(head);
    \\        const bool has_s = row_sum > 0.0f;
    \\        for (int db = 0; db < D / 8; ++db) {
    \\            const float o0 = acc[db].thread_elements()[0];
    \\            const float o1 = acc[db].thread_elements()[1];
    \\            out[at * D + db * 8 + fn] = bfloat(has_s ? (o0 / row_sum) : 0.0f);
    \\            out[at * D + db * 8 + fn + 1] = bfloat(has_s ? (o1 / row_sum) : 0.0f);
    \\        }
    \\    }
    \\}
;

const V1SpArg = enum { q, kb, vb, meta, pool_kv, out };
const V1_SP_CONTRACT: qs.op_contract.OpContract(V1SpArg, dflash2.dispatch.Route, void, void) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .kb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .vb = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .meta = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pool_kv = .{ .role = .buffer_ro, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = qs.op_contract.Rank.any, .dtypes = qs.op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{"v1_dflash2_attn_pool_sp"} }),
    .dims = struct {
        fn f(_: *const qs.op_contract.Facts(V1SpArg), _: void) qs.op_contract.Error!qs.op_contract.Need(V1SpArg, void) {
            return .{ .dims = {}, .elems = .initFill(0) };
        }
    }.f,
};

const RaceKind = enum { attn_pool_v1, attn_solo, edges_solo };
const RaceShape = struct {
    label: []const u8,
    kind: RaceKind,
    b_cnt: u32,
};

const RACES = [_]RaceShape{
    .{ .label = "attn_16_pool_v1", .kind = .attn_pool_v1, .b_cnt = 16 },
    .{ .label = "attn_64_pool_v1", .kind = .attn_pool_v1, .b_cnt = 64 },
    .{ .label = "attn_64_solo", .kind = .attn_solo, .b_cnt = 64 },
    .{ .label = "edges_64_solo", .kind = .edges_solo, .b_cnt = 64 },
};

const AttnPoolV1Arm = struct {
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    b_cnt: u32,
    q_len: u32,
    splits: u32,
    q: qs.Tensor,
    kb: qs.Tensor,
    vb: qs.Tensor,
    k_pool: qs.Tensor,
    v_pool: qs.Tensor,
    rt_t: qs.Tensor,
    am_t: qs.Tensor,
    part: qs.Tensor,
    ml: qs.Tensor,
    out_v2: qs.Tensor,
    v1_q: qs.Tensor,
    v1_kb: qs.Tensor,
    v1_vb: qs.Tensor,
    v1_meta: qs.Tensor,
    v1_pool: qs.Tensor,
    out_v1: qs.Tensor,
    reqs: []req_table.Request,
    am: []dflash2.AttnPoolReqMeta,
    v1_pso_a: ?qs.Pipeline = null,
    v1_pso_b: ?qs.Pipeline = null,
    pool_pso: ?qs.Pipeline = null,
    merge_pso: ?qs.Pipeline = null,

    fn init(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, b_cnt: u32) !AttnPoolV1Arm {
        const q_len: u32 = 4;
        const tr: usize = b_cnt * q_len;
        const reqs = try alloc.alloc(req_table.Request, b_cnt);
        errdefer alloc.free(reqs);
        const am = try alloc.alloc(dflash2.AttnPoolReqMeta, b_cnt);
        errdefer alloc.free(am);
        for (0..b_cnt) |i| {
            reqs[i] = .{ .place = @intCast(i), .row0 = @intCast(i * q_len), .rows = q_len, .pos = 2040 };
            am[i] = .{ .ctx_start = @intCast((i * 17) % RING_CAP), .eff_ctx_len = 2040 };
        }
        const plan = try dflash2.planAttnPoolSplits(reqs, am, RING_CAP, 0);
        const splits: u32 = plan.max_splits;
        var rng: Rng = .{ .s = 0x901 };
        const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const kp = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const vp = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(req_table.WORDS) }, .uint32);
        const am_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
        const part = try arena.allocTensor(&.{ @intCast(splits), @intCast(tr * HQ), @intCast(D) }, .float32);
        const ml = try arena.allocTensor(&.{ @intCast(splits), @intCast(tr * HQ), 2 }, .float32);
        const out_v2 = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        const v1_q = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HQ), @intCast(q_len), @intCast(D) }, .bfloat16);
        const v1_kb = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(q_len), @intCast(D) }, .bfloat16);
        const v1_vb = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(q_len), @intCast(D) }, .bfloat16);
        const v1_meta = try arena.allocTensor(&.{ @intCast(b_cnt), 6 }, .int32);
        const v1_pool = try arena.allocTensor(&.{ @intCast(b_cnt), 2, @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const out_v1 = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        try fillBf16(q, &rng, 0.7);
        try fillBf16(kb, &rng, 0.7);
        try fillBf16(vb, &rng, 0.7);
        try fillBf16(kp, &rng, 0.7);
        try fillBf16(vp, &rng, 0.7);
        try fillBf16(v1_q, &rng, 0.7);
        try fillBf16(v1_kb, &rng, 0.7);
        try fillBf16(v1_vb, &rng, 0.7);
        try fillBf16(v1_pool, &rng, 0.7);
        const vm = v1_meta.hostSlice(i32).?;
        for (0..b_cnt) |i| {
            vm[i * 6 + 0] = @intCast(am[i].ctx_start);
            vm[i * 6 + 1] = @intCast(am[i].eff_ctx_len);
            vm[i * 6 + 2] = @intCast(RING_CAP);
            vm[i * 6 + 3] = 2048;
            vm[i * 6 + 4] = @intCast(RING_CAP);
            vm[i * 6 + 5] = @intCast(i);
        }
        return .{
            .alloc = alloc,
            .ctx = ctx,
            .b_cnt = b_cnt,
            .q_len = q_len,
            .splits = splits,
            .q = q,
            .kb = kb,
            .vb = vb,
            .k_pool = kp,
            .v_pool = vp,
            .rt_t = rt_t,
            .am_t = am_t,
            .part = part,
            .ml = ml,
            .out_v2 = out_v2,
            .v1_q = v1_q,
            .v1_kb = v1_kb,
            .v1_vb = v1_vb,
            .v1_meta = v1_meta,
            .v1_pool = v1_pool,
            .out_v1 = out_v1,
            .reqs = reqs,
            .am = am,
        };
    }

    fn deinit(self: *AttnPoolV1Arm) void {
        self.alloc.free(self.reqs);
        self.alloc.free(self.am);
    }

    fn makeOldA(self: *AttnPoolV1Arm) anyerror!void {
        self.v1_pso_a = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(V1_POOL_SP_MSL, "old"), "v1_dflash2_attn_pool_sp", .mlx_safe);
    }
    fn makeOldB(self: *AttnPoolV1Arm) anyerror!void {
        self.v1_pso_b = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(V1_POOL_SP_MSL, "copy"), "v1_dflash2_attn_pool_sp", .mlx_safe);
    }
    fn makeNew(self: *AttnPoolV1Arm) anyerror!void {
        self.pool_pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, dflash2.attn_part_pool_bundle);
        self.merge_pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, dflash2.attn_merge_bundle);
    }

    fn runV1(self: *AttnPoolV1Arm, pso: qs.Pipeline, reps: usize) anyerror!void {
        const facts: qs.op_contract.Facts(V1SpArg) = .init(.{
            .q = self.v1_q.facts(),
            .kb = self.v1_kb.facts(),
            .vb = self.v1_vb.facts(),
            .meta = self.v1_meta.facts(),
            .pool_kv = self.v1_pool.facts(),
            .out = self.out_v1.facts(),
        });
        const v = try qs.op_contract.validate(&V1_SP_CONTRACT, .metal, &facts, {});
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(self.v1_q, 0);
            try enc.setTensorReadOnly(self.v1_kb, 1);
            try enc.setTensorReadOnly(self.v1_vb, 2);
            try enc.setTensorReadOnly(self.v1_meta, 3);
            try enc.setTensorReadOnly(self.v1_pool, 4);
            try enc.setTensor(self.out_v1, 5);
            try enc.setValue(u32, &self.q_len, 6);
            try enc.launchThreadgroups(v.ticket(), .{ 1, dflash2.graphs.SUPPORTED_HKV, self.b_cnt }, .{ 256, 1, 1 });
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(self: *AttnPoolV1Arm, reps: usize) anyerror!void {
        try self.runV1(self.v1_pso_a.?, reps);
    }
    fn runOldB(self: *AttnPoolV1Arm, reps: usize) anyerror!void {
        try self.runV1(self.v1_pso_b.?, reps);
    }
    fn runNew(self: *AttnPoolV1Arm, reps: usize) anyerror!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            _ = try dflash2.encodeAttnPartPoolWithPso(&enc, self.pool_pso.?, .{
                .requests = self.reqs,
                .attn_reqs = self.am,
                .places = self.b_cnt,
                .total_rows = self.b_cnt * self.q_len,
                .ring_cap = RING_CAP,
                .window = RING_CAP,
                .splits_cfg = 0,
                .is_causal = true,
            }, self.q, self.kb, self.vb, self.k_pool, self.v_pool, self.rt_t, self.am_t, self.part, self.ml);
            enc.memoryBarrierBuffers();
            try dflash2.encodeAttnMergeWithPso(&enc, self.merge_pso.?, .{
                .splits = self.splits,
                .rows = self.b_cnt * self.q_len * dflash2.graphs.SUPPORTED_HQ,
            }, self.part, self.ml, self.out_v2);
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

const AttnSoloArm = struct {
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    b_cnt: u32,
    q_len: u32,
    splits: u32,
    q: qs.Tensor,
    kb: qs.Tensor,
    vb: qs.Tensor,
    k_pool: qs.Tensor,
    v_pool: qs.Tensor,
    rt_t: qs.Tensor,
    am_t: qs.Tensor,
    part: qs.Tensor,
    ml: qs.Tensor,
    out_v2: qs.Tensor,
    sq: []qs.Tensor,
    skb: []qs.Tensor,
    svb: []qs.Tensor,
    skc: []qs.Tensor,
    svc: []qs.Tensor,
    smeta: []qs.Tensor,
    spart: []qs.Tensor,
    sml: []qs.Tensor,
    sout: []qs.Tensor,
    reqs: []req_table.Request,
    am: []dflash2.AttnPoolReqMeta,
    solo_pso_a: ?qs.Pipeline = null,
    solo_pso_b: ?qs.Pipeline = null,
    pool_pso: ?qs.Pipeline = null,
    merge_pso: ?qs.Pipeline = null,

    fn init(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, b_cnt: u32) !AttnSoloArm {
        const q_len: u32 = 4;
        const tr: usize = b_cnt * q_len;
        const reqs = try alloc.alloc(req_table.Request, b_cnt);
        errdefer alloc.free(reqs);
        const am = try alloc.alloc(dflash2.AttnPoolReqMeta, b_cnt);
        errdefer alloc.free(am);
        for (0..b_cnt) |i| {
            reqs[i] = .{ .place = @intCast(i), .row0 = @intCast(i * q_len), .rows = q_len, .pos = 2040 };
            am[i] = .{ .ctx_start = @intCast((i * 17) % RING_CAP), .eff_ctx_len = 2040 };
        }
        const sp = try dflash2.planAttnSplits(2040 + q_len, 0);
        const splits: u32 = @max(@as(u32, 2), sp.splits);
        var rng: Rng = .{ .s = 0x902 };
        const q = try arena.allocTensor(&.{ @intCast(HQ), @intCast(tr), @intCast(D) }, .bfloat16);
        const kb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const vb = try arena.allocTensor(&.{ @intCast(HKV), @intCast(tr), @intCast(D) }, .bfloat16);
        const kp = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const vp = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
        const rt_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(req_table.WORDS) }, .uint32);
        const am_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(dflash2.pool_dispatch.ATTN_META_WORDS) }, .int32);
        const part = try arena.allocTensor(&.{ @intCast(splits), @intCast(tr * HQ), @intCast(D) }, .float32);
        const ml = try arena.allocTensor(&.{ @intCast(splits), @intCast(tr * HQ), 2 }, .float32);
        const out_v2 = try arena.allocTensor(&.{ @intCast(tr), @intCast(HQ * D) }, .bfloat16);
        try fillBf16(q, &rng, 0.7);
        try fillBf16(kb, &rng, 0.7);
        try fillBf16(vb, &rng, 0.7);
        try fillBf16(kp, &rng, 0.7);
        try fillBf16(vp, &rng, 0.7);

        const sq = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sq);
        const skb = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(skb);
        const svb = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(svb);
        const skc = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(skc);
        const svc = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(svc);
        const smeta = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(smeta);
        const spart = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(spart);
        const sml = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sml);
        const sout = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sout);
        for (0..b_cnt) |i| {
            sq[i] = try arena.allocTensor(&.{ @intCast(HQ), @intCast(q_len), @intCast(D) }, .bfloat16);
            skb[i] = try arena.allocTensor(&.{ @intCast(HKV), @intCast(q_len), @intCast(D) }, .bfloat16);
            svb[i] = try arena.allocTensor(&.{ @intCast(HKV), @intCast(q_len), @intCast(D) }, .bfloat16);
            skc[i] = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
            svc[i] = try arena.allocTensor(&.{ @intCast(HKV), @intCast(RING_CAP), @intCast(D) }, .bfloat16);
            smeta[i] = try arena.allocTensor(&.{5}, .int32);
            spart[i] = try arena.allocTensor(&.{ @intCast(splits), @intCast(q_len * HQ), @intCast(D) }, .float32);
            sml[i] = try arena.allocTensor(&.{ @intCast(splits), @intCast(q_len * HQ), 2 }, .float32);
            sout[i] = try arena.allocTensor(&.{ @intCast(q_len), @intCast(HQ * D) }, .bfloat16);
            const m = smeta[i].hostSlice(i32).?;
            m[0] = @intCast(am[i].ctx_start);
            m[1] = @intCast(am[i].eff_ctx_len);
            m[2] = @intCast(RING_CAP);
            m[3] = @intCast(sp.kps);
            m[4] = @intCast(RING_CAP);
        }
        return .{
            .alloc = alloc,
            .ctx = ctx,
            .b_cnt = b_cnt,
            .q_len = q_len,
            .splits = splits,
            .q = q,
            .kb = kb,
            .vb = vb,
            .k_pool = kp,
            .v_pool = vp,
            .rt_t = rt_t,
            .am_t = am_t,
            .part = part,
            .ml = ml,
            .out_v2 = out_v2,
            .sq = sq,
            .skb = skb,
            .svb = svb,
            .skc = skc,
            .svc = svc,
            .smeta = smeta,
            .spart = spart,
            .sml = sml,
            .sout = sout,
            .reqs = reqs,
            .am = am,
        };
    }

    fn deinit(self: *AttnSoloArm) void {
        self.alloc.free(self.reqs);
        self.alloc.free(self.am);
        self.alloc.free(self.sq);
        self.alloc.free(self.skb);
        self.alloc.free(self.svb);
        self.alloc.free(self.skc);
        self.alloc.free(self.svc);
        self.alloc.free(self.smeta);
        self.alloc.free(self.spart);
        self.alloc.free(self.sml);
        self.alloc.free(self.sout);
    }

    fn makeOldA(self: *AttnSoloArm) anyerror!void {
        self.solo_pso_a = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(gen.dflash2_attn_part_bf16_metal_msl, "old"), gen.dflash2_attn_part_bf16_metal_fn, gen.dflash2_attn_part_bf16_metal_math_mode);
        self.merge_pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, dflash2.attn_merge_bundle);
    }
    fn makeOldB(self: *AttnSoloArm) anyerror!void {
        self.solo_pso_b = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(gen.dflash2_attn_part_bf16_metal_msl, "copy"), gen.dflash2_attn_part_bf16_metal_fn, gen.dflash2_attn_part_bf16_metal_math_mode);
    }
    fn makeNew(self: *AttnSoloArm) anyerror!void {
        self.pool_pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, dflash2.attn_part_pool_bundle);
    }

    fn runSolo(self: *AttnSoloArm, pso: qs.Pipeline, reps: usize) anyerror!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            for (0..self.b_cnt) |i| {
                try dflash2.encodeAttnPartWithPso(&enc, pso, .{
                    .q_len = self.q_len,
                    .cap = RING_CAP,
                    .splits = self.splits,
                    .is_causal = true,
                }, self.sq[i], self.skb[i], self.svb[i], self.skc[i], self.svc[i], self.smeta[i], self.spart[i], self.sml[i]);
            }
            enc.memoryBarrierBuffers();
            for (0..self.b_cnt) |i| {
                try dflash2.encodeAttnMergeWithPso(&enc, self.merge_pso.?, .{
                    .splits = self.splits,
                    .rows = self.q_len * dflash2.graphs.SUPPORTED_HQ,
                }, self.spart[i], self.sml[i], self.sout[i]);
            }
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(self: *AttnSoloArm, reps: usize) anyerror!void {
        try self.runSolo(self.solo_pso_a.?, reps);
    }
    fn runOldB(self: *AttnSoloArm, reps: usize) anyerror!void {
        try self.runSolo(self.solo_pso_b.?, reps);
    }
    fn runNew(self: *AttnSoloArm, reps: usize) anyerror!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            _ = try dflash2.encodeAttnPartPoolWithPso(&enc, self.pool_pso.?, .{
                .requests = self.reqs,
                .attn_reqs = self.am,
                .places = self.b_cnt,
                .total_rows = self.b_cnt * self.q_len,
                .ring_cap = RING_CAP,
                .window = RING_CAP,
                .splits_cfg = 0,
                .is_causal = true,
            }, self.q, self.kb, self.vb, self.k_pool, self.v_pool, self.rt_t, self.am_t, self.part, self.ml);
            enc.memoryBarrierBuffers();
            try dflash2.encodeAttnMergeWithPso(&enc, self.merge_pso.?, .{
                .splits = self.splits,
                .rows = self.b_cnt * self.q_len * dflash2.graphs.SUPPORTED_HQ,
            }, self.part, self.ml, self.out_v2);
            enc.memoryBarrierBuffers();
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

const EdgesSoloArm = struct {
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    b_cnt: u32,
    r_len: u32,
    k_sel: u32,
    vocab: u32,
    cands: qs.Tensor,
    unary: qs.Tensor,
    hp: qs.Tensor,
    pred: qs.Tensor,
    succ: qs.Tensor,
    anchors: qs.Tensor,
    rt_t: qs.Tensor,
    probs: qs.Tensor,
    scands: []qs.Tensor,
    sunary: []qs.Tensor,
    shp: []qs.Tensor,
    sanc: []qs.Tensor,
    sprobs: []qs.Tensor,
    reqs: []req_table.Request,
    solo_pso_a: ?qs.Pipeline = null,
    solo_pso_b: ?qs.Pipeline = null,
    batch_pso: ?qs.Pipeline = null,

    fn init(alloc: std.mem.Allocator, ctx: *qs.Context, arena: *qs.Arena, b_cnt: u32) !EdgesSoloArm {
        const r_len: u32 = 3;
        const k_sel: u32 = 16;
        const vocab: u32 = 1024;
        const tr: usize = b_cnt * r_len;
        const reqs = try alloc.alloc(req_table.Request, b_cnt);
        errdefer alloc.free(reqs);
        for (0..b_cnt) |i| reqs[i] = .{ .place = @intCast(i), .row0 = @intCast(i * r_len), .rows = r_len, .pos = 0 };
        var rng: Rng = .{ .s = 0x903 };
        const cands = try arena.allocTensor(&.{@intCast(tr * k_sel)}, .int32);
        const unary = try arena.allocTensor(&.{@intCast(tr * k_sel)}, .float32);
        const hp = try arena.allocTensor(&.{ @intCast(tr), @intCast(RANK) }, .bfloat16);
        const pred = try arena.allocTensor(&.{ @intCast(vocab), @intCast(RANK) }, .bfloat16);
        const succ = try arena.allocTensor(&.{ @intCast(vocab), @intCast(RANK) }, .bfloat16);
        const anchors = try arena.allocTensor(&.{@intCast(b_cnt)}, .int32);
        const rt_t = try arena.allocTensor(&.{ @intCast(b_cnt), @intCast(req_table.WORDS) }, .uint32);
        const probs = try arena.allocTensor(&.{ @intCast(tr), @intCast(k_sel), @intCast(k_sel) }, .float32);
        for (cands.hostSlice(i32).?) |*c| c.* = @intCast(rng.nextU32() % vocab);
        try fillF32(unary, &rng, 2.0);
        try fillBf16(hp, &rng, 0.7);
        try fillBf16(pred, &rng, 0.7);
        try fillBf16(succ, &rng, 0.7);
        for (anchors.hostSlice(i32).?) |*a| a.* = @intCast(rng.nextU32() % vocab);

        const scands = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(scands);
        const sunary = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sunary);
        const shp = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(shp);
        const sanc = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sanc);
        const sprobs = try alloc.alloc(qs.Tensor, b_cnt);
        errdefer alloc.free(sprobs);
        for (0..b_cnt) |i| {
            scands[i] = try arena.allocTensor(&.{@intCast(r_len * k_sel)}, .int32);
            sunary[i] = try arena.allocTensor(&.{@intCast(r_len * k_sel)}, .float32);
            shp[i] = try arena.allocTensor(&.{ @intCast(r_len), @intCast(RANK) }, .bfloat16);
            sanc[i] = try arena.allocTensor(&.{1}, .int32);
            sprobs[i] = try arena.allocTensor(&.{ @intCast(r_len), @intCast(k_sel), @intCast(k_sel) }, .float32);
            @memset(scands[i].hostSlice(i32).?, @intCast(i % vocab));
            sanc[i].hostSlice(i32).?[0] = @intCast(i % vocab);
        }
        return .{
            .alloc = alloc,
            .ctx = ctx,
            .b_cnt = b_cnt,
            .r_len = r_len,
            .k_sel = k_sel,
            .vocab = vocab,
            .cands = cands,
            .unary = unary,
            .hp = hp,
            .pred = pred,
            .succ = succ,
            .anchors = anchors,
            .rt_t = rt_t,
            .probs = probs,
            .scands = scands,
            .sunary = sunary,
            .shp = shp,
            .sanc = sanc,
            .sprobs = sprobs,
            .reqs = reqs,
        };
    }

    fn deinit(self: *EdgesSoloArm) void {
        self.alloc.free(self.reqs);
        self.alloc.free(self.scands);
        self.alloc.free(self.sunary);
        self.alloc.free(self.shp);
        self.alloc.free(self.sanc);
        self.alloc.free(self.sprobs);
    }

    fn makeOldA(self: *EdgesSoloArm) anyerror!void {
        self.solo_pso_a = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(gen.dflash2_edges_probs_bf16_metal_msl, "old"), gen.dflash2_edges_probs_bf16_metal_fn, gen.dflash2_edges_probs_bf16_metal_math_mode);
    }
    fn makeOldB(self: *EdgesSoloArm) anyerror!void {
        self.solo_pso_b = try harness.compileRuntimeMsl(self.ctx, comptime mb.copyMsl(gen.dflash2_edges_probs_bf16_metal_msl, "copy"), gen.dflash2_edges_probs_bf16_metal_fn, gen.dflash2_edges_probs_bf16_metal_math_mode);
    }
    fn makeNew(self: *EdgesSoloArm) anyerror!void {
        self.batch_pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, dflash2.edges_probs_batch_bundle);
    }

    fn runSolo(self: *EdgesSoloArm, pso: qs.Pipeline, reps: usize) anyerror!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            for (0..self.b_cnt) |i| {
                try dflash2.encodeEdgesProbsWithPso(&enc, pso, .{
                    .r = self.r_len,
                    .k_sel = self.k_sel,
                    .vocab_size = self.vocab,
                    .true_mass = true,
                }, self.scands[i], self.sunary[i], self.shp[i], self.pred, self.succ, self.sanc[i], self.sprobs[i]);
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runOldA(self: *EdgesSoloArm, reps: usize) anyerror!void {
        try self.runSolo(self.solo_pso_a.?, reps);
    }
    fn runOldB(self: *EdgesSoloArm, reps: usize) anyerror!void {
        try self.runSolo(self.solo_pso_b.?, reps);
    }
    fn runNew(self: *EdgesSoloArm, reps: usize) anyerror!void {
        var cb = try self.ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        for (0..reps) |_| {
            try dflash2.encodeEdgesProbsBatchWithPso(&enc, self.batch_pso.?, .{
                .requests = self.reqs,
                .places = self.b_cnt,
                .total_draft_rows = self.b_cnt * self.r_len,
                .k_sel = self.k_sel,
                .vocab_size = self.vocab,
                .true_mass = true,
            }, self.cands, self.unary, self.hp, self.pred, self.succ, self.anchors, self.rt_t, self.probs);
        }
        enc.end();
        _ = try cb.commitAndWait();
    }
};

test "gpu-dflash2-pool-paired: pooled DFlash2 attn and edges_probs vs v1 / solo" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const gpa = std.testing.allocator;
    var ctx = try qs.Context.init(gpa);
    defer ctx.deinit();
    var arena = try ctx.createArena(768 * 1024 * 1024);
    defer arena.deinit();

    const s = try harness.pairedCase(RaceShape, &RACES);
    const cfg: mb.GateConfig = .{ .rounds = 11, .min_cb_ns = 10_000_000.0, .max_noise_retries = 0 };
    var gate: mb.PairedGate = .{};

    switch (s.kind) {
        .attn_pool_v1 => {
            var arm = try AttnPoolV1Arm.init(gpa, &ctx, &arena, s.b_cnt);
            defer arm.deinit();
            try gate.build(&arm, &.{
                .{ .name = "v1", .make = AttnPoolV1Arm.makeOldA },
                .{ .name = "copy", .make = AttnPoolV1Arm.makeOldB },
                .{ .name = "pool", .make = AttnPoolV1Arm.makeNew },
            });
            _ = try gate.time(gpa, .control, s.label, &arm, AttnPoolV1Arm.runOldA, AttnPoolV1Arm.runOldB, &.{}, cfg);
            _ = try gate.time(gpa, .pair, s.label, &arm, AttnPoolV1Arm.runOldA, AttnPoolV1Arm.runNew, &.{}, cfg);
        },
        .attn_solo => {
            var arm = try AttnSoloArm.init(gpa, &ctx, &arena, s.b_cnt);
            defer arm.deinit();
            try gate.build(&arm, &.{
                .{ .name = "solo", .make = AttnSoloArm.makeOldA },
                .{ .name = "copy", .make = AttnSoloArm.makeOldB },
                .{ .name = "pool", .make = AttnSoloArm.makeNew },
            });
            _ = try gate.time(gpa, .control, s.label, &arm, AttnSoloArm.runOldA, AttnSoloArm.runOldB, &.{}, cfg);
            _ = try gate.time(gpa, .pair, s.label, &arm, AttnSoloArm.runOldA, AttnSoloArm.runNew, &.{}, cfg);
        },
        .edges_solo => {
            var arm = try EdgesSoloArm.init(gpa, &ctx, &arena, s.b_cnt);
            defer arm.deinit();
            try gate.build(&arm, &.{
                .{ .name = "solo", .make = EdgesSoloArm.makeOldA },
                .{ .name = "copy", .make = EdgesSoloArm.makeOldB },
                .{ .name = "batch", .make = EdgesSoloArm.makeNew },
            });
            _ = try gate.time(gpa, .control, s.label, &arm, EdgesSoloArm.runOldA, EdgesSoloArm.runOldB, &.{}, cfg);
            _ = try gate.time(gpa, .pair, s.label, &arm, EdgesSoloArm.runOldA, EdgesSoloArm.runNew, &.{}, cfg);
        },
    }
    try gate.finish(1, "dflash2_pool_pr1");
    try harness.doneSpeedGate();
    speed_done = true;
}
