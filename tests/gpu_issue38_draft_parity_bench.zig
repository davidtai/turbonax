// SPDX-License-Identifier: Apache-2.0
//! Paired GPU Kernel Timing Benchmark for Issue #38 Draft-Parity Kernels.
//!
//! Measures per-dispatch GPU time (median of 30 warmed GPU-timed iterations) across served
//! speculative draft lengths (`M = 2..8`, linear & branching tree) for:
//!   1. `GdnVerify1Disp` (linear `TL = 2, 3, 4, 6, 8` and branching tree `TL = 8`)
//!   2. `QsaScoreDecodeExtra` (`n_q = 2, 3, 4, 8`, `nb_hist = 512, 4096`, `n_extra = 1, 2`)
//!   3. `Hint4lMoeDecode` (`M = 4, 5, 6, 7, 8`) vs old `Hint4lMoeGrouped` + `SumTopkShared` route
//!
//! Run with `--skip-hint4l-decode` on base commits (`f4fed61`) that lack `Hint4lMoeDecode` `M=4..8`.

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const nax_int8 = @import("turbonax_nax_int8");
const harness = @import("gpu_gate_harness.zig");

const f32ToBf16Bits = harness.f32ToBf16Bits;
const splitmix64 = harness.splitmix64;

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn medianUs(samples: []f64) f64 {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    return samples[samples.len / 2];
}

pub fn main() !void {
    const alloc = std.heap.page_allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    const WARMUP: usize = 8;
    const ITERS: usize = 30;
    const REPS_IN_CB: usize = 8;

    // ── Pre-bench GPU DVFS clock-lock warmup (~250 ms) ──────────────────────
    // Ensures macOS GPU frequency has ramped to steady state BEFORE section 0
    // so paired A/B/B/A timings do not suffer mid-run P-state step transitions.
    {
        var warm_arena = try ctx.createArena(64 * 1024 * 1024);
        defer warm_arena.deinit();
        const wx = try warm_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);
        const ww = try warm_arena.allocTensor(&.{ 2048, 2048 }, .int8);
        const ws = try warm_arena.allocTensor(&.{ 8, 2048 }, .float32);
        const wy = try warm_arena.allocTensor(&.{ 8, 2048 }, .bfloat16);
        fillBf16(wx.hostSlice(u16).?, 0x901, 0.5);
        var elapsed_ms: f64 = 0.0;
        while (elapsed_ms < 250.0) {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            for (0..16) |_| {
                _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = wx, .w_q = ww, .w_s = ws, .y_out = wy,
                });
                enc.memoryBarrierBuffers();
            }
            enc.end();
            const t = try cb.commitAndWait();
            elapsed_ms += t.elapsedMs();
        }
    }

    // ── 0. GDN RotAndAb M=1 (encodeRotAndAb vs encodeRotAndAbParity) ────────
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const x1 = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
        const a_out = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        const b_out = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
        fillBf16(x1.hostSlice(u16).?, 0x051, 0.3);
        fillBf16(w_ab.hostSlice(u16).?, 0x052, 0.08);
        var samples: [ITERS]f64 = undefined;
        for (0..WARMUP + ITERS) |it| {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            for (0..REPS_IN_CB) |_| {
                if (comptime @hasDecl(gdn, "encodeRotAndAbParity")) {
                    _ = try gdn.encodeRotAndAbParity(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = x1, .w_ab = w_ab, .x_rot = x_rot, .a_out = a_out, .b_out = b_out,
                    });
                } else {
                    _ = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc, .{
                        .x = x1, .w_ab = w_ab, .x_rot = x_rot, .a_out = a_out, .b_out = b_out,
                    });
                }
                enc.memoryBarrierBuffers();
            }
            enc.end();
            const timing = try cb.commitAndWait();
            if (it >= WARMUP) samples[it - WARMUP] = (timing.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(REPS_IN_CB));
        }
        const med = medianUs(&samples);
        std.debug.print("BENCH gdn_rot_ab m=1 us={d:.2} ms_30L={d:.3}\n", .{ med, med * 30.0 / 1000.0 });
    }

    // ── 1. GDN Verify 1-Disp (linear TL=2,3,4,6,8 + tree TL=8) ──────────────
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const k_in: u32 = 2048;
        const conv_dim: u32 = 8192;
        const qkvz = try arena.allocTensor(&.{ 8, 12288 }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 8, @intCast(k_in) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(k_in), 64 }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(conv_dim) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(conv_dim), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const state_in = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ 8, 4096 }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 1, 3, @intCast(conv_dim) }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const p_k = try arena.allocTensor(&.{ 8, 16, 128 }, .float32);
        const p_v = try arena.allocTensor(&.{ 8, 32, 128 }, .float32);
        const p_gb = try arena.allocTensor(&.{ 8, 32, 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ 1, 11, @intCast(conv_dim) }, .bfloat16);
        const tree_tbl = try arena.allocTensor(&.{48}, .int32);

        fillBf16(qkvz.hostSlice(u16).?, 0x101, 0.25);
        fillBf16(x_in.hostSlice(u16).?, 0x102, 0.3);
        fillBf16(w_ab.hostSlice(u16).?, 0x103, 0.08);
        fillBf16(conv_st.hostSlice(u16).?, 0x104, 0.2);
        fillBf16(conv_w.hostSlice(u16).?, 0x105, 0.2);
        fillBf16(a_log.hostSlice(u16).?, 0x106, 0.5);
        fillBf16(dt_bias.hostSlice(u16).?, 0x107, 0.5);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        fillBf16(state_in.hostSlice(u16).?, 0x108, 0.15);
        fillBf16(norm_w.hostSlice(u16).?, 0x109, 1.0);
        // Branching tree parents = {-1, 0, 0, 1, 1, 2, 3, 5}
        const tbl_vals = [_]i32{
            -1, 0, 0, 1, 1, 2, 3, 5,
            0, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 5, 2, 3, 4, 6,
            2, 3, 4, 7, 2, 3, 5, 8, 3, 4, 6, 9, 3, 5, 8, 10,
            1, 1, 1, 1, 0, 1, 0, 0,
        };
        @memcpy(tree_tbl.hostSlice(i32).?, &tbl_vals);

        for ([_]struct { tl: u32, tree: bool }{
            .{ .tl = 2, .tree = false },
            .{ .tl = 3, .tree = false },
            .{ .tl = 4, .tree = false },
            .{ .tl = 5, .tree = false },
            .{ .tl = 6, .tree = false },
            .{ .tl = 7, .tree = false },
            .{ .tl = 8, .tree = false },
            .{ .tl = 8, .tree = true },
        }) |c| {
            const qv = try qs.Tensor.initContiguous(qkvz.mtlBuf(), qkvz.byteOffset(), qkvz.hostPtr(), &.{ @intCast(c.tl), 12288 }, .bfloat16);
            const xv = try qs.Tensor.initContiguous(x_in.mtlBuf(), x_in.byteOffset(), x_in.hostPtr(), &.{ @intCast(c.tl), 2048 }, .bfloat16);
            const rv = try qs.Tensor.initContiguous(x_rot.mtlBuf(), x_rot.byteOffset(), x_rot.hostPtr(), &.{ @intCast(c.tl), 4096 }, .bfloat16);
            const pkv = try qs.Tensor.initContiguous(p_k.mtlBuf(), p_k.byteOffset(), p_k.hostPtr(), &.{ @intCast(c.tl), 16, 128 }, .float32);
            const pvv = try qs.Tensor.initContiguous(p_v.mtlBuf(), p_v.byteOffset(), p_v.hostPtr(), &.{ @intCast(c.tl), 32, 128 }, .float32);
            const pgbv = try qs.Tensor.initContiguous(p_gb.mtlBuf(), p_gb.byteOffset(), p_gb.hostPtr(), &.{ @intCast(c.tl), 32, 2 }, .float32);
            const civ = try qs.Tensor.initContiguous(conv_in.mtlBuf(), conv_in.byteOffset(), conv_in.hostPtr(), &.{ 1, @intCast(3 + c.tl), 8192 }, .bfloat16);

            var samples: [ITERS]f64 = undefined;
            for (0..WARMUP + ITERS) |it| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..REPS_IN_CB) |_| {
                    if (c.tree) {
                        _ = try gdn.verify_1disp.encodeVerify1DispTree(ctx.dev, &ctx.pipelines, &enc, .{
                            .qkv = qv, .x_in = xv, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_in,
                            .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                            .parents = tree_tbl, .z_buf = qv, .norm_w = norm_w, .x_rot = rv,
                            .pk = pkv, .pv = pvv, .pg = pgbv, .conv_in = civ, .z_off = 8192, .eps = 1e-6,
                        });
                    } else {
                        _ = try gdn.verify_1disp.encodeVerify1Disp(ctx.dev, &ctx.pipelines, &enc, .{
                            .qkv = qv, .x_in = xv, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_in,
                            .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                            .z_buf = qv, .norm_w = norm_w, .x_rot = rv,
                            .pk = pkv, .pv = pvv, .pg = pgbv, .conv_in = civ,
                            .conv_out = conv_out, .state_out = state_out, .z_off = 8192, .eps = 1e-6,
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const timing = try cb.commitAndWait();
                if (it >= WARMUP) {
                    samples[it - WARMUP] = (timing.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(REPS_IN_CB));
                }
            }
            const med = medianUs(&samples);
            std.debug.print("BENCH gdn_verify mode={s} tl={d} us={d:.2} ms_30L={d:.3}\n", .{
                if (c.tree) "tree" else "linear", c.tl, med, med * 30.0 / 1000.0,
            });
        }
    }

    // ── 2. QSA Score Decode Extra (n_q=2,3,4,8 x nb_hist=512,4096) ──────────
    {
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();
        const max_nb: u32 = 4096;
        const q_t = try arena.allocTensor(&.{ 1, 4, 8, 128 }, .bfloat16);
        const pool_t = try arena.allocTensor(&.{ 1, @intCast(max_nb), 128 }, .bfloat16);
        const tail_t = try arena.allocTensor(&.{ 1, 3, 128 }, .bfloat16);
        const kraw_t = try arena.allocTensor(&.{ 1, 8, 128 }, .bfloat16);
        const knorm_t = try arena.allocTensor(&.{128}, .bfloat16);
        const gids_t = try arena.allocTensor(&.{ 2 * 8 * 4 }, .int32);
        const vflags_t = try arena.allocTensor(&.{ 2 * 8 }, .int32);
        const out_t = try arena.allocTensor(&.{ 1, 8, @intCast(max_nb + 2) }, .float32);

        fillBf16(q_t.hostSlice(u16).?, 0x201, 0.5);
        fillBf16(pool_t.hostSlice(u16).?, 0x202, 0.5);
        fillBf16(tail_t.hostSlice(u16).?, 0x203, 0.5);
        fillBf16(kraw_t.hostSlice(u16).?, 0x204, 0.5);
        fillBf16(knorm_t.hostSlice(u16).?, 0x205, 1.0);
        for (gids_t.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i % 10);
        @memset(vflags_t.hostSlice(i32).?, 1);

        for ([_]u32{ 512, 4096 }) |nb_hist| {
            for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |n_q| {
                const n_extra: u32 = if (n_q >= 5) 2 else 1;
                const qv = try qs.Tensor.initContiguous(q_t.mtlBuf(), q_t.byteOffset(), q_t.hostPtr(), &.{ 1, 4, @intCast(n_q), 128 }, .bfloat16);
                const pv = try qs.Tensor.initContiguous(pool_t.mtlBuf(), pool_t.byteOffset(), pool_t.hostPtr(), &.{ 1, @intCast(nb_hist), 128 }, .bfloat16);
                const kv = try qs.Tensor.initContiguous(kraw_t.mtlBuf(), kraw_t.byteOffset(), kraw_t.hostPtr(), &.{ 1, @intCast(n_q), 128 }, .bfloat16);
                const gv = try qs.Tensor.initContiguous(gids_t.mtlBuf(), gids_t.byteOffset(), gids_t.hostPtr(), &.{@intCast(n_extra * n_q * 4)}, .int32);
                const vv = try qs.Tensor.initContiguous(vflags_t.mtlBuf(), vflags_t.byteOffset(), vflags_t.hostPtr(), &.{@intCast(n_extra * n_q)}, .int32);
                const ov = try qs.Tensor.initContiguous(out_t.mtlBuf(), out_t.byteOffset(), out_t.hostPtr(), &.{ 1, @intCast(n_q), @intCast(nb_hist + n_extra) }, .float32);

                var samples: [ITERS]f64 = undefined;
                for (0..WARMUP + ITERS) |it| {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    for (0..REPS_IN_CB) |_| {
                        _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                            .q = qv, .pool = pv, .tail = tail_t, .kraw = kv, .knorm = knorm_t,
                            .gids = gv, .vflags = vv, .out = ov,
                            .nb_hist = nb_hist, .n_extra = n_extra, .ratio = 4, .n_htail = 3,
                            .rope_dims = 64, .abs_blk0 = @intCast(nb_hist * 4), .rope_theta = 10_000_000.0, .eps = 1e-6,
                        });
                        enc.memoryBarrierBuffers();
                    }
                    enc.end();
                    const timing = try cb.commitAndWait();
                    if (it >= WARMUP) {
                        samples[it - WARMUP] = (timing.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(REPS_IN_CB));
                    }
                }
                const med = medianUs(&samples);
                std.debug.print("BENCH qsa_extra nb_hist={d} n_q={d} n_extra={d} us={d:.2} ms_10L={d:.3}\n", .{
                    nb_hist, n_q, n_extra, med, med * 10.0 / 1000.0,
                });
            }
        }
    }

    // ── 3. HINT4L MoE M=1..3 (DecodeS1/S2 Exact vs Legacy) & M=4..8 (GroupedS2 F32 vs BF16) ──
    {
        var arena = try ctx.createArena(640 * 1024 * 1024);
        defer arena.deinit();
        const e_cnt: u32 = 256;
        const s1_k: u32 = 2048;
        const s1_n: u32 = 1024;
        const s2_inter: u32 = 512;
        const s2_kout: u32 = 2048;
        const topk: u32 = 8;

        const w_s1 = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 2) }, .uint8);
        const ms_s1 = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .uint64);
        const ws_s1 = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s1_n), @intCast(s1_k / 256) }, .float32);
        const w_sgu = try arena.allocTensor(&.{ @intCast(s1_n), @intCast(s1_k) }, .int8);
        const ws_sgu = try arena.allocTensor(&.{ @intCast(s1_k / 256), @intCast(s1_n) }, .float32);
        const w_dn = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s2_kout), @intCast(s2_inter / 2) }, .uint8);
        const ms_dn = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s2_kout), @intCast(s2_inter / 256) }, .uint64);
        const ws_dn = try arena.allocTensor(&.{ @intCast(e_cnt), @intCast(s2_kout), @intCast(s2_inter / 256) }, .float32);
        const w_sdn = try arena.allocTensor(&.{ @intCast(s2_kout), @intCast(s2_inter) }, .int8);
        const ws_sdn = try arena.allocTensor(&.{ @intCast(s2_inter / 256), @intCast(s2_kout) }, .float32);

        const x_rot = try arena.allocTensor(&.{ 8, @intCast(s1_k) }, .bfloat16);
        const inds = try arena.allocTensor(&.{ 8 * topk }, .uint32);
        const scores = try arena.allocTensor(&.{ 8 * topk }, .bfloat16);
        const gate = try arena.allocTensor(&.{8}, .bfloat16);
        const y1_dec = try arena.allocTensor(&.{ 8 * (topk + 1), @intCast(s1_n) }, .bfloat16);
        const act_dec = try arena.allocTensor(&.{ 8 * (topk + 1), @intCast(s2_inter) }, .bfloat16);
        const out_dec = try arena.allocTensor(&.{ 8, @intCast(s2_kout) }, .bfloat16);

        const active_exp = try arena.allocTensor(&.{ 8 * topk }, .uint32);
        const exp_off = try arena.allocTensor(&.{ 8 * topk + 1 }, .uint32);
        const num_active = try arena.allocTensor(&.{1}, .uint32);
        const sorted_pair = try arena.allocTensor(&.{ 8 * topk }, .uint32);
        const y1_grp = try arena.allocTensor(&.{ 8 * topk, @intCast(s1_n) }, .bfloat16);
        const act_grp = try arena.allocTensor(&.{ 8 * topk, @intCast(s2_inter) }, .bfloat16);
        const y2_grp_bf16 = try arena.allocTensor(&.{ 8 * topk, @intCast(s2_kout) }, .bfloat16);
        const y2_grp_f32 = try arena.allocTensor(&.{ 8 * topk, @intCast(s2_kout) }, .float32);
        const sh_y1 = try arena.allocTensor(&.{ 8, @intCast(s1_n) }, .bfloat16);
        const sh_act = try arena.allocTensor(&.{ 8, @intCast(s2_inter) }, .bfloat16);
        const sh_dn = try arena.allocTensor(&.{ 8, @intCast(s2_kout) }, .bfloat16);

        fillBf16(x_rot.hostSlice(u16).?, 0x301, 1.0);
        fillBf16(scores.hostSlice(u16).?, 0x302, 0.2);
        fillBf16(gate.hostSlice(u16).?, 0x303, 0.5);
        for (inds.hostSlice(u32).?, 0..) |*dst, idx| dst.* = @intCast((idx * 17 + 3) % e_cnt);

        // M=1..3 decode MoE (base vs exact)
        for ([_]u32{ 1, 2, 3 }) |m| {
            const xv = try qs.Tensor.initContiguous(x_rot.mtlBuf(), x_rot.byteOffset(), x_rot.hostPtr(), &.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
            const iv = try qs.Tensor.initContiguous(inds.mtlBuf(), inds.byteOffset(), inds.hostPtr(), &.{@intCast(m * topk)}, .uint32);
            const sc1d = try qs.Tensor.initContiguous(scores.mtlBuf(), scores.byteOffset(), scores.hostPtr(), &.{@intCast(m * topk)}, .bfloat16);
            const gv = try qs.Tensor.initContiguous(gate.mtlBuf(), gate.byteOffset(), gate.hostPtr(), &.{@intCast(m)}, .bfloat16);
            const y1dv = try qs.Tensor.initContiguous(y1_dec.mtlBuf(), y1_dec.byteOffset(), y1_dec.hostPtr(), &.{ @intCast(m * (topk + 1)), @intCast(s1_n) }, .bfloat16);
            const actdv = try qs.Tensor.initContiguous(act_dec.mtlBuf(), act_dec.byteOffset(), act_dec.hostPtr(), &.{ @intCast(m * (topk + 1)), @intCast(s2_inter) }, .bfloat16);
            const outv = try qs.Tensor.initContiguous(out_dec.mtlBuf(), out_dec.byteOffset(), out_dec.hostPtr(), &.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);

            var samples: [ITERS]f64 = undefined;
            for (0..WARMUP + ITERS) |it| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..REPS_IN_CB) |_| {
                    if (comptime @hasDecl(nax_int8, "encodeHint4lMoeDecodeS1Exact")) {
                        _ = try nax_int8.encodeHint4lMoeDecodeS1Exact(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_rot = xv, .w = w_s1, .ms = ms_s1, .ws = ws_s1, .inds = iv, .w_sgu = w_sgu, .ws_sgu = ws_sgu, .y = y1dv,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = y1dv, .act_rot = actdv });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeHint4lMoeDecodeS2Exact(ctx.dev, &ctx.pipelines, &enc, .{
                            .act_rot = actdv, .w_dn = w_dn, .ms_dn = ms_dn, .ws_dn = ws_dn, .inds = iv, .scores = sc1d,
                            .w_sdn = w_sdn, .ws_sdn = ws_sdn, .gate = gv, .out = outv,
                        });
                    } else {
                        _ = try nax_int8.encodeHint4lMoeDecodeS1SharedFast(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_rot = xv, .w = w_s1, .ms = ms_s1, .ws = ws_s1, .inds = iv, .w_sgu = w_sgu, .ws_sgu = ws_sgu, .y = y1dv,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = y1dv, .act_rot = actdv });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeHint4lMoeDecodeS2WsumInlineShared(ctx.dev, &ctx.pipelines, &enc, .{
                            .act_rot = actdv, .w_dn = w_dn, .ms_dn = ms_dn, .ws_dn = ws_dn, .inds = iv, .scores = sc1d,
                            .w_sdn = w_sdn, .ws_sdn = ws_sdn, .gate = gv, .out = outv,
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const t = try cb.commitAndWait();
                if (it >= WARMUP) samples[it - WARMUP] = (t.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(REPS_IN_CB));
            }
            const med = medianUs(&samples);
            std.debug.print("BENCH hint4l_moe m={d} us={d:.2} ms_40L={d:.3}\n", .{ m, med, med * 40.0 / 1000.0 });
        }

        // M=4..8 grouped MoE (base GroupedS2 BF16 vs new GroupedS2 F32 + SumTopk F32)
        for ([_]u32{ 4, 5, 6, 7, 8 }) |m| {
            const xv = try qs.Tensor.initContiguous(x_rot.mtlBuf(), x_rot.byteOffset(), x_rot.hostPtr(), &.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
            const iv = try qs.Tensor.initContiguous(inds.mtlBuf(), inds.byteOffset(), inds.hostPtr(), &.{@intCast(m * topk)}, .uint32);
            const sc2d = try qs.Tensor.initContiguous(scores.mtlBuf(), scores.byteOffset(), scores.hostPtr(), &.{ @intCast(m), @intCast(topk) }, .bfloat16);
            const gv = try qs.Tensor.initContiguous(gate.mtlBuf(), gate.byteOffset(), gate.hostPtr(), &.{@intCast(m)}, .bfloat16);
            const outv = try qs.Tensor.initContiguous(out_dec.mtlBuf(), out_dec.byteOffset(), out_dec.hostPtr(), &.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);

            const aev = try qs.Tensor.initContiguous(active_exp.mtlBuf(), active_exp.byteOffset(), active_exp.hostPtr(), &.{@intCast(m * topk)}, .uint32);
            const eov = try qs.Tensor.initContiguous(exp_off.mtlBuf(), exp_off.byteOffset(), exp_off.hostPtr(), &.{@intCast(m * topk + 1)}, .uint32);
            const spv = try qs.Tensor.initContiguous(sorted_pair.mtlBuf(), sorted_pair.byteOffset(), sorted_pair.hostPtr(), &.{@intCast(m * topk)}, .uint32);
            const y1gv = try qs.Tensor.initContiguous(y1_grp.mtlBuf(), y1_grp.byteOffset(), y1_grp.hostPtr(), &.{ @intCast(m * topk), @intCast(s1_n) }, .bfloat16);
            const actgv = try qs.Tensor.initContiguous(act_grp.mtlBuf(), act_grp.byteOffset(), act_grp.hostPtr(), &.{ @intCast(m * topk), @intCast(s2_inter) }, .bfloat16);
            const y2bf16v = try qs.Tensor.initContiguous(y2_grp_bf16.mtlBuf(), y2_grp_bf16.byteOffset(), y2_grp_bf16.hostPtr(), &.{ @intCast(m * topk), @intCast(s2_kout) }, .bfloat16);
            const y2f32v = try qs.Tensor.initContiguous(y2_grp_f32.mtlBuf(), y2_grp_f32.byteOffset(), y2_grp_f32.hostPtr(), &.{ @intCast(m * topk), @intCast(s2_kout) }, .float32);
            const shy1v = try qs.Tensor.initContiguous(sh_y1.mtlBuf(), sh_y1.byteOffset(), sh_y1.hostPtr(), &.{ @intCast(m), @intCast(s1_n) }, .bfloat16);
            const shav = try qs.Tensor.initContiguous(sh_act.mtlBuf(), sh_act.byteOffset(), sh_act.hostPtr(), &.{ @intCast(m), @intCast(s2_inter) }, .bfloat16);
            const shdv = try qs.Tensor.initContiguous(sh_dn.mtlBuf(), sh_dn.byteOffset(), sh_dn.hostPtr(), &.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);

            var samples: [ITERS]f64 = undefined;
            for (0..WARMUP + ITERS) |it| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                for (0..REPS_IN_CB) |_| {
                    _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                        .inds = iv, .active_exp = aev, .exp_off = eov, .num_active = num_active, .sorted_pair = spv,
                    });
                    _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = xv, .w_q = w_sgu, .w_s = ws_sgu, .y_out = shy1v,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeHint4lMoeGroupedS1(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_rot = xv, .w = w_s1, .ms = ms_s1, .ws = ws_s1,
                        .active_exp = aev, .exp_off = eov, .num_active = num_active, .sorted_pair = spv, .y = y1gv,
                    });
                    _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = shy1v, .act_rot = shav });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeSwigluRot(ctx.dev, &ctx.pipelines, &enc, .{ .y1 = y1gv, .act_rot = actgv });
                    _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = shav, .w_q = w_sdn, .w_s = ws_sdn, .y_out = shdv,
                    });
                    enc.memoryBarrierBuffers();
                    if (comptime @hasDecl(nax_int8, "encodeHint4lMoeGroupedS2F32")) {
                        _ = try nax_int8.encodeHint4lMoeGroupedS2F32(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_rot = actgv, .w = w_dn, .ms = ms_dn, .ws = ws_dn,
                            .active_exp = aev, .exp_off = eov, .num_active = num_active, .sorted_pair = spv, .scores = sc2d, .y = y2f32v,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeSumTopkSharedF32(ctx.dev, &ctx.pipelines, &enc, .{
                            .y_pairs = y2f32v, .shared = shdv, .gate = gv, .out = outv,
                        });
                    } else {
                        _ = try nax_int8.encodeHint4lMoeGroupedS2(ctx.dev, &ctx.pipelines, &enc, .{
                            .x_rot = actgv, .w = w_dn, .ms = ms_dn, .ws = ws_dn,
                            .active_exp = aev, .exp_off = eov, .num_active = num_active, .sorted_pair = spv, .scores = sc2d, .y = y2bf16v,
                        });
                        enc.memoryBarrierBuffers();
                        _ = try nax_int8.encodeSumTopkShared(ctx.dev, &ctx.pipelines, &enc, .{
                            .y_pairs = y2bf16v, .shared = shdv, .gate = gv, .out = outv,
                        });
                    }
                    enc.memoryBarrierBuffers();
                }
                enc.end();
                const t = try cb.commitAndWait();
                if (it >= WARMUP) samples[it - WARMUP] = (t.elapsedMs() * 1000.0) / @as(f64, @floatFromInt(REPS_IN_CB));
            }
            const med = medianUs(&samples);
            std.debug.print("BENCH hint4l_moe m={d} us={d:.2} ms_40L={d:.3}\n", .{ m, med, med * 40.0 / 1000.0 });
        }
    }
}
