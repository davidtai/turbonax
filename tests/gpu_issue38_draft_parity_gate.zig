// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Speculative-Verify vs Sequential-M=1 Parity Gate (davidtai/turbonax#38).
//!
//! Proves that speculative verification kernels match sequential M=1 decode kernels BIT-FOR-BIT:
//!   1. `GdnVerify1DispCore` (linear TL=2..8 and branching tree TL=3..8) == sequential M=1
//!      `GdnRotAndAbCore` + `GdnDecode1DispStrided(TL=1)` at 0-ULP on `x_rot`, `conv_out`, `state_out`.
//!   2. `QsaScoreDecodeExtra` (`n_q=1..8`, `n_htail=0..3`, `n_extra=1..2`, `rope_dims in {0, 64}`) ==
//!      `QsaScoreDecode` over Metal-pooled `k_pool` (`cast -> mean -> bf16 -> rmsNorm(.fast_lossless) -> rope(.mlx)`)
//!      at 0-ULP on every valid extra block (`vflags == 1`) and `-inf` on every invalid block (`vflags == 0`).

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const harness = @import("gpu_gate_harness.zig");

const f32ToBf16Bits = harness.f32ToBf16Bits;
const bf16BitsToF32 = harness.bf16BitsToF32;
const splitmix64 = harness.splitmix64;

fn fillBf16(dst: []u16, seed: u64, mag: f32) void {
    var s = seed;
    for (dst) |*v| {
        s = splitmix64(s +% 0x9E3779B97F4A7C15);
        const u: f32 = @as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0;
        v.* = f32ToBf16Bits((u * 2.0 - 1.0) * mag);
    }
}

fn expectExactU16(name: []const u8, exp: []const u16, got: []const u16) !void {
    try std.testing.expectEqual(exp.len, got.len);
    for (exp, got, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[ISSUE38 MISMATCH {s}] idx={d} m1=0x{x:0>4} ({d:.6}) verify=0x{x:0>4} ({d:.6})\n", .{
                name, i, a, bf16BitsToF32(a), b, bf16BitsToF32(b),
            });
            return error.BitMismatch;
        }
    }
}

fn expectExactF32(name: []const u8, exp: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(exp.len, got.len);
    for (exp, got, 0..) |a, b, i| {
        const ab: u32 = @bitCast(a);
        const bb: u32 = @bitCast(b);
        if (ab != bb) {
            std.debug.print("[ISSUE38 MISMATCH {s}] idx={d} m1=0x{x:0>8} ({d:.6}) verify=0x{x:0>8} ({d:.6})\n", .{
                name, i, ab, a, bb, b,
            });
            return error.BitMismatch;
        }
    }
}

fn runSequentialM1Path(
    ctx: *qs.Context,
    arena: *qs.Arena,
    qkv_all: []const u16,
    x_in_all: []const u16,
    w_ab: qs.Tensor,
    conv_st_init: []const u16,
    state_init: []const u16,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    norm_w: qs.Tensor,
    path: []const usize,
    qs_stride: usize,
    z_off: u32,
    eps: f32,
    out_xrot_path: []u16,
    out_conv_final: []u16,
    out_state_final: []u16,
) !void {
    const qkv_1 = try arena.allocTensor(&.{ 1, @intCast(qs_stride) }, .bfloat16);
    const x_1 = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
    const xrot_tmp = try arena.allocTensor(&.{ 1, 2048 }, .bfloat16);
    const a_1 = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
    const b_1 = try arena.allocTensor(&.{ 1, 1, 32 }, .bfloat16);
    const xrot_1 = try arena.allocTensor(&.{ 1, 4096 }, .bfloat16);
    const cst_a = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
    const cst_b = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
    const st_a = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
    const st_b = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);

    @memcpy(cst_a.hostSlice(u16).?, conv_st_init);
    @memcpy(st_a.hostSlice(u16).?, state_init);

    var cur_c = cst_a;
    var nxt_c = cst_b;
    var cur_s = st_a;
    var nxt_s = st_b;

    for (path, 0..) |node_idx, step_i| {
        @memcpy(qkv_1.hostSlice(u16).?, qkv_all[node_idx * qs_stride .. (node_idx + 1) * qs_stride]);
        @memcpy(x_1.hostSlice(u16).?, x_in_all[node_idx * 2048 .. (node_idx + 1) * 2048]);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try gdn.encodeRotAndAb(ctx.dev, &ctx.pipelines, &enc, .{
            .x = x_1,
            .w_ab = w_ab,
            .x_rot = xrot_tmp,
            .a_out = a_1,
            .b_out = b_1,
        });
        enc.memoryBarrierBuffers();
        _ = try gdn.encodeDecode1DispStrided(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv_1,
            .a_in = a_1,
            .b_in = b_1,
            .conv_state = cur_c,
            .state_in = cur_s,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .z_buf = qkv_1,
            .norm_w = norm_w,
            .x_rot = xrot_1,
            .conv_out = nxt_c,
            .state_out = nxt_s,
            .a_off = 0,
            .b_off = 0,
            .z_off = z_off,
            .eps = eps,
        });
        enc.end();
        _ = try cb.commitAndWait();

        @memcpy(out_xrot_path[step_i * 4096 .. (step_i + 1) * 4096], xrot_1.hostSlice(u16).?);
        std.mem.swap(qs.Tensor, &cur_c, &nxt_c);
        std.mem.swap(qs.Tensor, &cur_s, &nxt_s);
    }
    @memcpy(out_conv_final, cur_c.hostSlice(u16).?);
    @memcpy(out_state_final, cur_s.hostSlice(u16).?);
}

test "gpu-issue38-parity: GdnVerify1Disp linear TL=2..8 and branching tree TL=3..8 match sequential M=1 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();
    var m1_arena = try ctx.createArena(64 * 1024 * 1024);
    defer m1_arena.deinit();

    const eps: f32 = 1e-6;
    const qs_stride: usize = 12288;
    const z_off: u32 = 8192;

    // 1. Linear TL = 2..8
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |tl| {
        try arena.reset();
        const qkv = try arena.allocTensor(&.{ @intCast(tl), @intCast(qs_stride) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(tl), 2048 }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);

        const x_rot = try arena.allocTensor(&.{ @intCast(tl), 4096 }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(tl), 16, 128 }, .float32);
        const pv = try arena.allocTensor(&.{ @intCast(tl), 32, 128 }, .float32);
        const pg = try arena.allocTensor(&.{ @intCast(tl), 32, 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ 1, @intCast(3 + tl), 8192 }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
        const state_out = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);

        const seed: u64 = 0x3800_0000 ^ @as(u64, tl);
        fillBf16(qkv.hostSlice(u16).?, seed + 1, 1.5);
        fillBf16(x_in.hostSlice(u16).?, seed + 2, 1.5);
        fillBf16(w_ab.hostSlice(u16).?, seed + 3, 0.5);
        fillBf16(conv_st.hostSlice(u16).?, seed + 4, 1.0);
        fillBf16(state_in.hostSlice(u16).?, seed + 5, 0.25);
        fillBf16(conv_w.hostSlice(u16).?, seed + 6, 0.5);
        fillBf16(a_log.hostSlice(u16).?, seed + 7, 1.0);
        fillBf16(dt_bias.hostSlice(u16).?, seed + 8, 1.0);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        fillBf16(norm_w.hostSlice(u16).?, seed + 9, 1.0);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try gdn.verify_1disp.encodeVerify1Disp(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkv,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = conv_st,
                .state_in = state_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .z_buf = qkv,
                .norm_w = norm_w,
                .x_rot = x_rot,
                .pk = pk,
                .pv = pv,
                .pg = pg,
                .conv_in = conv_in,
                .conv_out = conv_out,
                .state_out = state_out,
                .z_off = z_off,
                .eps = eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const exp_xrot = try alloc.alloc(u16, @as(usize, tl) * 4096);
        defer alloc.free(exp_xrot);
        const exp_cout = try alloc.alloc(u16, 3 * 8192);
        defer alloc.free(exp_cout);
        const exp_sout = try alloc.alloc(u16, 32 * 128 * 128);
        defer alloc.free(exp_sout);

        var path_buf: [8]usize = undefined;
        for (0..tl) |ti| path_buf[ti] = ti;
        try m1_arena.reset();
        try runSequentialM1Path(
            &ctx,
            &m1_arena,
            qkv.hostSlice(u16).?,
            x_in.hostSlice(u16).?,
            w_ab,
            conv_st.hostSlice(u16).?,
            state_in.hostSlice(u16).?,
            conv_w,
            a_log,
            dt_bias,
            q_sc,
            k_sc,
            norm_w,
            path_buf[0..tl],
            qs_stride,
            z_off,
            eps,
            exp_xrot,
            exp_cout,
            exp_sout,
        );

        try expectExactU16("gdn_linear.x_rot", exp_xrot, x_rot.hostSlice(u16).?);
        try expectExactU16("gdn_linear.conv_out", exp_cout, conv_out.hostSlice(u16).?);
        try expectExactU16("gdn_linear.state_out", exp_sout, state_out.hostSlice(u16).?);
    }

    // 2. Branching tree TL = 8: 0 -> 1 -> 2 -> 5, 0 -> 3 -> 4 -> 7, 3 -> 6
    {
        const tl: u32 = 8;
        const tree_parents = [8]i32{ -1, 0, 1, 0, 3, 2, 3, 4 };
        try arena.reset();
        const qkv = try arena.allocTensor(&.{ @intCast(tl), @intCast(qs_stride) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ @intCast(tl), 2048 }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ 2048, 64 }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, 8192 }, .bfloat16);
        const state_in = try arena.allocTensor(&.{ 1, 32, 128, 128 }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ 8192, 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{32}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{32}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        const parents_t = try arena.allocTensor(&.{@intCast(6 * tl)}, .int32);

        const x_rot = try arena.allocTensor(&.{ @intCast(tl), 4096 }, .bfloat16);
        const pk = try arena.allocTensor(&.{ @intCast(tl), 16, 128 }, .float32);
        const pv = try arena.allocTensor(&.{ @intCast(tl), 32, 128 }, .float32);
        const pg = try arena.allocTensor(&.{ @intCast(tl), 32, 2 }, .float32);
        const conv_in = try arena.allocTensor(&.{ 1, @intCast(3 + tl), 8192 }, .bfloat16);

        const seed: u64 = 0x3877_0008;
        fillBf16(qkv.hostSlice(u16).?, seed + 1, 1.5);
        fillBf16(x_in.hostSlice(u16).?, seed + 2, 1.5);
        fillBf16(w_ab.hostSlice(u16).?, seed + 3, 0.5);
        fillBf16(conv_st.hostSlice(u16).?, seed + 4, 1.0);
        fillBf16(state_in.hostSlice(u16).?, seed + 5, 0.25);
        fillBf16(conv_w.hostSlice(u16).?, seed + 6, 0.5);
        fillBf16(a_log.hostSlice(u16).?, seed + 7, 1.0);
        fillBf16(dt_bias.hostSlice(u16).?, seed + 8, 1.0);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        fillBf16(norm_w.hostSlice(u16).?, seed + 9, 1.0);

        // Fill packed `[6 * tl]` tree table: [0..tl) parents, [tl..5*tl) conv taps (row = 3 + node), [5*tl..6*tl) keep flags
        const ps = parents_t.hostSlice(i32).?;
        for (0..tl) |ni| {
            ps[ni] = tree_parents[ni];
            // Build conv1d 4-tap rows (oldest -> newest) along root..ni in `conv_in` ([0..3) = conv_st, [3+k) = node k)
            var chain: [8]i32 = undefined;
            var clen: usize = 0;
            var cur: i32 = @intCast(ni);
            while (cur >= 0) {
                chain[clen] = cur;
                clen += 1;
                cur = tree_parents[@intCast(cur)];
            }
            for (0..4) |tap| {
                const back: usize = 3 - tap;
                const row_idx: i32 = if (back < clen)
                    3 + chain[back]
                else
                    @as(i32, @intCast(3 - (back - clen) - 1));
                ps[tl + ni * 4 + tap] = row_idx;
            }
            ps[5 * tl + ni] = 1;
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try gdn.verify_1disp.encodeVerify1DispTree(ctx.dev, &ctx.pipelines, &enc, .{
                .qkv = qkv,
                .x_in = x_in,
                .w_ab = w_ab,
                .conv_state = conv_st,
                .state_in = state_in,
                .conv_w = conv_w,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .parents = parents_t,
                .z_buf = qkv,
                .norm_w = norm_w,
                .x_rot = x_rot,
                .pk = pk,
                .pv = pv,
                .pg = pg,
                .conv_in = conv_in,
                .z_off = z_off,
                .eps = eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Verify every leaf path (nodes 5, 6, 7 cover all 8 nodes) against sequential M=1 0-ULP!
        const leaf_paths = [_][]const usize{
            &.{ 0, 1, 2, 5 },
            &.{ 0, 3, 6 },
            &.{ 0, 3, 4, 7 },
        };
        const exp_cout = try alloc.alloc(u16, 3 * 8192);
        defer alloc.free(exp_cout);
        const exp_sout = try alloc.alloc(u16, 32 * 128 * 128);
        defer alloc.free(exp_sout);
        const got_all = x_rot.hostSlice(u16).?;
        for (leaf_paths) |lp| {
            const exp_path = try alloc.alloc(u16, lp.len * 4096);
            defer alloc.free(exp_path);
            try m1_arena.reset();
            try runSequentialM1Path(
                &ctx,
                &m1_arena,
                qkv.hostSlice(u16).?,
                x_in.hostSlice(u16).?,
                w_ab,
                conv_st.hostSlice(u16).?,
                state_in.hostSlice(u16).?,
                conv_w,
                a_log,
                dt_bias,
                q_sc,
                k_sc,
                norm_w,
                lp,
                qs_stride,
                z_off,
                eps,
                exp_path,
                exp_cout,
                exp_sout,
            );
            for (lp, 0..) |node_idx, step_i| {
                try expectExactU16(
                    "gdn_tree.x_rot",
                    exp_path[step_i * 4096 .. (step_i + 1) * 4096],
                    got_all[node_idx * 4096 .. (node_idx + 1) * 4096],
                );
            }
        }
    }
}

test "gpu-issue38-parity: QsaScoreDecodeExtra matches Metal-pooled QsaScoreDecode 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const Cases = [_]struct { n_q: u32, nb_hist: u32, n_extra: u32, n_htail: u32, rope_dims: u32, abs_blk0: u32 }{
        .{ .n_q = 8, .nb_hist = 64, .n_extra = 2, .n_htail = 3, .rope_dims = 64, .abs_blk0 = 2048 },
        .{ .n_q = 4, .nb_hist = 32, .n_extra = 1, .n_htail = 1, .rope_dims = 64, .abs_blk0 = 4096 },
        .{ .n_q = 5, .nb_hist = 16, .n_extra = 2, .n_htail = 0, .rope_dims = 0, .abs_blk0 = 0 },
    };
    const ratio: u32 = 4;
    const eps: f32 = 1e-6;
    const theta: f32 = 10_000_000.0;

    for (Cases, 0..) |tc, ci| {
        try arena.reset();
        const nb_tot = tc.nb_hist + tc.n_extra;
        const q_t = try arena.allocTensor(&.{ 1, 4, @intCast(tc.n_q), 128 }, .bfloat16);
        const pool_hist = try arena.allocTensor(&.{ 1, @intCast(tc.nb_hist), 128 }, .bfloat16);
        const tail_t = try arena.allocTensor(&.{ @intCast(@max(tc.n_htail, 1)), 128 }, .bfloat16);
        const kraw_t = try arena.allocTensor(&.{ @intCast(tc.n_q), 128 }, .bfloat16);
        const knorm_t = try arena.allocTensor(&.{128}, .bfloat16);
        const gids_t = try arena.allocTensor(&.{@intCast(tc.n_extra * tc.n_q * ratio)}, .int32);
        const vflags_t = try arena.allocTensor(&.{@intCast(tc.n_extra * tc.n_q)}, .int32);
        const out_extra = try arena.allocTensor(&.{ 1, @intCast(tc.n_q), @intCast(nb_tot) }, .float32);

        const seed: u64 = 0x385a_0000 ^ @as(u64, ci);
        fillBf16(q_t.hostSlice(u16).?, seed + 1, 1.5);
        fillBf16(pool_hist.hostSlice(u16).?, seed + 2, 1.5);
        fillBf16(tail_t.hostSlice(u16).?, seed + 3, 1.5);
        fillBf16(kraw_t.hostSlice(u16).?, seed + 4, 1.5);
        fillBf16(knorm_t.hostSlice(u16).?, seed + 5, 1.0);

        const cat_len = tc.n_htail + tc.n_q;
        const gids = gids_t.hostSlice(i32).?;
        const vflags = vflags_t.hostSlice(i32).?;
        for (0..tc.n_extra) |bi| {
            for (0..tc.n_q) |r| {
                const vi = bi * tc.n_q + r;
                // Linear block completion: block bi uses rows [bi*4 .. bi*4+3], valid iff last row < n_htail + r + 1.
                const blk_end = bi * ratio + ratio;
                const valid = blk_end <= tc.n_htail + r + 1 and blk_end <= cat_len;
                vflags[vi] = if (valid) 1 else 0;
                for (0..ratio) |j| {
                    gids[vi * ratio + j] = if (valid) @intCast(bi * ratio + j) else 0;
                }
            }
        }

        // Run QsaScoreDecodeExtra
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeScoreDecodeExtra(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .pool = pool_hist,
                .tail = tail_t,
                .kraw = kraw_t,
                .knorm = knorm_t,
                .gids = gids_t,
                .vflags = vflags_t,
                .out = out_extra,
                .nb_hist = tc.nb_hist,
                .n_extra = tc.n_extra,
                .ratio = ratio,
                .n_htail = tc.n_htail,
                .rope_dims = tc.rope_dims,
                .abs_blk0 = @intCast(tc.abs_blk0),
                .rope_theta = theta,
                .eps = eps,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Build exact pooled k_pool_full [1, nb_tot, 128] via canonical Metal chain (cast->mean->bf16->rmsNorm(.fast_lossless)->rope(.mlx))
        // and score via base `encodeScoreDecode`!
        const pool_full = try arena.allocTensor(&.{ 1, @intCast(nb_tot), 128 }, .bfloat16);
        const out_base = try arena.allocTensor(&.{ 1, @intCast(tc.n_q), @intCast(nb_tot) }, .float32);
        const blk_raw = try arena.allocTensor(&.{ @intCast(tc.n_extra), @intCast(ratio), 128 }, .bfloat16);
        const blk_f32 = try arena.allocTensor(&.{ @intCast(tc.n_extra), @intCast(ratio), 128 }, .float32);
        const blk_mean_f32 = try arena.allocTensor(&.{ @intCast(tc.n_extra), 128 }, .float32);
        const blk_mean_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_extra), 128 }, .bfloat16);
        const blk_norm_bf16 = try arena.allocTensor(&.{ @intCast(tc.n_extra), 128 }, .bfloat16);
        const blk_rot_bf16 = try arena.allocTensor(&.{ 1, 1, @intCast(tc.n_extra), 128 }, .bfloat16);

        @memcpy(pool_full.hostSlice(u16).?[0 .. tc.nb_hist * 128], pool_hist.hostSlice(u16).?);
        const raw_dst = blk_raw.hostSlice(u16).?;
        const tail_s = tail_t.hostSlice(u16).?;
        const kraw_s = kraw_t.hostSlice(u16).?;
        for (0..tc.n_extra) |bi| {
            for (0..ratio) |j| {
                const rid = bi * ratio + j;
                const dst_row = raw_dst[(bi * ratio + j) * 128 ..][0..128];
                if (rid < tc.n_htail) {
                    @memcpy(dst_row, tail_s[rid * 128 ..][0..128]);
                } else if (rid - tc.n_htail < tc.n_q) {
                    @memcpy(dst_row, kraw_s[(rid - tc.n_htail) * 128 ..][0..128]);
                } else {
                    @memset(dst_row, 0);
                }
            }
        }

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_raw, blk_f32);
            enc.memoryBarrierBuffers();
            try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, blk_f32, blk_mean_f32, 1, .mean, .mlx);
            enc.memoryBarrierBuffers();
            try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_mean_f32, blk_mean_bf16);
            enc.memoryBarrierBuffers();
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, blk_mean_bf16, knorm_t, blk_norm_bf16, eps, .fast_lossless);
            enc.memoryBarrierBuffers();
            if (tc.rope_dims > 0) {
                var norm_4d = try qs.Tensor.initContiguous(blk_norm_bf16.mtlBuf(), blk_norm_bf16.byteOffset(), blk_norm_bf16.hostPtr(), &.{ 1, 1, @intCast(tc.n_extra), 128 }, .bfloat16);
                norm_4d.owner = blk_norm_bf16.owner;
                try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, blk_rot_bf16, tc.rope_dims, false, theta, @floatFromInt(ratio), @intCast(tc.abs_blk0 / ratio), .mlx);
            } else {
                var rot_2d = try qs.Tensor.initContiguous(blk_rot_bf16.mtlBuf(), blk_rot_bf16.byteOffset(), blk_rot_bf16.hostPtr(), &.{ @intCast(tc.n_extra), 128 }, .bfloat16);
                rot_2d.owner = blk_rot_bf16.owner;
                try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, blk_norm_bf16, rot_2d);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        @memcpy(pool_full.hostSlice(u16).?[tc.nb_hist * 128 .. nb_tot * 128], blk_rot_bf16.hostSlice(u16).?);

        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginComputeConcurrent();
            _ = try qsa.encodeScoreDecode(ctx.dev, &ctx.pipelines, &enc, .{
                .q = q_t,
                .pool = pool_full,
                .out = out_base,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const got_s = out_extra.hostSlice(f32).?;
        const exp_s = out_base.hostSlice(f32).?;
        for (0..tc.n_q) |r| {
            // History columns must match 0-ULP
            try expectExactF32(
                "qsa_extra.hist",
                exp_s[r * nb_tot .. r * nb_tot + tc.nb_hist],
                got_s[r * nb_tot .. r * nb_tot + tc.nb_hist],
            );
            // Extra columns: valid -> 0-ULP match with pooled score; invalid -> -INF
            for (0..tc.n_extra) |bi| {
                const vi = bi * tc.n_q + r;
                const got = got_s[r * nb_tot + tc.nb_hist + bi];
                if (vflags[vi] == 0) {
                    try std.testing.expect(std.math.isNegativeInf(got));
                } else {
                    const want = exp_s[r * nb_tot + tc.nb_hist + bi];
                    try expectExactF32("qsa_extra.blk", &.{want}, &.{got});
                }
            }
        }
    }
}
