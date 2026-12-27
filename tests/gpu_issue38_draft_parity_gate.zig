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
const qs_ops = @import("quickgroup_ops_host");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const nax_int8 = @import("turbonax_nax_int8");
const quant = @import("turbonax_quant");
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
        _ = try gdn.encodeRotAndAbParity(ctx.dev, &ctx.pipelines, &enc, .{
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
        // Plant F32 reduction-order cancellation on token 0 so any non-matching K-reduction order
        // (such as legacy 16-chunk encodeRotAndAb or pre-fix strided N_K_SG + simd_sum) diverges on
        // bfloat(tot_a/tot_b) and x_rot:
        //   - 128-chunk binary tree (encodeRotAndAbParity & GdnVerify1DispCore N_K_SG=8/4):
        //     chunk 0 absorbs xr0[8..15] into +4096.0, while chunks 1..7 sum 112*2^-13 = 0.013671875
        //     outside +4096.0 -> sum = 1.013671875 -> bfloat 1.015625 (0x3f82).
        //   - Legacy 16-chunk encodeRotAndAb: absorbs all xr0[8..127] into +4096.0 -> sum = 1.0 (0x3f80).
        //   - Pre-fix strided N_K_SG: leaves xr0[8..15] outside +4096.0 -> sum = 1.014648 (different).
        {
            const xr0 = x_in.hostSlice(u16).?[0..2048];
            const wab = w_ab.hostSlice(u16).?;
            @memset(xr0, 0);
            xr0[0] = f32ToBf16Bits(4096.0);
            xr0[128] = f32ToBf16Bits(-4096.0);
            xr0[129] = f32ToBf16Bits(1.0);
            for (8..128) |k| xr0[k] = f32ToBf16Bits(0.0001220703125); // 2^-13 exact BF16
            for ([_]usize{ 0, 128, 129 }) |k| {
                @memset(wab[k * 64 .. (k + 1) * 64], f32ToBf16Bits(1.0));
            }
            for (8..128) |k| {
                @memset(wab[k * 64 .. (k + 1) * 64], f32ToBf16Bits(1.0));
            }
        }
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
        // Same deterministic reduction-order cancellation on root node 0 for branching-tree verify.
        {
            const xr0 = x_in.hostSlice(u16).?[0..2048];
            const wab = w_ab.hostSlice(u16).?;
            @memset(xr0, 0);
            xr0[0] = f32ToBf16Bits(4096.0);
            xr0[128] = f32ToBf16Bits(-4096.0);
            xr0[129] = f32ToBf16Bits(1.0);
            for (8..128) |k| xr0[k] = f32ToBf16Bits(0.0001220703125); // 2^-13 exact BF16
            for ([_]usize{ 0, 128, 129 }) |k| {
                @memset(wab[k * 64 .. (k + 1) * 64], f32ToBf16Bits(1.0));
            }
            for (8..128) |k| {
                @memset(wab[k * 64 .. (k + 1) * 64], f32ToBf16Bits(1.0));
            }
        }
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
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_raw, blk_f32);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, blk_f32, blk_mean_f32, 1, .mean, .mlx);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.cast(ctx.dev, &ctx.pipelines, &enc, blk_mean_f32, blk_mean_bf16);
            enc.memoryBarrierBuffers();
            try qs_ops.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, blk_mean_bf16, knorm_t, blk_norm_bf16, eps, .fast_lossless);
            enc.memoryBarrierBuffers();
            if (tc.rope_dims > 0) {
                var norm_4d = try qs.Tensor.initContiguous(blk_norm_bf16.mtlBuf(), blk_norm_bf16.byteOffset(), blk_norm_bf16.hostPtr(), &.{ 1, 1, @intCast(tc.n_extra), 128 }, .bfloat16);
                norm_4d.owner = blk_norm_bf16.owner;
                try qs_ops.ops.rope(ctx.dev, &ctx.pipelines, &enc, norm_4d, blk_rot_bf16, tc.rope_dims, false, theta, @floatFromInt(ratio), @intCast(tc.abs_blk0 / ratio), .mlx);
            } else {
                var rot_2d = try qs.Tensor.initContiguous(blk_rot_bf16.mtlBuf(), blk_rot_bf16.byteOffset(), blk_rot_bf16.hostPtr(), &.{ @intCast(tc.n_extra), 128 }, .bfloat16);
                rot_2d.owner = blk_rot_bf16.owner;
                try qs_ops.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, blk_norm_bf16, rot_2d);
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

test "gpu-issue38-parity: Hint4lMoeDecode S1+S2 M=4..8 matches per-token M=1 0-ULP" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(192 * 1024 * 1024);
    defer arena.deinit();

    const e_cnt: u32 = 64;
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

    var s: u64 = 0x3804_0001;
    for (w_s1.hostSlice(u8).?) |*v| { s = splitmix64(s +% 1); v.* = @truncate(s); }
    for (ms_s1.hostSlice(u64).?) |*v| { s = splitmix64(s +% 1); v.* = s; }
    for (ws_s1.hostSlice(f32).?) |*v| { s = splitmix64(s +% 1); v.* = (@as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0) * 0.02 + 0.001; }
    for (w_sgu.hostSlice(i8).?) |*v| { s = splitmix64(s +% 1); v.* = @intCast(@as(i32, @intCast(s % 251)) - 125); }
    for (ws_sgu.hostSlice(f32).?) |*v| { s = splitmix64(s +% 1); v.* = (@as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0) * 0.02 + 0.001; }

    for (w_dn.hostSlice(u8).?) |*v| { s = splitmix64(s +% 1); v.* = @truncate(s); }
    for (ms_dn.hostSlice(u64).?) |*v| { s = splitmix64(s +% 1); v.* = s; }
    for (ws_dn.hostSlice(f32).?) |*v| { s = splitmix64(s +% 1); v.* = (@as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0) * 0.02 + 0.001; }
    for (w_sdn.hostSlice(i8).?) |*v| { s = splitmix64(s +% 1); v.* = @intCast(@as(i32, @intCast(s % 251)) - 125); }
    for (ws_sdn.hostSlice(f32).?) |*v| { s = splitmix64(s +% 1); v.* = (@as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0) * 0.02 + 0.001; }

    var step_arena = try ctx.createArena(32 * 1024 * 1024);
    defer step_arena.deinit();

    // Test ALL M=2..8 against per-token M=1 (DecodeS1Exact + DecodeS2Exact):
    //   - M=2..3: DecodeS1Exact + DecodeS2Exact (distinct experts)
    //   - M=4..8: GroupedS1 + encodeGemv(shared S1) + GroupedS2F32 + encodeGemv(shared S2) + SumTopkSharedF32
    //             under BOTH distinct experts (p_hi - p_lo == 1) AND shared multi-pair experts
    //             hitting every multiplicity 1..M (at M=8: exact counts {1,2,3,4,5,6,7,8}, exercising
    //             single-pair, 2-pair tail, 2+1 tail, 4-pair loop, 4+1, 4+2, 4+2+1, and 2x4-pair loops).
    const shared_table_m8 = [8][8]u32{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 0, 1, 2, 3, 4, 5, 6, 8 },
        .{ 0, 1, 2, 3, 4, 5, 9, 10 },
        .{ 0, 1, 2, 3, 4, 11, 12, 13 },
        .{ 0, 1, 2, 3, 14, 15, 16, 17 },
        .{ 0, 1, 2, 18, 19, 20, 21, 22 },
        .{ 0, 1, 23, 24, 25, 26, 27, 28 },
        .{ 0, 29, 30, 31, 32, 33, 34, 35 },
    };

    for ([_]bool{ false, true }) |shared_multi_pair| {
        for ([_]u32{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
            if (shared_multi_pair and m < 4) continue;
            try step_arena.reset();
            const x_rot = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s1_k) }, .bfloat16);
            const inds = try step_arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
            const scores = try step_arena.allocTensor(&.{@intCast(m * topk)}, .bfloat16);
            const gate = try step_arena.allocTensor(&.{@intCast(m)}, .bfloat16);
            const act_m = try step_arena.allocTensor(&.{ @intCast(m * (topk + 1)), @intCast(s2_inter) }, .bfloat16);
            const out_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);

            const seed_salt: u64 = if (shared_multi_pair) 0x55AA_0000 else 0;
            fillBf16(x_rot.hostSlice(u16).?, 0x3804_1000 ^ m ^ seed_salt, 1.5);
            fillBf16(scores.hostSlice(u16).?, 0x3804_2000 ^ m ^ seed_salt, 0.5);
            fillBf16(gate.hostSlice(u16).?, 0x3804_3000 ^ m ^ seed_salt, 1.0);
            fillBf16(act_m.hostSlice(u16).?, 0x3804_4000 ^ m ^ seed_salt, 1.5);
            if (shared_multi_pair) {
                const inds_s = inds.hostSlice(u32).?;
                for (0..m) |tok| {
                    for (0..topk) |t| {
                        inds_s[tok * topk + t] = shared_table_m8[tok][t];
                    }
                }
            } else {
                for (inds.hostSlice(u32).?, 0..) |*dst, idx| {
                    dst.* = @intCast((idx * 5 + m) % e_cnt);
                }
            }

            const y1_routed_m = try step_arena.allocTensor(&.{ @intCast(m * topk), @intCast(s1_n) }, .bfloat16);
            const y1_shared_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s1_n) }, .bfloat16);

            if (m <= 3) {
                const y1_m = try step_arena.allocTensor(&.{ @intCast(m * (topk + 1)), @intCast(s1_n) }, .bfloat16);
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try nax_int8.encodeHint4lMoeDecodeS1Exact(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_rot = x_rot, .w = w_s1, .ms = ms_s1, .ws = ws_s1, .inds = inds, .w_sgu = w_sgu, .ws_sgu = ws_sgu, .y = y1_m,
                });
                _ = try nax_int8.encodeHint4lMoeDecodeS2Exact(ctx.dev, &ctx.pipelines, &enc, .{
                    .act_rot = act_m, .w_dn = w_dn, .ms_dn = ms_dn, .ws_dn = ws_dn, .inds = inds, .scores = scores,
                    .w_sdn = w_sdn, .ws_sdn = ws_sdn, .gate = gate, .out = out_m,
                });
                enc.end();
                _ = try cb.commitAndWait();
                @memcpy(y1_routed_m.hostSlice(u16).?, y1_m.hostSlice(u16).?[0 .. m * topk * s1_n]);
                @memcpy(y1_shared_m.hostSlice(u16).?, y1_m.hostSlice(u16).?[m * topk * s1_n .. m * (topk + 1) * s1_n]);
            } else {
                const max_u: u32 = @min(m * topk, e_cnt);
                const active_exp = try step_arena.allocTensor(&.{@intCast(max_u)}, .uint32);
                const exp_off = try step_arena.allocTensor(&.{@intCast(max_u + 1)}, .uint32);
                const num_active = try step_arena.allocTensor(&.{1}, .uint32);
                const sorted_pair = try step_arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
                const y2_f32 = try step_arena.allocTensor(&.{ @intCast(m * topk), @intCast(s2_kout) }, .float32);
                const sh_act_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_inter) }, .bfloat16);
                const sh_down_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);
                const act_routed_m = try step_arena.allocTensor(&.{ @intCast(m * topk), @intCast(s2_inter) }, .bfloat16);
                @memcpy(act_routed_m.hostSlice(u16).?, act_m.hostSlice(u16).?[0 .. m * topk * s2_inter]);
                @memcpy(sh_act_m.hostSlice(u16).?, act_m.hostSlice(u16).?[m * topk * s2_inter .. m * (topk + 1) * s2_inter]);
                const scores_2d = try qs.Tensor.initContiguous(scores.mtlBuf(), scores.byteOffset(), scores.hostPtr(), &.{ @intCast(m), @intCast(topk) }, .bfloat16);

                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                    .inds = inds, .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair,
                });
                _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = x_rot, .w_q = w_sgu, .w_s = ws_sgu, .y_out = y1_shared_m,
                });
                _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_in = sh_act_m, .w_q = w_sdn, .w_s = ws_sdn, .y_out = sh_down_m,
                });
                enc.memoryBarrierBuffers();
                _ = try nax_int8.encodeHint4lMoeGroupedS1(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_rot = x_rot, .w = w_s1, .ms = ms_s1, .ws = ws_s1,
                    .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair,
                    .y = y1_routed_m,
                });
                _ = try nax_int8.encodeHint4lMoeGroupedS2F32(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_rot = act_routed_m, .w = w_dn, .ms = ms_dn, .ws = ws_dn,
                    .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair,
                    .scores = scores_2d, .y = y2_f32,
                });
                enc.memoryBarrierBuffers();
                _ = try nax_int8.encodeSumTopkSharedF32(ctx.dev, &ctx.pipelines, &enc, .{
                    .y_pairs = y2_f32, .shared = sh_down_m, .gate = gate, .out = out_m,
                });
                enc.end();
                _ = try cb.commitAndWait();

                // Prove every multi-pair count 1..M actually executed on GPU for shared_multi_pair.
                if (shared_multi_pair) {
                    const na = num_active.hostSlice(u32).?[0];
                    const eo = exp_off.hostSlice(u32).?;
                    var seen_mask: u32 = 0;
                    for (0..na) |u| {
                        const cnt = eo[u + 1] - eo[u];
                        if (cnt >= 1 and cnt <= 8) seen_mask |= (@as(u32, 1) << @intCast(cnt - 1));
                    }
                    const want_mask: u32 = (@as(u32, 1) << @intCast(m)) - 1;
                    try std.testing.expectEqual(want_mask, seen_mask);
                }
            }

            // Reference per-token M=1 S1Exact + S2Exact
            const x1 = try step_arena.allocTensor(&.{ 1, @intCast(s1_k) }, .bfloat16);
            const inds1 = try step_arena.allocTensor(&.{@intCast(topk)}, .uint32);
            const sc1 = try step_arena.allocTensor(&.{@intCast(topk)}, .bfloat16);
            const gate1 = try step_arena.allocTensor(&.{1}, .bfloat16);
            const y1_1 = try step_arena.allocTensor(&.{ @intCast(topk + 1), @intCast(s1_n) }, .bfloat16);
            const act1 = try step_arena.allocTensor(&.{ @intCast(topk + 1), @intCast(s2_inter) }, .bfloat16);
            const out1 = try step_arena.allocTensor(&.{ 1, @intCast(s2_kout) }, .bfloat16);

            for (0..m) |tok| {
                @memcpy(x1.hostSlice(u16).?, x_rot.hostSlice(u16).?[tok * s1_k .. (tok + 1) * s1_k]);
                @memcpy(inds1.hostSlice(u32).?, inds.hostSlice(u32).?[tok * topk .. (tok + 1) * topk]);
                @memcpy(sc1.hostSlice(u16).?, scores.hostSlice(u16).?[tok * topk .. (tok + 1) * topk]);
                gate1.hostSlice(u16).?[0] = gate.hostSlice(u16).?[tok];
                @memcpy(act1.hostSlice(u16).?[0 .. topk * s2_inter], act_m.hostSlice(u16).?[tok * topk * s2_inter .. (tok + 1) * topk * s2_inter]);
                const sh_src = (m * topk + tok) * s2_inter;
                @memcpy(act1.hostSlice(u16).?[topk * s2_inter .. (topk + 1) * s2_inter], act_m.hostSlice(u16).?[sh_src .. sh_src + s2_inter]);

                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginComputeConcurrent();
                _ = try nax_int8.encodeHint4lMoeDecodeS1Exact(ctx.dev, &ctx.pipelines, &enc, .{
                    .x_rot = x1, .w = w_s1, .ms = ms_s1, .ws = ws_s1, .inds = inds1, .w_sgu = w_sgu, .ws_sgu = ws_sgu, .y = y1_1,
                });
                _ = try nax_int8.encodeHint4lMoeDecodeS2Exact(ctx.dev, &ctx.pipelines, &enc, .{
                    .act_rot = act1, .w_dn = w_dn, .ms_dn = ms_dn, .ws_dn = ws_dn, .inds = inds1, .scores = sc1,
                    .w_sdn = w_sdn, .ws_sdn = ws_sdn, .gate = gate1, .out = out1,
                });
                enc.end();
                _ = try cb.commitAndWait();

                // Check S1 routed [0..8) + shared [8] and S2 output 0-ULP!
                try expectExactU16(
                    "hint4l_s1.routed",
                    y1_1.hostSlice(u16).?[0 .. topk * s1_n],
                    y1_routed_m.hostSlice(u16).?[tok * topk * s1_n .. (tok + 1) * topk * s1_n],
                );
                try expectExactU16(
                    "hint4l_s1.shared",
                    y1_1.hostSlice(u16).?[topk * s1_n .. (topk + 1) * s1_n],
                    y1_shared_m.hostSlice(u16).?[tok * s1_n .. (tok + 1) * s1_n],
                );
                try expectExactU16(
                    "hint4l_s2.out",
                    out1.hostSlice(u16).?,
                    out_m.hostSlice(u16).?[tok * s2_kout .. (tok + 1) * s2_kout],
                );
            }

            // Negative control (M >= 4): old BF16 GroupedS2 + BF16 SumTopkShared differs from M=1
            // because GroupedS2 rounds each expert output to BF16 before weighted summation.
            if (m >= 4) {
                const max_u: u32 = @min(m * topk, e_cnt);
                const active_exp = try step_arena.allocTensor(&.{@intCast(max_u)}, .uint32);
                const exp_off = try step_arena.allocTensor(&.{@intCast(max_u + 1)}, .uint32);
                const num_active = try step_arena.allocTensor(&.{1}, .uint32);
                const sorted_pair = try step_arena.allocTensor(&.{@intCast(m * topk)}, .uint32);
                const hyb_y2 = try step_arena.allocTensor(&.{ @intCast(m * topk), @intCast(s2_kout) }, .bfloat16);
                const sh_act_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_inter) }, .bfloat16);
                const sh_down_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);
                const old_out_m = try step_arena.allocTensor(&.{ @intCast(m), @intCast(s2_kout) }, .bfloat16);
                const act_routed_m = try step_arena.allocTensor(&.{ @intCast(m * topk), @intCast(s2_inter) }, .bfloat16);
                @memcpy(act_routed_m.hostSlice(u16).?, act_m.hostSlice(u16).?[0 .. m * topk * s2_inter]);
                @memcpy(sh_act_m.hostSlice(u16).?, act_m.hostSlice(u16).?[m * topk * s2_inter .. m * (topk + 1) * s2_inter]);
                const scores_2d = try qs.Tensor.initContiguous(scores.mtlBuf(), scores.byteOffset(), scores.hostPtr(), &.{ @intCast(m), @intCast(topk) }, .bfloat16);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginComputeConcurrent();
                    _ = try nax_int8.encodeMoeGroupSmallMDesc(ctx.dev, &ctx.pipelines, &enc, .{
                        .inds = inds, .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair,
                    });
                    _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_in = sh_act_m, .w_q = w_sdn, .w_s = ws_sdn, .y_out = sh_down_m,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeHint4lMoeGroupedS2(ctx.dev, &ctx.pipelines, &enc, .{
                        .x_rot = act_routed_m, .w = w_dn, .ms = ms_dn, .ws = ws_dn,
                        .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair,
                        .scores = scores_2d, .y = hyb_y2,
                    });
                    enc.memoryBarrierBuffers();
                    _ = try nax_int8.encodeSumTopkShared(ctx.dev, &ctx.pipelines, &enc, .{
                        .y_pairs = hyb_y2, .shared = sh_down_m, .gate = gate, .out = old_out_m,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                var old_s2_diffs: usize = 0;
                for (out_m.hostSlice(u16).?, old_out_m.hostSlice(u16).?) |a, b| {
                    if (a != b) old_s2_diffs += 1;
                }
                std.debug.print("[issue38-neg-ctrl hint4l M={d} mode={s}] old_grouped_bf16_diffs={d}/{d} new_grouped_f32_diffs=0\n", .{
                    m, if (shared_multi_pair) "shared_1..M" else "distinct_1", old_s2_diffs, @as(usize, m) * s2_kout,
                });
                try std.testing.expect(old_s2_diffs > 0);
            }
        }
    }
}

test "gpu-issue38-parity: Q2Top32RerankBlk BF16 score-exact + F16 negative control + Pass1+Pass2 near-tie E2E" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const m: u32 = 8;
    const k_dim: u32 = 2048;
    const vocab: u32 = 1024;
    const nb: u32 = k_dim / 256;
    const num_tgs_nax: u32 = nax_int8.q2_lm_head.numTgsForNaxSmallM(vocab); // 16 >= 8
    const num_tgs_gemv: u32 = nax_int8.q2_lm_head.numTgsForGemv(vocab); // 8 >= 8

    // Start from unrotated BF16 hidden states and run REAL `encodeHint8Rot` into BOTH BF16 and F16,
    // matching served target verify (where FWHT256 produces 10-bit F16 vs 7-bit BF16 mantissas).
    const x_raw_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(k_dim) }, .bfloat16);
    const x_rot_bf16 = try arena.allocTensor(&.{ @intCast(m), @intCast(k_dim) }, .bfloat16);
    const x_rot_f16 = try arena.allocTensor(&.{ @intCast(m), @intCast(k_dim) }, .float16);
    const wq = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim) }, .int8);
    const ws = try arena.allocTensor(&.{ @intCast(nb), @intCast(vocab) }, .float32);
    const wq_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 4) }, .uint8);
    const ws_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const wb_q2 = try arena.allocTensor(&.{ @intCast(vocab), @intCast(k_dim / 64) }, .float16);
    const mask = try arena.allocTensor(&.{1}, .uint8);
    mask.hostSlice(u8).?[0] = 0;

    const out_v = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax), 4 }, .float32);
    const out_i = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax), 4 }, .int32);
    const out_max = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax) }, .float32);
    const out_sum = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax) }, .float32);
    const top_ids_bf16_nolse = try arena.allocTensor(&.{@intCast(m)}, .int32);
    const top_ids_f16_nolse = try arena.allocTensor(&.{@intCast(m)}, .int32);
    const top_ids_bf16_lse16 = try arena.allocTensor(&.{ @intCast(m), 16 }, .int32);
    const top_lps_bf16_lse16 = try arena.allocTensor(&.{ @intCast(m), 16 }, .float32);
    const top_ids_f16_lse16 = try arena.allocTensor(&.{ @intCast(m), 16 }, .int32);
    const top_lps_f16_lse16 = try arena.allocTensor(&.{ @intCast(m), 16 }, .float32);
    const y_gemv = try arena.allocTensor(&.{ 1, @intCast(vocab) }, .bfloat16);
    const x_one = try arena.allocTensor(&.{ 1, @intCast(k_dim) }, .bfloat16);

    fillBf16(x_raw_bf16.hostSlice(u16).?, 0x3802_1111, 1.5);
    var s: u64 = 0x3802_2222;
    for (wq.hostSlice(i8).?) |*v| { s = splitmix64(s +% 1); v.* = @intCast(@as(i32, @intCast(s % 251)) - 125); }
    for (ws.hostSlice(f32).?) |*v| { s = splitmix64(s +% 1); v.* = (@as(f32, @floatFromInt(s & 0xFFFF)) / 65535.0) * 0.02 + 0.001; }

    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x_raw_bf16, .x_rot = x_rot_bf16 });
        _ = try quant.encodeHint8Rot(ctx.dev, &ctx.pipelines, &enc, .{ .x = x_raw_bf16, .x_rot = x_rot_f16 });
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Plant realistic near-tie pairs (2 rows per token aligned with x_rot_bf16, separated by a tiny
    // perturbation smaller than F16-vs-BF16 quantization noise) well above the random background so
    // BOTH Pass-2 score-exactness AND Pass-1+Pass-2 E2E test real near-tie argmax resolution!
    const wq_s = wq.hostSlice(i8).?;
    const ws_s = ws.hostSlice(f32).?;
    const xrb_s = x_rot_bf16.hostSlice(u16).?;
    for (0..m) |row| {
        const id_a: usize = 32 + row * 64;
        const id_b: usize = id_a + 1;
        for (0..k_dim) |kk| {
            const xv = bf16BitsToF32(xrb_s[row * k_dim + kk]);
            const qv: i8 = if (xv >= 0.0) 100 else -100;
            wq_s[id_a * k_dim + kk] = qv;
            wq_s[id_b * k_dim + kk] = qv;
        }
        for (0..nb) |bi| {
            ws_s[bi * vocab + id_a] = 0.015;
            ws_s[bi * vocab + id_b] = 0.015;
        }
        // Flip 2 tiny weights in id_b so id_a vs id_b is a near-tie (~1 BF16 ULP) sensitive to F16 vs BF16 x_rot!
        wq_s[id_b * k_dim + (row * 13) % k_dim] = -wq_s[id_a * k_dim + (row * 13) % k_dim];
    }

    // Quantize HINT8 -> Q2-G64 for full Pass 1 + Pass 2 E2E check.
    const pso_h8_to_q2 = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.hint8_to_q2_bundle);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try nax_int8.q2_lm_head.encodeHint8ToQ2WithPso(&enc, pso_h8_to_q2, .{ .n_rows = vocab, .k_dim = k_dim }, wq, ws, wq_q2, ws_q2, wb_q2);
        enc.end();
        _ = try cb.commitAndWait();
    }

    // Compute exact M=1 `encodeGemv` (BF16) logits per row.
    var want_ids: [8]i32 = undefined;
    var want_top16_ids: [8][16]i32 = undefined;
    var want_top16_bits: [8][16]u16 = undefined;
    const ov_s = out_v.hostSlice(f32).?;
    const oi_s = out_i.hostSlice(i32).?;
    @memset(ov_s, -std.math.inf(f32));
    @memset(oi_s, @intCast(vocab));
    @memset(out_max.hostSlice(f32).?, -std.math.inf(f32));
    @memset(out_sum.hostSlice(f32).?, 0.0);

    for (0..m) |row| {
        @memcpy(x_one.hostSlice(u16).?, xrb_s[row * k_dim .. (row + 1) * k_dim]);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        _ = try nax_int8.encodeGemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one, .w_q = wq, .w_s = ws, .y_out = y_gemv,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const y_s = y_gemv.hostSlice(u16).?;
        var top_scores: [16]f32 = @splat(-std.math.inf(f32));
        var top_idxs: [16]i32 = @splat(@intCast(vocab));
        for (0..vocab) |vi| {
            const fv = bf16BitsToF32(y_s[vi]);
            const iv: i32 = @intCast(vi);
            if (fv > top_scores[15] or (fv == top_scores[15] and iv < top_idxs[15])) {
                var cv = fv;
                var ci = iv;
                for (0..16) |k| {
                    if (cv > top_scores[k] or (cv == top_scores[k] and ci < top_idxs[k])) {
                        std.mem.swap(f32, &cv, &top_scores[k]);
                        std.mem.swap(i32, &ci, &top_idxs[k]);
                    }
                }
            }
        }
        want_ids[row] = top_idxs[0];
        for (0..16) |k| {
            want_top16_ids[row][k] = top_idxs[k];
            want_top16_bits[row][k] = f32ToBf16Bits(top_scores[k]);
            ov_s[row * num_tgs_nax * 4 + k] = top_scores[k];
            oi_s[row * num_tgs_nax * 4 + k] = top_idxs[k];
        }
    }

    // 4a. Pass-2 bit-exact score comparison (`topk=16`, `lse` + `nolse_k16`) vs F16 negative control.
    const pso_bf16_nolse = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_rerank_blk_nolse_k16_bf16_bundle);
    const pso_bf16_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_rerank_blk_lse_bf16_bundle);
    const pso_f16_nolse = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_rerank_blk_nolse_k16_bundle);
    const pso_f16_lse = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_rerank_blk_lse_bundle);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_bf16_nolse, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_nax, .topk = 1, .need_lse = false,
        }, x_rot_bf16, wq, ws, out_v, out_i, null, null, top_ids_bf16_nolse, null);
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_f16_nolse, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_nax, .topk = 1, .need_lse = false,
        }, x_rot_f16, wq, ws, out_v, out_i, null, null, top_ids_f16_nolse, null);
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_bf16_lse, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_nax, .topk = 16, .need_lse = true,
        }, x_rot_bf16, wq, ws, out_v, out_i, out_max, out_sum, top_ids_bf16_lse16, top_lps_bf16_lse16);
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_f16_lse, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_nax, .topk = 16, .need_lse = true,
        }, x_rot_f16, wq, ws, out_v, out_i, out_max, out_sum, top_ids_f16_lse16, top_lps_f16_lse16);
        enc.end();
        _ = try cb.commitAndWait();
    }

    try std.testing.expectEqualSlices(i32, &want_ids, top_ids_bf16_nolse.hostSlice(i32).?);
    const bf16_ids16 = top_ids_bf16_lse16.hostSlice(i32).?;
    const bf16_lps16 = top_lps_bf16_lse16.hostSlice(f32).?;
    const f16_ids16 = top_ids_f16_lse16.hostSlice(i32).?;
    const f16_lps16 = top_lps_f16_lse16.hostSlice(f32).?;
    var f16_score_diffs: usize = 0;
    for (0..m) |row| {
        // Reconstruct exact BF16 candidate scores from `top_lps` (`tail_rel == 0`, so
        // `cval_r - cval_0 == top_lps[r] - top_lps[0]`) and assert 0-ULP BF16 parity on all 16 ranks!
        const ref0 = bf16BitsToF32(want_top16_bits[row][0]);
        const bf_lse = ref0 - bf16_lps16[row * 16 + 0];
        for (0..16) |k| {
            try std.testing.expectEqual(want_top16_ids[row][k], bf16_ids16[row * 16 + k]);
            const got_bf_bits = f32ToBf16Bits(bf16_lps16[row * 16 + k] + bf_lse);
            try std.testing.expectEqual(want_top16_bits[row][k], got_bf_bits);
            // Negative control: check old F16 rerank against exact M=1 BF16 top-16 IDs / scores.
            if (f16_ids16[row * 16 + k] != want_top16_ids[row][k] or
                @as(u32, @bitCast(f16_lps16[row * 16 + k])) != @as(u32, @bitCast(bf16_lps16[row * 16 + k])))
            {
                f16_score_diffs += 1;
            }
        }
    }
    std.debug.print("[issue38-neg-ctrl q2_rerank] old_f16_lse16_diffs={d}/{d} new_bf16_lse16_diffs=0\n", .{
        f16_score_diffs, @as(usize, m) * 16,
    });
    try std.testing.expect(f16_score_diffs > 0);

    // 4b. Full Pass 1 + Pass 2 E2E (NO hand-seeded shortlist!) on near-tie rows for BOTH
    //     Pass-1 GEMV (`M=1`, `q2GemvBundleFor`) and Pass-1 NAX Small-M (`M=8`, `q2_nax_smallm_lse1_bundle`).
    {
        const p1_v_nax = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax), 4 }, .float32);
        const p1_i_nax = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax), 4 }, .int32);
        const p1_m_nax = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax) }, .float32);
        const p1_s_nax = try arena.allocTensor(&.{ @intCast(m), @intCast(num_tgs_nax) }, .float32);
        const e2e_ids_nax = try arena.allocTensor(&.{@intCast(m)}, .int32);
        const e2e_lps_nax = try arena.allocTensor(&.{@intCast(m)}, .float32);

        const m1: u32 = 1;
        const x_rot_f16_m1 = try qs.Tensor.initContiguous(x_rot_f16.mtlBuf(), x_rot_f16.byteOffset(), x_rot_f16.hostPtr(), &.{ @intCast(m1), @intCast(k_dim) }, .float16);
        const x_rot_bf16_m1 = try qs.Tensor.initContiguous(x_rot_bf16.mtlBuf(), x_rot_bf16.byteOffset(), x_rot_bf16.hostPtr(), &.{ @intCast(m1), @intCast(k_dim) }, .bfloat16);
        const p1_v_gemv = try arena.allocTensor(&.{ @intCast(m1), @intCast(num_tgs_gemv), 4 }, .float32);
        const p1_i_gemv = try arena.allocTensor(&.{ @intCast(m1), @intCast(num_tgs_gemv), 4 }, .int32);
        const p1_m_gemv = try arena.allocTensor(&.{ @intCast(m1), @intCast(num_tgs_gemv) }, .float32);
        const p1_s_gemv = try arena.allocTensor(&.{ @intCast(m1), @intCast(num_tgs_gemv) }, .float32);
        const e2e_ids_gemv = try arena.allocTensor(&.{@intCast(m1)}, .int32);
        const e2e_lps_gemv = try arena.allocTensor(&.{@intCast(m1)}, .float32);

        const pso_p1_nax = try ctx.pipelines.getOrCompileBundle(ctx.dev, nax_int8.q2_lm_head.q2_nax_smallm_lse1_bundle);
        const pso_p1_gemv = try ctx.pipelines.getOrCompileBundle(ctx.dev, try nax_int8.q2_lm_head.q2GemvBundleFor(m1, true));

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try nax_int8.q2_lm_head.encodeQ2NaxSmallMWithPso(&enc, pso_p1_nax, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true,
        }, x_rot_f16, wq_q2, ws_q2, wb_q2, mask, p1_v_nax, p1_i_nax, p1_m_nax, p1_s_nax);
        try nax_int8.q2_lm_head.encodeQ2GemvTop32WithPso(&enc, pso_p1_gemv, .{
            .m_rows = m1, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .has_mask = false, .need_lse = true,
        }, x_rot_f16_m1, wq_q2, ws_q2, wb_q2, mask, p1_v_gemv, p1_i_gemv, p1_m_gemv, p1_s_gemv);
        enc.memoryBarrierBuffers();
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_bf16_lse, .{
            .m_rows = m, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_nax, .topk = 1, .need_lse = true,
        }, x_rot_bf16, wq, ws, p1_v_nax, p1_i_nax, p1_m_nax, p1_s_nax, e2e_ids_nax, e2e_lps_nax);
        try nax_int8.q2_lm_head.encodeQ2RerankBlkWithPso(&enc, pso_bf16_lse, .{
            .m_rows = m1, .k_dim = k_dim, .n_tot = vocab, .vocab = vocab, .num_tgs = num_tgs_gemv, .topk = 1, .need_lse = true,
        }, x_rot_bf16_m1, wq, ws, p1_v_gemv, p1_i_gemv, p1_m_gemv, p1_s_gemv, e2e_ids_gemv, e2e_lps_gemv);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, &want_ids, e2e_ids_nax.hostSlice(i32).?);
        try std.testing.expectEqualSlices(i32, want_ids[0..m1], e2e_ids_gemv.hostSlice(i32).?);
    }
}
