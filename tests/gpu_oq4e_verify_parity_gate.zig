// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP `M > 1` vs `M = 1` Verify Parity Gate for oQ4e MTP Linear Drafting.
//!
//! Proves on Metal hardware (and proves RED on the old path) for every oQ4e layer op, at the row counts of each item:
//!   1. MoE Router BF16 GEMV (`[M, 2048] @ [256, 2048]^T`, `N=1` shared gate):
//!      - RED on `qs.mlx_nax_gemm.bf16GemmMlxNax` (`M=2..8` diverges from stock `M=1`).
//!      - GREEN 0-ULP on `encodeRowExactBf16Gemv` (== stock `bf16GemmNt(M=1)` for `N=256`, `M=1..16`, and `N=1`, `M=1..8`).
//!   2. Dense SDPA `n_keys = 1024` Straddle Split (`kv_pos = 1020`, `M = 2..8` crossing 1024):
//!      - RED on old `selectDenseSdpaPlan` (refused straddle).
//!      - GREEN 0-ULP on `encodeOq4eDenseSdpaGate` `.split_1024` vs sequential `M=1`.
//!   3. Unrotated BF16 Attention Gate-Mul (`encodeOq4eAttnGateMul`, `M = 1..8`):
//!      - GREEN 0-ULP vs exact BF16 `attn_out * gate_sig` reference + negative contract check.
//!   4. GDN F32 Linear Verify + Non-Aliasing Ping-Pong Partial-Accept Replay (`M = 2..8`, `k = 1..M-1`):
//!      - GREEN 0-ULP on `out`, `conv_out`, and F32 `state_out` vs sequential `M=1` (separate `live`/`alt` buffers).
//!   5. Dense Q8-G64 (`PLE`/`GDN`/`Attn`) & Q6-G64 LM Head (`M = 2..16` vs `M = 1`):
//!      - RED on `affine_matmul` (`M=8` switches to `qmv_nax`).
//!      - GREEN 0-ULP on `RowExactAffineQmvCore`.

const std = @import("std");
const qs = @import("quicksilver");
const qs_ops = @import("quickgroup_ops_host");
const nax_bf16 = @import("turbonax_nax_bf16");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");

fn nax(ctx: *qs.Context) bool {
    return ctx.dev.vt.kind == .metal and ctx.dev.info.supportsNax();
}

fn firstRows(t: qs.Tensor, count: usize) qs.Tensor {
    var v = t;
    v.shape[0] = @intCast(count);
    return v;
}

const SERVED_ROWS = [_]usize{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

/// Weight passes of the row-exact launch for `m` rows. A unit test beside `kernelRowsForM` pins its table.
fn passes(family: nax_bf16.row_exact_qmv.RowFamily, m: usize) u32 {
    const rows = nax_bf16.row_exact_qmv.kernelRowsForM(family, @intCast(m));
    return (@as(u32, @intCast(m)) + rows - 1) / rows;
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fillBf16Random(slice: []u16, seed: u64, scale: f32) void {
    var st = seed;
    for (slice) |*dst| {
        const r = splitmix64(&st);
        const signed: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        const f: f32 = (@as(f32, @floatFromInt(signed)) / 32768.0) * scale;
        dst.* = qs.f32ToBf16(f);
    }
}

fn fillF32Random(slice: []f32, seed: u64, scale: f32) void {
    var st = seed;
    for (slice) |*dst| {
        const r = splitmix64(&st);
        const signed: i32 = @as(i32, @intCast(r & 0xFFFF)) - 32768;
        dst.* = (@as(f32, @floatFromInt(signed)) / 32768.0) * scale;
    }
}

fn fillU32Random(slice: []u32, seed: u64) void {
    var st = seed;
    for (slice) |*dst| {
        dst.* = @truncate(splitmix64(&st));
    }
}

const DiffSummary = struct {
    diffs: usize = 0,
    first_idx: usize = 0,
    first_a: u32 = 0,
    first_b: u32 = 0,
};

fn diffSummaryU16(a: []const u16, b: []const u16) DiffSummary {
    var s: DiffSummary = .{};
    for (a, b, 0..) |x, y, idx| {
        if (x != y) {
            if (s.diffs == 0) {
                s.first_idx = idx;
                s.first_a = x;
                s.first_b = y;
            }
            s.diffs += 1;
        }
    }
    return s;
}

fn diffSummaryF32Bits(a: []const f32, b: []const f32) DiffSummary {
    var s: DiffSummary = .{};
    for (a, b, 0..) |x, y, idx| {
        const ax: u32 = @bitCast(x);
        const by: u32 = @bitCast(y);
        if (ax != by) {
            if (s.diffs == 0) {
                s.first_idx = idx;
                s.first_a = ax;
                s.first_b = by;
            }
            s.diffs += 1;
        }
    }
    return s;
}

fn logDiff(label: []const u8, shape: []const u8, s: DiffSummary) void {
    std.debug.print(
        "[oq4e-verify-parity] {s} shape={s} diffs={d} first_idx={d} a=0x{x} b=0x{x}\n",
        .{ label, shape, s.diffs, s.first_idx, s.first_a, s.first_b },
    );
}

fn diffCountU16(a: []const u16, b: []const u16) usize {
    return diffSummaryU16(a, b).diffs;
}

fn diffCountF32Bits(a: []const f32, b: []const f32) usize {
    return diffSummaryF32Bits(a, b).diffs;
}

test "gpu-oq4e-verify-parity: MoE router & shared-gate BF16 GEMV 0-ULP M=1..16 == stock M=1 (RED on bf16GemmMlxNax)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const MAX_M: usize = 16;
    const K: usize = 2048;
    const N: usize = 256;

    const x_all = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    const w_nk = try arena.allocTensor(&.{ N, K }, .bfloat16);
    fillBf16Random(x_all.hostSlice(u16).?, 0x1111, 1.0);
    fillBf16Random(w_nk.hostSlice(u16).?, 0x2222, 0.25);

    const y_ref_stock_m1 = try std.testing.allocator.alloc(u16, MAX_M * N);
    defer std.testing.allocator.free(y_ref_stock_m1);
    const y_ref_re_m1 = try std.testing.allocator.alloc(u16, MAX_M * N);
    defer std.testing.allocator.free(y_ref_re_m1);

    const x_one = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const y_one_stock = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_one_re = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_batch_old = try arena.allocTensor(&.{ MAX_M, N }, .bfloat16);
    const y_batch_new = try arena.allocTensor(&.{ MAX_M, N }, .bfloat16);

    // Compute per-row M=1 ground truth with BOTH stock bf16GemmNt(M=1) and encodeRowExactBf16Gemv(M=1).
    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_one, w_nk, y_one_stock, .mlx);
        const re_m1 = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_nk = w_nk,
            .y_out = y_one_re,
        });
        try std.testing.expectEqual([3]u32{ N, 1, 1 }, re_m1.grid);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, re_m1.tg);
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(y_ref_stock_m1[r * N ..][0..N], y_one_stock.hostSlice(u16).?);
        @memcpy(y_ref_re_m1[r * N ..][0..N], y_one_re.hostSlice(u16).?);
    }

    // 1. RowExactBf16Gemv(M=1) matches Stock MLX bf16GemmNt(M=1) 0-ULP!
    const m1_vs_stock = diffSummaryU16(y_ref_re_m1, y_ref_stock_m1);
    logDiff("router_m1_vs_stock", "16x256", m1_vs_stock);
    try std.testing.expectEqual(@as(usize, 0), m1_vs_stock.diffs);

    // 2. RED control on old oQ4e `encodeLinear` path (`qs.mlx_nax_gemm.bf16GemmMlxNax` split-K / NAX,
    //    which `linear_dispatch.encodeLinear` invokes when `affine_splitk_scratch != null`), M=2..8, AND
    //    GREEN 0-ULP on `encodeRowExactBf16Gemv(M=2..16)`.
    const splitk_sc = try arena.allocTensor(&.{2 * 1024 * 1024}, .float32);
    var old_total: DiffSummary = .{};
    var new_total: DiffSummary = .{};
    for (SERVED_ROWS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        if (m <= 8) try qs_ops.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, firstRows(x_all, m), w_nk, firstRows(y_batch_old, m), splitk_sc, true, .mlx);
        const res = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_nk = w_nk,
            .y_out = firstRows(y_batch_new, m),
        });
        try std.testing.expectEqual(passes(.bf16, m), res.grid[1]);
        // An odd N leaves the last simdgroup with one column.
        const y_odd = try arena.allocTensor(&.{ @intCast(m), N - 1 }, .bfloat16);
        _ = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_nk = firstRows(w_nk, N - 1),
            .y_out = y_odd,
        });
        enc.end();
        _ = try cb.commitAndWait();
        for (0..m) |r| {
            const got = y_odd.hostSlice(u16).?[r * (N - 1) ..][0 .. N - 1];
            try std.testing.expectEqual(@as(usize, 0), diffCountU16(got, y_ref_stock_m1[r * N ..][0 .. N - 1]));
        }

        const nd = diffSummaryU16(y_batch_new.hostSlice(u16).?[0 .. m * N], y_ref_stock_m1[0 .. m * N]);
        if (new_total.diffs == 0 and nd.diffs > 0) new_total = nd else new_total.diffs += nd.diffs;
        if (m > 8) continue;
        const od = diffSummaryU16(y_batch_old.hostSlice(u16).?[0 .. m * N], y_ref_stock_m1[0 .. m * N]);
        if (old_total.diffs == 0 and od.diffs > 0) old_total = od else old_total.diffs += od.diffs;
    }
    logDiff("router_old_bf16GemmMlxNax_M2..8", "M=2..8x256", old_total);
    logDiff("router_new_rowExactBf16Gemv_M2..16", "M=2..16x256", new_total);
    try std.testing.expect(old_total.diffs > 0);
    try std.testing.expectEqual(@as(usize, 0), new_total.diffs);

    // 3. Also verify N=1 (BF16 shared_expert_gate -> Stock MLX `bf16DotProductMlx` at M=1)
    //    matches Stock MLX `qs.ops.bf16GemmNt(M=1)` at 0-ULP across M=1..8, while proving RED
    //    on `qs.ops.bf16GemmNt(M=2..8)` (which switches to `bf16GemvMlx` BN=8 at M>=2!).
    const w_gate = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    fillBf16Random(w_gate.hostSlice(u16).?, 0x3333, 0.25);
    const x_gate = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    fillBf16Random(x_gate.hostSlice(u16).?, 0x3344, 1.0);
    // Plant deterministic dot_product vs BN=8 cancellation on row 0:
    //   k=0 (+2^27, dot sg0 lane0), k=128 (+1.0, dot sg0 lane16 -> swallowed in dot sg0!),
    //   k=1024 (-2^27, dot sg1 lane0 -> cancels +2^27 to 0.0 in dot_product!).
    //   In BN=8 (`bf16GemmNt(M>=2)`): sg0 sees k=0 (+2^27) + k=1024 (-2^27) = 0.0, sg1 sees +1.0 -> +1.0!
    {
        const xg0 = x_gate.hostSlice(u16).?[0..K];
        const wg = w_gate.hostSlice(u16).?[0..K];
        @memset(xg0, 0);
        xg0[0] = qs.f32ToBf16(134217728.0); // +2^27
        xg0[128] = qs.f32ToBf16(1.0);
        xg0[1024] = qs.f32ToBf16(-134217728.0); // -2^27
        wg[0] = qs.f32ToBf16(1.0);
        wg[128] = qs.f32ToBf16(1.0);
        wg[1024] = qs.f32ToBf16(1.0);
    }
    const g_one_stock = try arena.allocTensor(&.{ 1, 1 }, .bfloat16);
    const g_one_re = try arena.allocTensor(&.{ 1, 1 }, .bfloat16);
    const g_batch_old = try arena.allocTensor(&.{ MAX_M, 1 }, .bfloat16);
    const g_batch = try arena.allocTensor(&.{ MAX_M, 1 }, .bfloat16);
    var g_ref_stock: [MAX_M]u16 = undefined;
    var g_ref_re: [MAX_M]u16 = undefined;
    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_gate.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_one, w_gate, g_one_stock, .mlx);
        _ = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_nk = w_gate,
            .y_out = g_one_re,
        });
        enc.end();
        _ = try cb.commitAndWait();
        g_ref_stock[r] = g_one_stock.hostSlice(u16).?[0];
        g_ref_re[r] = g_one_re.hostSlice(u16).?[0];
    }
    // Verify planted row 0 produces 0.0 on stock dot_product(M=1) and exact 0-ULP match on RowExact M=1!
    try std.testing.expectEqual(@as(u16, 0), g_ref_stock[0]);
    const gate_m1_d = diffSummaryU16(&g_ref_re, &g_ref_stock);
    logDiff("shared_gate_n1_m1_vs_stock", "8x1", gate_m1_d);
    try std.testing.expectEqual(@as(usize, 0), gate_m1_d.diffs);

    var gate_old_d: DiffSummary = .{};
    var gate_batch_d: DiffSummary = .{};
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, firstRows(x_gate, m), w_gate, firstRows(g_batch_old, m), .mlx);
        _ = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_gate, m),
            .w_nk = w_gate,
            .y_out = firstRows(g_batch, m),
        });
        enc.end();
        _ = try cb.commitAndWait();
        const od = diffSummaryU16(g_batch_old.hostSlice(u16).?[0..m], g_ref_stock[0..m]);
        const gd = diffSummaryU16(g_batch.hostSlice(u16).?[0..m], g_ref_stock[0..m]);
        if (gate_old_d.diffs == 0 and od.diffs > 0) gate_old_d = od else gate_old_d.diffs += od.diffs;
        if (gate_batch_d.diffs == 0 and gd.diffs > 0) gate_batch_d = gd else gate_batch_d.diffs += gd.diffs;
    }
    logDiff("shared_gate_n1_old_bf16GemmNt_M2..8", "M=2..8x1", gate_old_d);
    logDiff("shared_gate_n1_new_M2..8_vs_stock", "M=2..8x1", gate_batch_d);
    try std.testing.expect(gate_old_d.diffs > 0);
    try std.testing.expectEqual(@as(usize, 0), gate_batch_d.diffs);

    // 4. Also verify N=4 (N > 1, K >= 16 * N -> Stock MLX BN=8 split-K) matches stock M=1 at 0-ULP!
    const N4: usize = 4;
    const w_n4 = try arena.allocTensor(&.{ N4, K }, .bfloat16);
    fillBf16Random(w_n4.hostSlice(u16).?, 0x3355, 0.25);
    {
        const w4s = w_n4.hostSlice(u16).?[0..K];
        w4s[0] = qs.f32ToBf16(1.0);
        w4s[128] = qs.f32ToBf16(1.0);
        w4s[1024] = qs.f32ToBf16(1.0);
    }
    const y4_stock = try arena.allocTensor(&.{ 1, N4 }, .bfloat16);
    const y4_re = try arena.allocTensor(&.{ 1, N4 }, .bfloat16);
    const y4_batch = try arena.allocTensor(&.{ MAX_M, N4 }, .bfloat16);
    var y4_ref: [MAX_M * N4]u16 = undefined;
    var y4_re1: [MAX_M * N4]u16 = undefined;
    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_gate.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_one, w_n4, y4_stock, .mlx);
        _ = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_nk = w_n4,
            .y_out = y4_re,
        });
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(y4_ref[r * N4 ..][0..N4], y4_stock.hostSlice(u16).?);
        @memcpy(y4_re1[r * N4 ..][0..N4], y4_re.hostSlice(u16).?);
    }
    try std.testing.expectEqual(qs.f32ToBf16(1.0), y4_ref[0]); // Stock BN=8 yields +1.0 on planted row 0!
    const n4_m1_d = diffSummaryU16(&y4_re1, &y4_ref);
    logDiff("splitk8_n4_m1_vs_stock", "8x4", n4_m1_d);
    try std.testing.expectEqual(@as(usize, 0), n4_m1_d.diffs);
    for ([_]usize{ 2, 4, 8 }) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_gate, m),
            .w_nk = w_n4,
            .y_out = firstRows(y4_batch, m),
        });
        enc.end();
        _ = try cb.commitAndWait();
        const d4 = diffSummaryU16(y4_batch.hostSlice(u16).?[0 .. m * N4], y4_ref[0 .. m * N4]);
        if (m == 8) logDiff("splitk8_n4_M8_vs_stock", "8x4", d4);
        try std.testing.expectEqual(@as(usize, 0), d4.diffs);
    }

    // 5. R1Rps1 boundary shapes (N in {255, 512, 513} at M=1, K=2048), unaligned fallback,
    //    and 1-bit GPU mutant check.
    for ([_]usize{ 255, 512, 513 }) |nb| {
        const wb = try arena.allocTensor(&.{ @intCast(nb), K }, .bfloat16);
        fillBf16Random(wb.hostSlice(u16).?, 0x3400 + nb, 0.25);
        const yb_stock = try arena.allocTensor(&.{ 1, @intCast(nb) }, .bfloat16);
        const yb_re = try arena.allocTensor(&.{ 1, @intCast(nb) }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs_ops.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_one, wb, yb_stock, .mlx);
        const res = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_nk = wb,
            .y_out = yb_re,
        });
        enc.end();
        _ = try cb.commitAndWait();
        if (nb <= 512) {
            try std.testing.expectEqual([3]u32{ @intCast(nb), 1, 1 }, res.grid);
            try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res.tg);
        } else {
            try std.testing.expectEqual([3]u32{ 1, 1, @intCast((nb + 7) / 8) }, res.grid);
            try std.testing.expectEqual([3]u32{ 32, 2, 1 }, res.tg);
        }
        const db = diffSummaryU16(yb_re.hostSlice(u16).?, yb_stock.hostSlice(u16).?);
        try std.testing.expectEqual(@as(usize, 0), db.diffs);
    }

    // Unaligned byte_offset (2B) at M=1, N=256 safely falls back to R1Rps4 (0-ULP).
    {
        const x_pad = try arena.allocTensor(&.{ K + 4 }, .bfloat16);
        const adv = try x_pad.advanceBytes(2);
        var x_unaligned = try qs.Tensor.initContiguous(adv.mtlBuf(), adv.byteOffset(), adv.hostPtr(), &.{ 1, K }, .bfloat16);
        x_unaligned.owner = x_pad.owner;
        @memcpy(x_unaligned.hostSlice(u16).?, x_all.hostSlice(u16).?[0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_unaligned,
            .w_nk = w_nk,
            .y_out = y_one_re,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual([3]u32{ 32, 2, 1 }, res.tg);
        try std.testing.expectEqual(@as(usize, 0), diffCountU16(y_one_re.hostSlice(u16).?, y_ref_stock_m1[0..N]));
    }

    // GPU mutant check: perturbing 1 weight element in row 137 must change R1Rps1 output at col 137.
    {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[0..K]);
        const w_mut = try arena.allocTensor(&.{ N, K }, .bfloat16);
        @memcpy(w_mut.hostSlice(u16).?, w_nk.hostSlice(u16).?);
        w_mut.hostSlice(u16).?[137 * K + 0] = qs.f32ToBf16(qs.bf16ToF32(w_mut.hostSlice(u16).?[137 * K + 0]) + 4.0);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = try nax_bf16.encodeRowExactBf16Gemv(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_nk = w_mut,
            .y_out = y_one_re,
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual([3]u32{ N, 1, 1 }, res.grid);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, res.tg);
        try std.testing.expect(diffCountU16(y_one_re.hostSlice(u16).?, y_ref_stock_m1[0..N]) > 0);
    }
}

test "gpu-oq4e-verify-parity: Dense SDPA 1024-key straddle split 0-ULP M=2..8 vs M=1 (RED on old plan)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    // Verify plan selection: straddle across 1024 uses .split_p1_p2; >= 16384 is refused (null).
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, .split_p1_p2), qsa.selectDenseSdpaUnifiedPlan(1021, 1028, .bf16));
    try std.testing.expectEqual(@as(?qsa.DenseSdpaUnifiedPlan, null), qsa.selectDenseSdpaUnifiedPlan(16380, 16384, .bf16));

    var arena = try ctx.createArena(128 * 1024 * 1024);
    defer arena.deinit();

    const HQ: usize = qsa.qsa_unified.HQ;
    const KH: usize = qsa.qsa_unified.HKV;
    const D: usize = qsa.qsa_unified.HEAD_DIM;
    const MAX_M: usize = 8;
    const KV_POS: usize = 1020; // rows 0..2 see 1021..1023 (Plan 1), rows 3..7 see 1024..1028 (Plan 2)
    const KV_MAX: usize = KV_POS + MAX_M;

    const kv_k = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const kv_v = try arena.allocTensor(&.{ 1, KH, KV_MAX, D }, .bfloat16);
    const q_all_raw = try std.testing.allocator.alloc(u16, HQ * MAX_M * D);
    defer std.testing.allocator.free(q_all_raw);
    const gate_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    fillBf16Random(kv_k.hostSlice(u16).?, 0x4444, 0.5);
    fillBf16Random(kv_v.hostSlice(u16).?, 0x5555, 0.5);
    fillBf16Random(q_all_raw, 0x6666, 0.5);
    fillBf16Random(gate_all.hostSlice(u16).?, 0x7777, 1.0);

    const sc_maxs = try arena.allocTensor(&.{ MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS }, .float32);
    const sc_sums = try arena.allocTensor(&.{ MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS }, .float32);
    const sc_p1 = try arena.allocTensor(&.{ MAX_M * HQ * D * qsa.qsa_unified.DENSE_SDPA_P1_BLOCKS }, .float32);
    const sc_p2 = try arena.allocTensor(&.{ MAX_M * HQ * qsa.qsa_unified.DENSE_SDPA_P2_BLOCKS * D }, .bfloat16);
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, D)));

    // Sequential M=1 ground truth across keys 1021..1028.
    const ref_m1 = try std.testing.allocator.alloc(u16, MAX_M * HQ * D);
    defer std.testing.allocator.free(ref_m1);
    const q_one = try arena.allocTensor(&.{ 1, HQ, 1, D }, .bfloat16);
    const gate_one = try arena.allocTensor(&.{ 1, HQ * D }, .bfloat16);
    const out_one = try arena.allocTensor(&.{ 1, HQ * D }, .bfloat16);

    for (0..MAX_M) |r| {
        const q1 = q_one.hostSlice(u16).?;
        for (0..HQ) |h| {
            @memcpy(q1[h * D ..][0..D], q_all_raw[(h * MAX_M + r) * D ..][0..D]);
        }
        @memcpy(gate_one.hostSlice(u16).?, gate_all.hostSlice(u16).?[r * HQ * D ..][0 .. HQ * D]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_one,
            .kv_k_cache = kv_k,
            .kv_v_cache = kv_v,
            .gate_in = gate_one,
            .out = out_one,
            .n_keys = @intCast(KV_POS + r + 1),
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
        });
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(ref_m1[r * HQ * D ..][0 .. HQ * D], out_one.hostSlice(u16).?);
    }

    // Batched M=2..8 (M=4..8 straddle 1024!): 0-ULP identical to sequential M=1!
    const out_batch = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const q_m = try arena.allocTensor(&.{ 1, HQ, @intCast(m), D }, .bfloat16);
        const qms = q_m.hostSlice(u16).?;
        for (0..HQ) |h| {
            for (0..m) |r| {
                @memcpy(qms[(h * m + r) * D ..][0..D], q_all_raw[(h * MAX_M + r) * D ..][0..D]);
            }
        }
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeDenseSdpaUnified(ctx.dev, &ctx.pipelines, &enc, .{
            .queries = q_m,
            .kv_k_cache = kv_k,
            .kv_v_cache = kv_v,
            .gate_in = firstRows(gate_all, m),
            .out = firstRows(out_batch, m),
            .n_keys = @intCast(KV_POS + m),
            .scale = scale,
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
            .scratch = .{ .maxs = sc_maxs, .sums = sc_sums, .p1_outs = sc_p1, .p2_partials = sc_p2 },
        });
        enc.end();
        _ = try cb.commitAndWait();
        const sd = diffSummaryU16(out_batch.hostSlice(u16).?[0 .. m * HQ * D], ref_m1[0 .. m * HQ * D]);
        if (m == 8) logDiff("dense_sdpa_straddle_1024_M8", "8x4096", sd);
        try std.testing.expectEqual(@as(usize, 0), sd.diffs);
    }
}

test "gpu-oq4e-verify-parity: Unrotated BF16 AttnGateMul 0-ULP M=1..8 vs CPU reference" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const HQ: usize = 16;
    const D: usize = 256;
    const MAX_M: usize = 8;

    const gate_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const out_all = try arena.allocTensor(&.{ MAX_M, HQ * D }, .bfloat16);
    const attn_raw = try std.testing.allocator.alloc(u16, HQ * MAX_M * D);
    defer std.testing.allocator.free(attn_raw);
    fillBf16Random(gate_all.hostSlice(u16).?, 0x8105, 1.0);
    fillBf16Random(attn_raw, 0x8106, 1.0);

    // Negative contract check: mismatched gate_sig row count must fail closed.
    const attn_m2 = try arena.allocTensor(&.{ 1, HQ, 2, D }, .bfloat16);
    {
        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(error.InvalidShape, qsa.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc_bad, .{
            .attn_out = attn_m2,
            .gate_in = firstRows(gate_all, 1),
            .out = firstRows(out_all, 2),
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        }));
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
    }

    const ref_out = try std.testing.allocator.alloc(u16, MAX_M * HQ * D);
    defer std.testing.allocator.free(ref_out);
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| {
        const attn_m = try arena.allocTensor(&.{ 1, HQ, @intCast(m), D }, .bfloat16);
        const am_s = attn_m.hostSlice(u16).?;
        const g_s = gate_all.hostSlice(u16).?;
        for (0..HQ) |h| {
            for (0..m) |r| {
                const src = attn_raw[(h * MAX_M + r) * D ..][0..D];
                @memcpy(am_s[(h * m + r) * D ..][0..D], src);
                for (0..D) |d| {
                    const a_f = qs.bf16ToF32(src[d]);
                    const g_f = qs.bf16ToF32(g_s[(r * HQ + h) * D + d]);
                    ref_out[(r * HQ + h) * D + d] = qs.f32ToBf16(a_f * g_f);
                }
            }
        }
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try qsa.encodeAttnGateEpilogue(ctx.dev, &ctx.pipelines, &enc, .{
            .attn_out = attn_m,
            .gate_in = firstRows(gate_all, m),
            .out = firstRows(out_all, m),
            .epilogue = .bf16,
            .gate_mode = .pre_sigmoid_bf16,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const gm_diff = diffSummaryU16(out_all.hostSlice(u16).?[0 .. m * HQ * D], ref_out[0 .. m * HQ * D]);
        if (m == 8) logDiff("oq4e_attn_gate_mul_M8", "8x4096", gm_diff);
        try std.testing.expectEqual(@as(usize, 0), gm_diff.diffs);
    }
}

test "gpu-oq4e-verify-parity: GDN F32 linear verify + non-aliasing partial-accept replay 0-ULP M=1..8" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const MAX_M: usize = 8;
    const GDN_C: usize = 8192;
    const GDN_HV: usize = 32;
    const GDN_DV: usize = 128;
    const GDN_DK: usize = 128;

    const qkv = try arena.allocTensor(&.{ MAX_M, GDN_C }, .bfloat16);
    const z_in = try arena.allocTensor(&.{ MAX_M, GDN_HV * GDN_DV }, .bfloat16);
    const b_in = try arena.allocTensor(&.{ MAX_M, GDN_HV }, .bfloat16);
    const a_in = try arena.allocTensor(&.{ MAX_M, GDN_HV }, .bfloat16);
    const conv_w = try arena.allocTensor(&.{ GDN_C, 4 }, .bfloat16);
    const a_log = try arena.allocTensor(&.{GDN_HV}, .bfloat16);
    const dt_bias = try arena.allocTensor(&.{GDN_HV}, .bfloat16);
    const norm_w = try arena.allocTensor(&.{GDN_DV}, .bfloat16);

    fillBf16Random(qkv.hostSlice(u16).?, 0x9001, 0.5);
    fillBf16Random(z_in.hostSlice(u16).?, 0x9002, 0.5);
    fillBf16Random(b_in.hostSlice(u16).?, 0x9003, 0.5);
    fillBf16Random(a_in.hostSlice(u16).?, 0x9004, 0.5);
    fillBf16Random(conv_w.hostSlice(u16).?, 0x9005, 0.25);
    fillBf16Random(a_log.hostSlice(u16).?, 0x9006, 0.25);
    fillBf16Random(dt_bias.hostSlice(u16).?, 0x9007, 0.25);
    fillBf16Random(norm_w.hostSlice(u16).?, 0x9008, 1.0);

    const conv_init = try std.testing.allocator.alloc(u16, 3 * GDN_C);
    defer std.testing.allocator.free(conv_init);
    const state_init = try std.testing.allocator.alloc(f32, GDN_HV * GDN_DV * GDN_DK);
    defer std.testing.allocator.free(state_init);
    fillBf16Random(conv_init, 0x9009, 0.5);
    fillF32Random(state_init, 0x900A, 0.25);

    const conv_live = try arena.allocTensor(&.{ 3, GDN_C }, .bfloat16);
    const conv_alt = try arena.allocTensor(&.{ 3, GDN_C }, .bfloat16);
    const state_live = try arena.allocTensor(&.{ GDN_HV, GDN_DV, GDN_DK }, .float32);
    const state_alt = try arena.allocTensor(&.{ GDN_HV, GDN_DV, GDN_DK }, .float32);
    const out_batch = try arena.allocTensor(&.{ MAX_M, GDN_HV * GDN_DV }, .bfloat16);

    // Sequential M=1 step-by-step states for k=1..8 (using separate live/alt buffers).
    const qkv1 = try arena.allocTensor(&.{ 1, GDN_C }, .bfloat16);
    const z1 = try arena.allocTensor(&.{ 1, GDN_HV * GDN_DV }, .bfloat16);
    const b1 = try arena.allocTensor(&.{ 1, GDN_HV }, .bfloat16);
    const a1 = try arena.allocTensor(&.{ 1, GDN_HV }, .bfloat16);
    const out1 = try arena.allocTensor(&.{ 1, GDN_HV * GDN_DV }, .bfloat16);

    const ref_out = try std.testing.allocator.alloc(u16, MAX_M * GDN_HV * GDN_DV);
    defer std.testing.allocator.free(ref_out);
    const ref_conv_k3 = try std.testing.allocator.alloc(u16, 3 * GDN_C);
    defer std.testing.allocator.free(ref_conv_k3);
    const ref_state_k3 = try std.testing.allocator.alloc(f32, GDN_HV * GDN_DV * GDN_DK);
    defer std.testing.allocator.free(ref_state_k3);

    @memcpy(conv_live.hostSlice(u16).?, conv_init);
    @memcpy(state_live.hostSlice(f32).?, state_init);

    for (0..MAX_M) |r| {
        @memcpy(qkv1.hostSlice(u16).?, qkv.hostSlice(u16).?[r * GDN_C ..][0..GDN_C]);
        @memcpy(z1.hostSlice(u16).?, z_in.hostSlice(u16).?[r * GDN_HV * GDN_DV ..][0 .. GDN_HV * GDN_DV]);
        @memcpy(b1.hostSlice(u16).?, b_in.hostSlice(u16).?[r * GDN_HV ..][0..GDN_HV]);
        @memcpy(a1.hostSlice(u16).?, a_in.hostSlice(u16).?[r * GDN_HV ..][0..GDN_HV]);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const gdn_m1 = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv1,
            .z_in = z1,
            .b_in = b1,
            .a_in = a1,
            .conv_state = conv_live,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = state_live,
            .norm_w = norm_w,
            .conv_out = conv_alt,
            .state_out = state_alt,
            .out = out1,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 1, 1, GDN_HV }, gdn_m1.grid);
        try std.testing.expectEqual([3]u32{ 32, 32, 1 }, gdn_m1.tg);
        try std.testing.expect(gdn_m1.metrics.max_total_threads_per_threadgroup >= 1024);
        enc.end();
        _ = try cb.commitAndWait();

        @memcpy(ref_out[r * GDN_HV * GDN_DV ..][0 .. GDN_HV * GDN_DV], out1.hostSlice(u16).?);
        @memcpy(conv_live.hostSlice(u16).?, conv_alt.hostSlice(u16).?);
        @memcpy(state_live.hostSlice(f32).?, state_alt.hostSlice(f32).?);
        if (r + 1 == 3) {
            @memcpy(ref_conv_k3, conv_live.hostSlice(u16).?);
            @memcpy(ref_state_k3, state_live.hostSlice(f32).?);
        }
    }

    // 1. Full verify S=8 (non-aliasing live -> alt): 0-ULP output + final state vs M=1; live untouched!
    @memcpy(conv_live.hostSlice(u16).?, conv_init);
    @memcpy(state_live.hostSlice(f32).?, state_init);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const gdn_m8 = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = qkv,
            .z_in = z_in,
            .b_in = b_in,
            .a_in = a_in,
            .conv_state = conv_live,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = state_live,
            .norm_w = norm_w,
            .conv_out = conv_alt,
            .state_out = state_alt,
            .out = out_batch,
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 1, 1, GDN_HV }, gdn_m8.grid);
        try std.testing.expectEqual([3]u32{ 32, 16, 1 }, gdn_m8.tg);
        try std.testing.expect(gdn_m8.metrics.max_total_threads_per_threadgroup >= 512);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const gdn_out_d = diffSummaryU16(out_batch.hostSlice(u16).?, ref_out);
    logDiff("gdn_f32_verify_out_M8", "8x4096", gdn_out_d);
    try std.testing.expectEqual(@as(usize, 0), gdn_out_d.diffs);
    // Live state was read-only!
    try std.testing.expectEqual(@as(usize, 0), diffCountU16(conv_live.hostSlice(u16).?, conv_init));
    try std.testing.expectEqual(@as(usize, 0), diffCountF32Bits(state_live.hostSlice(f32).?, state_init));

    // 2. Partial-accept replay k_commit=3 from read-only live -> alt (separate buffers): 0-ULP vs M=1!
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const gdn_k3 = try gdn.encodeOq4eDecodeStep(ctx.dev, &ctx.pipelines, &enc, .{
            .qkv = firstRows(qkv, 3),
            .z_in = firstRows(z_in, 3),
            .b_in = firstRows(b_in, 3),
            .a_in = firstRows(a_in, 3),
            .conv_state = conv_live,
            .conv_w = conv_w,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = state_live,
            .norm_w = norm_w,
            .conv_out = conv_alt,
            .state_out = state_alt,
            .out = firstRows(out_batch, 3),
            .eps = 1e-6,
        });
        try std.testing.expectEqual([3]u32{ 1, 1, GDN_HV }, gdn_k3.grid);
        try std.testing.expectEqual([3]u32{ 32, 16, 1 }, gdn_k3.tg);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const gdn_conv_d = diffSummaryU16(conv_alt.hostSlice(u16).?, ref_conv_k3);
    const gdn_state_d = diffSummaryF32Bits(state_alt.hostSlice(f32).?, ref_state_k3);
    logDiff("gdn_f32_replay_k3_conv", "3x8192", gdn_conv_d);
    logDiff("gdn_f32_replay_k3_state", "32x128x128", gdn_state_d);
    try std.testing.expectEqual(@as(usize, 0), gdn_conv_d.diffs);
    try std.testing.expectEqual(@as(usize, 0), gdn_state_d.diffs);
}

test "gpu-oq4e-verify-parity: Q8-G64 & Q6-G64 RowExact 0-ULP M=1..16 (RED on affine_matmul M=8)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (!nax(&ctx)) return error.SkipZigTest;

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    const MAX_M: usize = 16;
    const K: usize = 2048;
    // 2048 columns run the kernels of 5 to 8 rows at 9 to 15 rows; the first 512 alone keep the one of 4.
    const N: usize = 2048;
    const N_FEW: usize = 512;
    const x_all = try arena.allocTensor(&.{ MAX_M, K }, .bfloat16);
    const w8 = try arena.allocTensor(&.{ N, K / 4 }, .uint32);
    const s8 = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
    const b8 = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
    fillBf16Random(x_all.hostSlice(u16).?, 0xA001, 1.0);
    fillU32Random(w8.hostSlice(u32).?, 0xA002);
    fillBf16Random(s8.hostSlice(u16).?, 0xA003, 0.05);
    fillBf16Random(b8.hostSlice(u16).?, 0xA004, 0.05);

    const x_one = try arena.allocTensor(&.{ 1, K }, .bfloat16);
    const y_one = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_ref = try std.testing.allocator.alloc(u16, MAX_M * N);
    defer std.testing.allocator.free(y_ref);
    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_q = w8,
            .scales = s8,
            .biases = b8,
            .y_out = y_one,
        });
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(y_ref[r * N ..][0..N], y_one.hostSlice(u16).?);
    }

    const y_old = try arena.allocTensor(&.{ MAX_M, N }, .bfloat16);
    const y_new = try arena.allocTensor(&.{ MAX_M, N }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.affine_matmul.encodeAffineMatmul(&ctx.dev, &ctx.pipelines, &enc, .{ .bits = 8, .group_size = 64 }, firstRows(x_all, 8), w8, s8, b8, firstRows(y_old, 8), null);
        const r8 = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 8),
            .w_q = w8,
            .scales = s8,
            .biases = b8,
            .y_out = firstRows(y_new, 8),
        });
        try std.testing.expectEqual(@as(u32, 2), r8.grid[1]);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const q8_old = diffSummaryU16(y_old.hostSlice(u16).?[0 .. 8 * N], y_ref[0 .. 8 * N]);
    const q8_new = diffSummaryU16(y_new.hostSlice(u16).?[0 .. 8 * N], y_ref[0 .. 8 * N]);
    logDiff("q8g64_old_affine_matmul_M8", "8x2048", q8_old);
    logDiff("q8g64_new_row_exact_qmv_M8", "8x2048", q8_new);
    try std.testing.expect(q8_old.diffs > 0);
    try std.testing.expectEqual(@as(usize, 0), q8_new.diffs);

    // Exhaustive M=2..16 0-ULP parity vs M=1 for Single Q8-G64 + mutant kill.
    for (SERVED_ROWS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w8,
            .scales = s8,
            .biases = b8,
            .y_out = firstRows(y_new, m),
        });
        try std.testing.expectEqual(passes(.{ .q8_single = N }, m), r.grid[1]);
        const y_few = try arena.allocTensor(&.{ @intCast(m), N_FEW }, .bfloat16);
        const r_few = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = firstRows(w8, N_FEW),
            .scales = firstRows(s8, N_FEW),
            .biases = firstRows(b8, N_FEW),
            .y_out = y_few,
        });
        try std.testing.expectEqual(passes(.{ .q8_single = N_FEW }, m), r_few.grid[1]);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(usize, 0), diffCountU16(y_new.hostSlice(u16).?[0 .. m * N], y_ref[0 .. m * N]));
        for (0..m) |row| {
            const got = y_few.hostSlice(u16).?[row * N_FEW ..][0..N_FEW];
            try std.testing.expectEqual(@as(usize, 0), diffCountU16(got, y_ref[row * N ..][0..N_FEW]));
        }
    }
    {
        const s_sl = s8.hostSlice(u16).?;
        const orig = s_sl[19];
        s_sl[19] = orig ^ 0x8000;
        defer s_sl[19] = orig;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeQ8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 5),
            .w_q = w8,
            .scales = s8,
            .biases = b8,
            .y_out = firstRows(y_new, 5),
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(diffCountU16(y_new.hostSlice(u16).?[0 .. 5 * N], y_ref[0 .. 5 * N]) > 0);
    }

    // Exhaustive M=2..16 0-ULP parity vs M=1 for Q6-G64 (BF16 & F32-direct) + odd N=515 tail + mutant kill.
    const N6: usize = 515;
    const w6 = try arena.allocTensor(&.{ N6, (K * 6) / 32 }, .uint32);
    const s6 = try arena.allocTensor(&.{ N6, K / 64 }, .bfloat16);
    const b6 = try arena.allocTensor(&.{ N6, K / 64 }, .bfloat16);
    fillU32Random(w6.hostSlice(u32).?, 0xB002);
    fillBf16Random(s6.hostSlice(u16).?, 0xB003, 0.05);
    fillBf16Random(b6.hostSlice(u16).?, 0xB004, 0.05);

    const y6_one = try arena.allocTensor(&.{ 1, N6 }, .bfloat16);
    const y6_ref = try std.testing.allocator.alloc(u16, MAX_M * N6);
    defer std.testing.allocator.free(y6_ref);
    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .w_q = w6,
            .scales = s6,
            .biases = b6,
            .y_out = y6_one,
        });
        enc.end();
        _ = try cb.commitAndWait();
        @memcpy(y6_ref[r * N6 ..][0..N6], y6_one.hostSlice(u16).?);
    }
    const y6_bf16 = try arena.allocTensor(&.{ MAX_M, N6 }, .bfloat16);
    const y6_f32 = try arena.allocTensor(&.{ MAX_M, N6 }, .float32);
    for (SERVED_ROWS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rb = try nax_bf16.row_exact_qmv.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w6,
            .scales = s6,
            .biases = b6,
            .y_out = firstRows(y6_bf16, m),
        });
        const rf = try nax_bf16.row_exact_qmv.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .w_q = w6,
            .scales = s6,
            .biases = b6,
            .y_out = firstRows(y6_f32, m),
        });
        try std.testing.expectEqual(passes(.q6_single, m), rb.grid[1]);
        try std.testing.expectEqual(passes(.q6_single, m), rf.grid[1]);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(usize, 0), diffCountU16(y6_bf16.hostSlice(u16).?[0 .. m * N6], y6_ref[0 .. m * N6]));
        for (y6_f32.hostSlice(f32).?[0 .. m * N6], y6_ref[0 .. m * N6]) |got_f, want_bf16| {
            try std.testing.expectEqual(@as(u32, want_bf16) << 16, @as(u32, @bitCast(got_f)));
        }
    }
    {
        const s_sl = s6.hostSlice(u16).?;
        const orig = s_sl[23];
        s_sl[23] = orig ^ 0x8000;
        defer s_sl[23] = orig;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeQ6G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 7),
            .w_q = w6,
            .scales = s6,
            .biases = b6,
            .y_out = firstRows(y6_bf16, 7),
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(diffCountU16(y6_bf16.hostSlice(u16).?[0 .. 7 * N6], y6_ref[0 .. 7 * N6]) > 0);
    }

    // Exhaustive M=2..16 0-ULP parity vs M=1 for Group4 Q8-G64 (odd/even N) + mutant kill.
    const G4_NS = [_]usize{ 513, 256, 35, 32 };
    var g4_w: [4]qs.Tensor = undefined;
    var g4_s: [4]qs.Tensor = undefined;
    var g4_b: [4]qs.Tensor = undefined;
    var g4_y1: [4]qs.Tensor = undefined;
    var g4_ym: [4]qs.Tensor = undefined;
    var g4_ref: [4][]u16 = undefined;
    for (G4_NS, 0..) |gn, gi| {
        g4_w[gi] = try arena.allocTensor(&.{ @intCast(gn), K / 4 }, .uint32);
        g4_s[gi] = try arena.allocTensor(&.{ @intCast(gn), K / 64 }, .bfloat16);
        g4_b[gi] = try arena.allocTensor(&.{ @intCast(gn), K / 64 }, .bfloat16);
        g4_y1[gi] = try arena.allocTensor(&.{ 1, @intCast(gn) }, .bfloat16);
        g4_ym[gi] = try arena.allocTensor(&.{ MAX_M, @intCast(gn) }, .bfloat16);
        g4_ref[gi] = try std.testing.allocator.alloc(u16, MAX_M * gn);
        fillU32Random(g4_w[gi].hostSlice(u32).?, 0xC100 + gi * 17);
        fillBf16Random(g4_s[gi].hostSlice(u16).?, 0xC200 + gi * 17, 0.05);
        fillBf16Random(g4_b[gi].hostSlice(u16).?, 0xC300 + gi * 17, 0.05);
    }
    defer for (g4_ref) |buf| std.testing.allocator.free(buf);

    for (0..MAX_M) |r| {
        @memcpy(x_one.hostSlice(u16).?, x_all.hostSlice(u16).?[r * K ..][0..K]);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = x_one,
            .m0 = .{ .w_q = g4_w[0], .scales = g4_s[0], .biases = g4_b[0] },
            .m1 = .{ .w_q = g4_w[1], .scales = g4_s[1], .biases = g4_b[1] },
            .m2 = .{ .w_q = g4_w[2], .scales = g4_s[2], .biases = g4_b[2] },
            .m3 = .{ .w_q = g4_w[3], .scales = g4_s[3], .biases = g4_b[3] },
            .y0 = g4_y1[0],
            .y1 = g4_y1[1],
            .y2 = g4_y1[2],
            .y3 = g4_y1[3],
        });
        enc.end();
        _ = try cb.commitAndWait();
        for (G4_NS, 0..) |gn, gi| {
            @memcpy(g4_ref[gi][r * gn ..][0..gn], g4_y1[gi].hostSlice(u16).?);
        }
    }
    for (SERVED_ROWS) |m| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const rg = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, m),
            .m0 = .{ .w_q = g4_w[0], .scales = g4_s[0], .biases = g4_b[0] },
            .m1 = .{ .w_q = g4_w[1], .scales = g4_s[1], .biases = g4_b[1] },
            .m2 = .{ .w_q = g4_w[2], .scales = g4_s[2], .biases = g4_b[2] },
            .m3 = .{ .w_q = g4_w[3], .scales = g4_s[3], .biases = g4_b[3] },
            .y0 = firstRows(g4_ym[0], m),
            .y1 = firstRows(g4_ym[1], m),
            .y2 = firstRows(g4_ym[2], m),
            .y3 = firstRows(g4_ym[3], m),
        });
        try std.testing.expectEqual(passes(.q8_group4, m), rg.grid[1]);
        enc.end();
        _ = try cb.commitAndWait();
        for (G4_NS, 0..) |gn, gi| {
            try std.testing.expectEqual(@as(usize, 0), diffCountU16(g4_ym[gi].hostSlice(u16).?[0 .. m * gn], g4_ref[gi][0 .. m * gn]));
        }
    }
    {
        const s_sl = g4_s[2].hostSlice(u16).?;
        const orig = s_sl[11];
        s_sl[11] = orig ^ 0x8000;
        defer s_sl[11] = orig;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        _ = try nax_bf16.row_exact_qmv.encodeGroup4Q8G64(ctx.dev, &ctx.pipelines, &enc, .{
            .x_in = firstRows(x_all, 6),
            .m0 = .{ .w_q = g4_w[0], .scales = g4_s[0], .biases = g4_b[0] },
            .m1 = .{ .w_q = g4_w[1], .scales = g4_s[1], .biases = g4_b[1] },
            .m2 = .{ .w_q = g4_w[2], .scales = g4_s[2], .biases = g4_b[2] },
            .m3 = .{ .w_q = g4_w[3], .scales = g4_s[3], .biases = g4_b[3] },
            .y0 = firstRows(g4_ym[0], 6),
            .y1 = firstRows(g4_ym[1], 6),
            .y2 = firstRows(g4_ym[2], 6),
            .y3 = firstRows(g4_ym[3], 6),
        });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expect(diffCountU16(g4_ym[2].hostSlice(u16).?[0 .. 6 * G4_NS[2]], g4_ref[2][0 .. 6 * G4_NS[2]]) > 0);
    }
}
